"""Hardware safety gate protecting Factory IDs, occupied User slots, and SysEx parameter bounds."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from typing import Literal

from kurzweil_control.config import SafetyConfig


def _normalize_object_type(object_type: str) -> str:
    return object_type.strip().lower()


class SafetyViolationError(RuntimeError):
    """Base error raised when an operation violates hardware safety rules."""


class OutOfBoundsError(SafetyViolationError):
    """Raised when a channel, parameter, or object ID is outside firmware-safe bounds."""


class FactoryOverwriteError(SafetyViolationError):
    """Raised when attempting to write or delete a Factory object ID (< 4096)."""


class OccupiedSlotError(SafetyViolationError):
    """Raised when attempting to overwrite or delete an already-occupied or unverified User ID."""


class ScratchSlotExhaustedError(SafetyViolationError):
    """Raised when no verified-empty slot remains in the configured scratch ID range."""


class SafetyGuard:
    """Enforces strict bounds checking, zero-overwrite protection, and auto-cleaned scratch slots."""

    def __init__(
        self,
        config: SafetyConfig | None = None,
        *,
        factory_id_limit: int | None = None,
        scratch_id_min: int | None = None,
        scratch_id_max: int | None = None,
        initial_occupied_ids: Collection[int] = (),
        initial_object_type: str = "program",
    ) -> None:
        base = config or SafetyConfig()
        self.config = SafetyConfig(
            factory_id_limit=(
                base.factory_id_limit if factory_id_limit is None else factory_id_limit
            ),
            scratch_id_min=base.scratch_id_min if scratch_id_min is None else scratch_id_min,
            scratch_id_max=base.scratch_id_max if scratch_id_max is None else scratch_id_max,
            allow_overwrite_occupied=False,
        )
        init_type = _normalize_object_type(initial_object_type)
        self._occupied_ids: set[tuple[str, int]] = {(init_type, oid) for oid in initial_occupied_ids}
        self._verified_empty_ids: set[tuple[str, int]] = set()
        self._active_scratch_ids: set[tuple[str, int]] = set()

    @property
    def factory_id_limit(self) -> int:
        return self.config.factory_id_limit

    @property
    def scratch_id_min(self) -> int:
        return self.config.scratch_id_min

    @property
    def scratch_id_max(self) -> int:
        return self.config.scratch_id_max

    @property
    def allow_overwrite_occupied(self) -> Literal[False]:
        return False

    @property
    def occupied_ids(self) -> frozenset[int]:
        """Return known occupied IDs for the default 'program' object type."""
        return self.snapshot_occupied("program")

    @property
    def active_scratch_ids(self) -> frozenset[int]:
        return frozenset(oid for _otype, oid in self._active_scratch_ids)

    def snapshot_occupied(self, object_type: str = "program") -> frozenset[int]:
        """Return a snapshot of known occupied User IDs for the specified object_type."""
        otype = _normalize_object_type(object_type)
        return frozenset(oid for t, oid in self._occupied_ids if t == otype)

    def is_occupied(self, object_id: int, object_type: str = "program") -> bool:
        """Return True if (object_type, object_id) is currently recorded as occupied."""
        otype = _normalize_object_type(object_type)
        return (otype, object_id) in self._occupied_ids

    def is_verified_empty(self, object_id: int, object_type: str = "program") -> bool:
        """Return True if (object_type, object_id) has been verified empty."""
        otype = _normalize_object_type(object_type)
        return (otype, object_id) in self._verified_empty_ids

    def is_active_scratch(self, object_id: int, object_type: str = "program") -> bool:
        """Return True if (object_type, object_id) is an active scratch slot owned by this guard."""
        otype = _normalize_object_type(object_type)
        return (otype, object_id) in self._active_scratch_ids

    def record_occupied(
        self,
        object_ids: Collection[int],
        *,
        replace: bool = False,
        object_type: str = "program",
    ) -> None:
        """Record known occupied User object IDs for object_type from a hardware directory snapshot."""
        otype = _normalize_object_type(object_type)
        if replace:
            self._occupied_ids = {pair for pair in self._occupied_ids if pair[0] != otype}
        for oid in object_ids:
            self.validate_object_id(oid)
            key = (otype, oid)
            self._occupied_ids.add(key)
            self._verified_empty_ids.discard(key)

    def mark_slot_occupied(self, object_id: int, object_type: str = "program") -> None:
        self.validate_object_id(object_id)
        key = (_normalize_object_type(object_type), object_id)
        self._occupied_ids.add(key)
        self._verified_empty_ids.discard(key)

    def mark_slot_free(self, object_id: int, object_type: str = "program") -> None:
        self.validate_object_id(object_id)
        key = (_normalize_object_type(object_type), object_id)
        self._occupied_ids.discard(key)
        self._verified_empty_ids.add(key)

    def validate_channel(self, channel: int) -> int:
        """Hard bounds check for MIDI/Multi-timbral channel index (strictly 0..15)."""
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise OutOfBoundsError(f"Channel must be an integer in 0..15, got {channel!r}")
        if channel < 0 or channel > 15:
            raise OutOfBoundsError(
                f"Channel {channel} is out of firmware-safe bounds (must be 0..15; "
                "PC4 OS 4.46 stalls SysEx on out-of-range channel indices)"
            )
        return channel

    def validate_u7(self, value: int, *, name: str = "value") -> int:
        """Hard bounds check for 7-bit MIDI data bytes (0..127)."""
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 127:
            raise OutOfBoundsError(f"{name} must be an int in 0..127, got {value!r}")
        return value

    def validate_object_id(self, object_id: int) -> int:
        """Hard bounds check for Kurzweil 14-bit object IDs (0..16383)."""
        if isinstance(object_id, bool) or not isinstance(object_id, int) or not 0 <= object_id <= 16383:
            raise OutOfBoundsError(f"object_id must be an int in 0..16383, got {object_id!r}")
        return object_id

    def check_write_allowed(
        self,
        object_id: int,
        *,
        object_type: str = "program",
        occupied_ids: Collection[int] | None = None,
        allow_overwrite_id: int | None = None,
        require_verified_empty: bool = False,
    ) -> int:
        """Verify that writing to (object_type, object_id) is permitted under zero-overwrite rules."""
        self.validate_object_id(object_id)
        otype = _normalize_object_type(object_type)
        if object_id < self.factory_id_limit:
            raise FactoryOverwriteError(
                f"Refusing to write to Factory ID {object_id} (< {self.factory_id_limit}). "
                f"User IDs start at {self.factory_id_limit}."
            )

        known_occupied = self.snapshot_occupied(otype) | set(occupied_ids or ())
        if object_id in known_occupied and allow_overwrite_id != object_id:
            raise OccupiedSlotError(
                f"Refusing to overwrite occupied {otype} User ID {object_id}. "
                "Use an empty slot (e.g., scratch range "
                f"{self.scratch_id_min}..{self.scratch_id_max}) or explicitly pass "
                f"allow_overwrite_id={object_id}."
            )
        if (
            require_verified_empty
            and allow_overwrite_id != object_id
            and (otype, object_id) not in self._verified_empty_ids
        ):
            raise OccupiedSlotError(
                f"Refusing to write unverified {otype} User ID {object_id}: slot emptiness "
                "has not been verified. Probe the slot first or explicitly pass "
                f"allow_overwrite_id={object_id}."
            )
        return object_id

    def check_delete_allowed(
        self,
        object_id: int,
        *,
        object_type: str = "program",
        occupied_ids: Collection[int] | None = None,
        allow_delete_id: int | None = None,
        require_verified_empty: bool = False,
    ) -> int:
        """Verify that deleting (object_type, object_id) will not touch Factory/protected objects."""
        self.validate_object_id(object_id)
        otype = _normalize_object_type(object_type)
        if object_id < self.factory_id_limit:
            raise FactoryOverwriteError(
                f"Refusing to delete Factory ID {object_id} (< {self.factory_id_limit})."
            )

        if (otype, object_id) in self._active_scratch_ids:
            return object_id

        known_occupied = self.snapshot_occupied(otype) | set(occupied_ids or ())
        if object_id in known_occupied and allow_delete_id != object_id:
            raise OccupiedSlotError(
                f"Refusing to delete pre-existing occupied {otype} User ID {object_id} "
                "without explicit override."
            )
        if (
            require_verified_empty
            and allow_delete_id != object_id
            and (otype, object_id) not in self._verified_empty_ids
        ):
            raise OccupiedSlotError(
                f"Refusing to delete unverified {otype} User ID {object_id}: slot occupancy "
                "has not been verified empty. Pass allow_delete_id explicitly to override."
            )
        return object_id

    def allocate_scratch_slot(
        self,
        *,
        object_type: str = "program",
        occupied_ids: Collection[int] | None = None,
    ) -> int:
        """Allocate the lowest verified-empty User ID in [scratch_id_min, scratch_id_max]."""
        otype = _normalize_object_type(object_type)
        active_for_type = {oid for t, oid in self._active_scratch_ids if t == otype}
        blocked = self.snapshot_occupied(otype) | active_for_type | set(occupied_ids or ())
        for candidate in range(self.scratch_id_min, self.scratch_id_max + 1):
            if candidate >= self.factory_id_limit and candidate not in blocked:
                self._active_scratch_ids.add((otype, candidate))
                return candidate
        raise ScratchSlotExhaustedError(
            f"No empty {otype} scratch slots available in {self.scratch_id_min}..{self.scratch_id_max}"
        )

    def release_scratch_slot(self, slot_id: int, object_type: str = "program") -> None:
        """Release a previously allocated scratch slot."""
        self._active_scratch_ids.discard((_normalize_object_type(object_type), slot_id))

    @contextmanager
    def scratch_slot_session(
        self,
        *,
        object_type: str = "program",
        occupied_ids: Collection[int] | None = None,
        occupied_ids_provider: Callable[[], Collection[int]] | None = None,
        delete_fn: Callable[[int], None] | None = None,
        keep: bool = False,
    ) -> Iterator[int]:
        """Allocate a verified-empty scratch slot in 4900..4999 and auto-delete it on exit."""
        otype = _normalize_object_type(object_type)
        snapshot: set[int] = set(occupied_ids or ())
        if occupied_ids_provider is not None:
            fetched = set(occupied_ids_provider())
            self.record_occupied(fetched, object_type=otype)
            snapshot.update(fetched)

        slot_id = self.allocate_scratch_slot(object_type=otype, occupied_ids=snapshot)
        try:
            yield slot_id
        finally:
            try:
                if not keep and delete_fn is not None:
                    self.check_delete_allowed(
                        slot_id, object_type=otype, occupied_ids=snapshot
                    )
                    delete_fn(slot_id)
                    self.mark_slot_free(slot_id, object_type=otype)
                elif keep:
                    self.mark_slot_occupied(slot_id, object_type=otype)
            finally:
                self.release_scratch_slot(slot_id, object_type=otype)
