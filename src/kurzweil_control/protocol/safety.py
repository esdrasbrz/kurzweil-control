"""Hardware safety gate protecting Factory IDs, occupied User slots, and SysEx parameter bounds."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager

from kurzweil_control.config import SafetyConfig


class SafetyViolationError(RuntimeError):
    """Base error raised when an operation violates hardware safety rules."""


class OutOfBoundsError(SafetyViolationError):
    """Raised when a channel, parameter, or object ID is outside firmware-safe bounds."""


class FactoryOverwriteError(SafetyViolationError):
    """Raised when attempting to write or delete a Factory object ID (< 4096)."""


class OccupiedSlotError(SafetyViolationError):
    """Raised when attempting to overwrite or delete an already-occupied User ID."""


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
        allow_overwrite_occupied: bool | None = None,
        initial_occupied_ids: Collection[int] = (),
    ) -> None:
        base = config or SafetyConfig()
        self.config = SafetyConfig(
            factory_id_limit=(
                base.factory_id_limit if factory_id_limit is None else factory_id_limit
            ),
            scratch_id_min=base.scratch_id_min if scratch_id_min is None else scratch_id_min,
            scratch_id_max=base.scratch_id_max if scratch_id_max is None else scratch_id_max,
            allow_overwrite_occupied=(
                base.allow_overwrite_occupied
                if allow_overwrite_occupied is None
                else allow_overwrite_occupied
            ),
        )
        self._occupied_ids: set[int] = set(initial_occupied_ids)
        self._active_scratch_ids: set[int] = set()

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
    def allow_overwrite_occupied(self) -> bool:
        return self.config.allow_overwrite_occupied

    @property
    def occupied_ids(self) -> frozenset[int]:
        return frozenset(self._occupied_ids)

    @property
    def active_scratch_ids(self) -> frozenset[int]:
        return frozenset(self._active_scratch_ids)

    def record_occupied(self, object_ids: Collection[int], *, replace: bool = False) -> None:
        """Record known occupied User object IDs from a hardware directory snapshot."""
        if replace:
            self._occupied_ids = set(object_ids)
        else:
            self._occupied_ids.update(object_ids)

    def mark_slot_occupied(self, object_id: int) -> None:
        self.validate_object_id(object_id)
        self._occupied_ids.add(object_id)

    def mark_slot_free(self, object_id: int) -> None:
        self._occupied_ids.discard(object_id)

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
        occupied_ids: Collection[int] | None = None,
        allow_overwrite_id: int | None = None,
    ) -> int:
        """Verify that writing to object_id is permitted under the zero-overwrite policy."""
        self.validate_object_id(object_id)
        if object_id < self.factory_id_limit:
            raise FactoryOverwriteError(
                f"Refusing to write to Factory ID {object_id} (< {self.factory_id_limit}). "
                f"User IDs start at {self.factory_id_limit}."
            )

        known_occupied = self._occupied_ids | set(occupied_ids or ())
        if object_id in known_occupied and not (
            self.allow_overwrite_occupied or allow_overwrite_id == object_id
        ):
            raise OccupiedSlotError(
                f"Refusing to overwrite occupied User ID {object_id}. "
                "Use an empty slot (e.g., scratch range "
                f"{self.scratch_id_min}..{self.scratch_id_max}) or explicitly pass "
                f"allow_overwrite_id={object_id}."
            )
        return object_id

    def check_delete_allowed(
        self,
        object_id: int,
        *,
        occupied_ids: Collection[int] | None = None,
        allow_delete_id: int | None = None,
    ) -> int:
        """Verify that deleting object_id will not touch Factory or protected User objects."""
        self.validate_object_id(object_id)
        if object_id < self.factory_id_limit:
            raise FactoryOverwriteError(
                f"Refusing to delete Factory ID {object_id} (< {self.factory_id_limit})."
            )

        if object_id in self._active_scratch_ids:
            return object_id

        known_occupied = self._occupied_ids | set(occupied_ids or ())
        if object_id in known_occupied and not (
            self.allow_overwrite_occupied or allow_delete_id == object_id
        ):
            raise OccupiedSlotError(
                f"Refusing to delete pre-existing occupied User ID {object_id} without explicit override."
            )
        return object_id

    def allocate_scratch_slot(
        self,
        *,
        occupied_ids: Collection[int] | None = None,
    ) -> int:
        """Allocate the lowest verified-empty User ID in [scratch_id_min, scratch_id_max]."""
        blocked = self._occupied_ids | self._active_scratch_ids | set(occupied_ids or ())
        for candidate in range(self.scratch_id_min, self.scratch_id_max + 1):
            if candidate >= self.factory_id_limit and candidate not in blocked:
                self._active_scratch_ids.add(candidate)
                return candidate
        raise ScratchSlotExhaustedError(
            f"No empty scratch slots available in {self.scratch_id_min}..{self.scratch_id_max}"
        )

    def release_scratch_slot(self, slot_id: int) -> None:
        """Release a previously allocated scratch slot."""
        self._active_scratch_ids.discard(slot_id)

    @contextmanager
    def scratch_slot_session(
        self,
        *,
        occupied_ids: Collection[int] | None = None,
        occupied_ids_provider: Callable[[], Collection[int]] | None = None,
        delete_fn: Callable[[int], None] | None = None,
        keep: bool = False,
    ) -> Iterator[int]:
        """Allocate a verified-empty scratch slot in 4900..4999 and auto-delete it on exit."""
        snapshot: set[int] = set(occupied_ids or ())
        if occupied_ids_provider is not None:
            fetched = set(occupied_ids_provider())
            self.record_occupied(fetched)
            snapshot.update(fetched)

        slot_id = self.allocate_scratch_slot(occupied_ids=snapshot)
        try:
            yield slot_id
        finally:
            try:
                if not keep and delete_fn is not None:
                    self.check_delete_allowed(slot_id, occupied_ids=snapshot)
                    delete_fn(slot_id)
                    self.mark_slot_free(slot_id)
                elif keep:
                    self.mark_slot_occupied(slot_id)
            finally:
                self.release_scratch_slot(slot_id)
