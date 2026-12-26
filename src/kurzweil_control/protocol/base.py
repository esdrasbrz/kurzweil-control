"""Abstract KurzweilAdapter interface extensible across PC4, Forte, K2700, PC3, and K2x00."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from kurzweil_control.midi.transport import DeviceInquiryReply, MidiTransport
from kurzweil_control.protocol.safety import SafetyGuard

ObjectType = Literal["program", "multi", "fx_chain", "keymap", "song", "qa_bank", "other"]
SynthMode = Literal["program", "multi"]


@dataclass(frozen=True)
class ObjectSummary:
    """Lightweight directory entry for a Kurzweil synthesizer object."""

    object_id: int
    object_type: ObjectType
    name: str
    is_factory: bool
    size_bytes: int | None = None


@dataclass(frozen=True)
class ChannelState:
    """Live per-channel multi-timbral state (16 channels, 0-indexed 0..15)."""

    channel: int
    program_id: int
    pan: int = 64
    volume: int = 127
    muted: bool = False
    program_name: str = ""


class KurzweilAdapter(ABC):
    """Model-agnostic protocol adapter interface for Kurzweil synthesizers."""

    def __init__(
        self,
        transport: MidiTransport,
        *,
        device_id: int = 0,
        safety: SafetyGuard | None = None,
    ) -> None:
        self._transport = transport
        self._safety = safety or SafetyGuard()
        self._device_id = self._safety.validate_u7(device_id, name="device_id")

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Canonical Kurzweil model identifier (e.g. 'pc4', 'k2700', 'forte', 'pc3', 'k2000')."""

    @property
    def transport(self) -> MidiTransport:
        return self._transport

    @property
    def safety(self) -> SafetyGuard:
        return self._safety

    @property
    def device_id(self) -> int:
        return self._device_id

    def identify(self, *, timeout_s: float = 1.5) -> DeviceInquiryReply:
        """Query synthesizer identity via standard MIDI Universal Device Inquiry."""
        return self._transport.universal_device_inquiry(timeout_s=timeout_s)

    @abstractmethod
    def set_mode(self, mode: SynthMode) -> None:
        """Switch the synthesizer between Program Mode and Multi Mode."""

    @abstractmethod
    def select_program(self, program_id: int, *, channel: int = 0) -> None:
        """Select a Program by ID on the specified MIDI channel (0..15)."""

    @abstractmethod
    def select_multi(self, multi_id: int) -> None:
        """Select a Multi by ID."""

    @abstractmethod
    def list_objects(
        self,
        object_type: ObjectType = "program",
        *,
        user_only: bool = False,
    ) -> list[ObjectSummary]:
        """List objects present in the synthesizer's Object Directory."""

    def get_occupied_user_ids(self, object_type: ObjectType = "program") -> set[int]:
        """Return all currently occupied User IDs for the given object type."""
        entries = self.list_objects(object_type=object_type, user_only=True)
        occupied = {
            entry.object_id
            for entry in entries
            if not entry.is_factory and entry.object_id >= self._safety.factory_id_limit
        }
        self._safety.record_occupied(occupied)
        return occupied

    @abstractmethod
    def read_object(self, object_type: ObjectType, object_id: int) -> bytes:
        """Read the raw object payload for the given object type and ID."""

    @abstractmethod
    def write_object(
        self,
        object_type: ObjectType,
        object_id: int,
        data: bytes,
        *,
        allow_overwrite_id: int | None = None,
    ) -> None:
        """Write a raw object payload to a verified-safe User ID."""

    @abstractmethod
    def delete_object(
        self,
        object_type: ObjectType,
        object_id: int,
        *,
        allow_delete_id: int | None = None,
    ) -> None:
        """Delete a verified-safe User object (never Factory or protected User slots)."""

    @abstractmethod
    def read_channel_states(self) -> list[ChannelState]:
        """Read the live 16-channel multi-timbral program/pan/volume state."""

    @abstractmethod
    def get_edit_param(self, param_path: str, *, layer: int = 1) -> Any:
        """Read a live Edit Buffer parameter value."""

    @abstractmethod
    def set_edit_param(self, param_path: str, value: Any, *, layer: int = 1) -> None:
        """Modify a live Edit Buffer parameter without writing flash memory."""

    def send_controller(self, cc: int, value: int, *, channel: int = 0) -> None:
        """Send a real-time MIDI Control Change message with safety bounds checks."""
        ch = self._safety.validate_channel(channel)
        c = self._safety.validate_u7(cc, name="cc")
        v = self._safety.validate_u7(value, name="value")
        self._transport.send(bytes([0xB0 | ch, c, v]))
