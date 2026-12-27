"""USB MIDI & SysEx transport layer (RtMidi hardware + Mock test transport)."""

from __future__ import annotations

import contextlib
import queue
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

KURZWEIL_MANUFACTURER_ID = 0x07

KURZWEIL_FAMILY_MODELS: dict[tuple[int, int], str] = {
    (0x0046, 0x0001): "PC4",
    (0x0046, 0x0002): "PC4-7",
    (0x0047, 0x0001): "K2700",
    (0x0044, 0x0001): "Forte",
    (0x0040, 0x0001): "PC3",
}


class MidiTransportError(RuntimeError):
    """Base error for MIDI transport operations."""


class MidiPortNotFoundError(MidiTransportError):
    """Raised when a requested MIDI input or output port cannot be found."""


class SysExError(MidiTransportError):
    """Base error for SysEx framing or responder failures."""


class SysExFramingError(SysExError):
    """Raised when a SysEx packet is malformed, truncated, or unterminated."""


class SysExResponderTimeoutError(SysExError):
    """Raised when the synthesizer does not reply to a SysEx query in time."""


@dataclass(frozen=True)
class DeviceInquiryReply:
    """Decoded MIDI Universal Device Inquiry reply (F0 7E <ch> 06 02 ... F7)."""

    raw: bytes
    channel: int
    manufacturer_id: bytes
    family_code: int
    member_code: int
    firmware_bytes: bytes
    firmware_version: str
    is_kurzweil: bool
    model_name: str


def validate_sysex_frame(data: bytes | Sequence[int]) -> bytes:
    """Validate that a byte sequence is a complete, well-formed MIDI SysEx packet."""
    raw = bytes(data)
    if len(raw) < 2:
        raise SysExFramingError(f"SysEx frame too short ({len(raw)} bytes)")
    if raw[0] != 0xF0:
        raise SysExFramingError(f"SysEx frame must start with 0xF0, got 0x{raw[0]:02X}")
    if raw[-1] != 0xF7:
        raise SysExFramingError(
            f"Unterminated/truncated SysEx frame (missing trailing 0xF7, last byte=0x{raw[-1]:02X}, len={len(raw)})"
        )
    for idx, b in enumerate(raw[1:-1], start=1):
        if b >= 0x80:
            raise SysExFramingError(
                f"Illegal high-bit byte 0x{b:02X} inside SysEx payload at offset {idx}"
            )
    return raw


def build_universal_device_inquiry(device_id: int = 0x7F) -> bytes:
    """Build standard MIDI Universal Device Inquiry request (F0 7E <dev> 06 01 F7)."""
    if not 0 <= device_id <= 0x7F:
        raise ValueError(f"device_id must be 0..127, got {device_id}")
    return bytes([0xF0, 0x7E, device_id, 0x06, 0x01, 0xF7])


def parse_universal_device_inquiry(data: bytes | Sequence[int]) -> DeviceInquiryReply:
    """Parse a MIDI Universal Device Inquiry reply frame."""
    raw = validate_sysex_frame(data)
    if len(raw) < 15 or raw[1] != 0x7E or raw[3] != 0x06 or raw[4] != 0x02:
        raise SysExFramingError(
            f"Not a Universal Device Inquiry reply: {raw[:8].hex(' ')}"
        )

    channel = raw[2]
    idx = 5
    if raw[idx] == 0x00:
        if len(raw) < 17:
            raise SysExFramingError("Truncated extended-manufacturer Device Inquiry reply")
        manufacturer_id = raw[idx : idx + 3]
        idx += 3
    else:
        manufacturer_id = raw[idx : idx + 1]
        idx += 1

    if len(raw) < idx + 9:
        raise SysExFramingError(f"Truncated Device Inquiry reply (len={len(raw)})")

    family_code = raw[idx] | (raw[idx + 1] << 7)
    member_code = raw[idx + 2] | (raw[idx + 3] << 7)
    firmware_bytes = raw[idx + 4 : idx + 8]

    if all(32 <= b < 127 for b in firmware_bytes):
        firmware_version = firmware_bytes.decode("ascii").strip()
    else:
        firmware_version = ".".join(str(b) for b in firmware_bytes)

    is_kurzweil = manufacturer_id == bytes([KURZWEIL_MANUFACTURER_ID])
    if is_kurzweil:
        model_name = KURZWEIL_FAMILY_MODELS.get(
            (family_code, member_code),
            f"Kurzweil (0x{family_code:04X}/0x{member_code:04X})",
        )
    else:
        model_name = f"Unknown (mfr={manufacturer_id.hex()})"

    return DeviceInquiryReply(
        raw=raw,
        channel=channel,
        manufacturer_id=manufacturer_id,
        family_code=family_code,
        member_code=member_code,
        firmware_bytes=firmware_bytes,
        firmware_version=firmware_version,
        is_kurzweil=is_kurzweil,
        model_name=model_name,
    )


class MidiTransport(ABC):
    """Abstract bidirectional MIDI + SysEx transport interface."""

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """Whether the MIDI ports are currently open."""

    @abstractmethod
    def open(self) -> None:
        """Open bidirectional MIDI ports."""

    @abstractmethod
    def close(self) -> None:
        """Close MIDI ports safely."""

    def __enter__(self) -> MidiTransport:
        self.open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @abstractmethod
    def send(self, message: bytes | Sequence[int]) -> None:
        """Send a raw MIDI message (channel message or SysEx)."""

    def send_sysex(self, message: bytes | Sequence[int]) -> None:
        """Validate SysEx framing and transmit over MIDI."""
        validated = validate_sysex_frame(message)
        self.send(validated)

    @abstractmethod
    def receive(self, timeout_s: float = 1.0) -> bytes | None:
        """Receive the next incoming MIDI message, or None on timeout."""

    def drain_input(self) -> list[bytes]:
        """Drain and return any already-queued incoming MIDI messages."""
        drained: list[bytes] = []
        while True:
            msg = self.receive(timeout_s=0.0)
            if msg is None:
                break
            drained.append(msg)
        return drained

    def transact_sysex(
        self,
        request: bytes | Sequence[int],
        *,
        timeout_s: float = 1.5,
        predicate: Callable[[bytes], bool] | None = None,
        expected_replies: int = 1,
        drain_before: bool = True,
    ) -> list[bytes]:
        """Send a SysEx request and wait for matching SysEx reply frames with watchdog."""
        if expected_replies < 1:
            raise ValueError("expected_replies must be >= 1")
        req_bytes = validate_sysex_frame(request)
        if drain_before:
            self.drain_input()
        self.send_sysex(req_bytes)

        replies: list[bytes] = []
        deadline = time.monotonic() + timeout_s
        while len(replies) < expected_replies:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SysExResponderTimeoutError(
                    f"Timed out after {timeout_s:.2f}s waiting for SysEx reply "
                    f"(received {len(replies)}/{expected_replies}, request={req_bytes[:10].hex(' ')})"
                )
            msg = self.receive(timeout_s=remaining)
            if msg is None:
                continue
            if not msg:
                continue
            if msg[0] == 0xF0:
                # SysEx watchdog: fail immediately on truncated / unterminated packets
                validated = validate_sysex_frame(msg)
                if predicate is None or predicate(validated):
                    replies.append(validated)
            elif msg[-1] == 0xF7:
                raise SysExFramingError(
                    f"Received orphaned SysEx fragment ending in 0xF7 without leading 0xF0 (len={len(msg)})"
                )
        return replies

    def universal_device_inquiry(
        self,
        device_id: int = 0x7F,
        timeout_s: float = 1.5,
    ) -> DeviceInquiryReply:
        """Send Universal Device Inquiry (F0 7E <dev> 06 01 F7) and parse the reply."""
        req = build_universal_device_inquiry(device_id=device_id)
        replies = self.transact_sysex(
            req,
            timeout_s=timeout_s,
            predicate=lambda m: len(m) >= 5 and m[1] == 0x7E and m[3] == 0x06 and m[4] == 0x02,
            expected_replies=1,
        )
        return parse_universal_device_inquiry(replies[0])


def _match_port_index(ports: Sequence[str], port_name: str | int) -> tuple[int, str]:
    if isinstance(port_name, int):
        if 0 <= port_name < len(ports):
            return port_name, ports[port_name]
        raise MidiPortNotFoundError(
            f"MIDI port index {port_name} out of range (available: {list(ports)})"
        )
    # Exact match first
    for idx, name in enumerate(ports):
        if name == port_name:
            return idx, name
    # Case-insensitive exact match
    target = port_name.lower()
    for idx, name in enumerate(ports):
        if name.lower() == target:
            return idx, name
    # Case-insensitive substring match
    for idx, name in enumerate(ports):
        if target in name.lower():
            return idx, name
    raise MidiPortNotFoundError(
        f"MIDI port {port_name!r} not found. Available ports: {list(ports)}"
    )


class RtMidiTransport(MidiTransport):
    """Low-latency bidirectional USB MIDI/SysEx transport using python-rtmidi."""

    def __init__(
        self,
        port_name: str | int = "PC4",
        *,
        in_port_name: str | int | None = None,
        out_port_name: str | int | None = None,
        client_name: str = "kurzweil-control",
        queue_size_limit: int = 4096,
    ) -> None:
        if isinstance(queue_size_limit, bool) or not isinstance(queue_size_limit, int) or queue_size_limit < 1:
            raise ValueError(f"queue_size_limit must be a positive int, got {queue_size_limit!r}")
        self._in_port_spec = port_name if in_port_name is None else in_port_name
        self._out_port_spec = port_name if out_port_name is None else out_port_name
        self._client_name = client_name
        self._queue_size_limit = queue_size_limit
        self._midi_in: Any = None
        self._midi_out: Any = None
        self._rx_queue: queue.Queue[bytes] = queue.Queue(maxsize=self._queue_size_limit)
        self._resolved_in_name: str | None = None
        self._resolved_out_name: str | None = None

    @staticmethod
    def list_input_ports() -> list[str]:
        import rtmidi

        midi_in = rtmidi.MidiIn()
        try:
            return list(midi_in.get_ports())
        finally:
            midi_in.delete()

    @staticmethod
    def list_output_ports() -> list[str]:
        import rtmidi

        midi_out = rtmidi.MidiOut()
        try:
            return list(midi_out.get_ports())
        finally:
            midi_out.delete()

    @property
    def is_open(self) -> bool:
        return self._midi_in is not None and self._midi_out is not None

    @property
    def resolved_in_port(self) -> str | None:
        return self._resolved_in_name

    @property
    def resolved_out_port(self) -> str | None:
        return self._resolved_out_name

    def _on_midi_message(self, event: tuple[list[int], float], _data: Any = None) -> None:
        msg, _delta = event
        if not msg:
            return
        raw = bytes(msg)
        for _ in range(4):
            try:
                self._rx_queue.put_nowait(raw)
                return
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    self._rx_queue.get_nowait()

    def open(self) -> None:
        if self.is_open:
            return
        import rtmidi

        midi_in = rtmidi.MidiIn(name=f"{self._client_name}-in", queue_size_limit=self._queue_size_limit)
        midi_out = rtmidi.MidiOut(name=f"{self._client_name}-out")
        try:
            in_ports = list(midi_in.get_ports())
            out_ports = list(midi_out.get_ports())
            in_idx, in_name = _match_port_index(in_ports, self._in_port_spec)
            out_idx, out_name = _match_port_index(out_ports, self._out_port_spec)

            # CRITICAL: enable SysEx reception, suppress MIDI clock & active sensing noise
            midi_in.ignore_types(sysex=False, timing=True, active_sense=True)
            midi_in.set_callback(self._on_midi_message)
            midi_in.open_port(in_idx)
            midi_out.open_port(out_idx)

            self._midi_in = midi_in
            self._midi_out = midi_out
            self._resolved_in_name = in_name
            self._resolved_out_name = out_name
        except Exception:
            with contextlib.suppress(Exception):
                midi_in.close_port()
            with contextlib.suppress(Exception):
                midi_out.close_port()
            midi_in.delete()
            midi_out.delete()
            raise

    def close(self) -> None:
        if self._midi_in is not None:
            try:
                self._midi_in.cancel_callback()
                self._midi_in.close_port()
            finally:
                self._midi_in.delete()
                self._midi_in = None
        if self._midi_out is not None:
            try:
                self._midi_out.close_port()
            finally:
                self._midi_out.delete()
                self._midi_out = None

    def send(self, message: bytes | Sequence[int]) -> None:
        if not self.is_open:
            raise MidiTransportError("MIDI transport is not open")
        self._midi_out.send_message(list(bytes(message)))

    def receive(self, timeout_s: float = 1.0) -> bytes | None:
        if not self.is_open:
            raise MidiTransportError("MIDI transport is not open")
        try:
            if timeout_s <= 0:
                return self._rx_queue.get_nowait()
            return self._rx_queue.get(timeout=timeout_s)
        except queue.Empty:
            return None


class MockMidiTransport(MidiTransport):
    """In-memory deterministic MIDI transport for unit testing without hardware."""

    def __init__(self, *, auto_open: bool = True) -> None:
        self._open = auto_open
        self.sent_messages: list[bytes] = []
        self._rx_queue: queue.Queue[bytes] = queue.Queue()
        self._responders: list[Callable[[bytes], bytes | list[bytes] | None]] = []

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def queue_reply(self, message: bytes | Sequence[int]) -> None:
        """Enqueue a raw incoming MIDI message to be returned by receive()."""
        self._rx_queue.put(bytes(message))

    def add_responder(
        self,
        fn: Callable[[bytes], bytes | list[bytes] | None],
    ) -> None:
        """Register a callback invoked whenever send() is called to synthesize replies."""
        self._responders.append(fn)

    def clear_history(self) -> None:
        self.sent_messages.clear()

    def send(self, message: bytes | Sequence[int]) -> None:
        if not self._open:
            raise MidiTransportError("MockMidiTransport is closed")
        raw = bytes(message)
        self.sent_messages.append(raw)
        for responder in self._responders:
            reply = responder(raw)
            if reply is None:
                continue
            if isinstance(reply, (bytes, bytearray)):
                self._rx_queue.put(bytes(reply))
            else:
                for item in reply:
                    self._rx_queue.put(bytes(item))

    def receive(self, timeout_s: float = 1.0) -> bytes | None:
        if not self._open:
            raise MidiTransportError("MockMidiTransport is closed")
        try:
            if timeout_s <= 0:
                return self._rx_queue.get_nowait()
            return self._rx_queue.get(timeout=timeout_s)
        except queue.Empty:
            return None
