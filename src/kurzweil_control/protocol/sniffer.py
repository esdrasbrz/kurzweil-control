"""Passive MIDI bridge & JSONL logger decoding Kurzweil PC4 F0 07 46 01 SysEx exchanges."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from kurzweil_control.midi.transport import MidiTransport
from kurzweil_control.protocol.bitstream import PC4_SYSEX_PREFIX, parse_pc4_envelope

SnifferDirection = Literal["editor_to_synth", "synth_to_editor"]
SnifferPacketKind = Literal["pc4_sysex", "sysex", "channel"]


@dataclass(frozen=True)
class SnifferRecord:
    """Single decoded MIDI packet logged by the passive bridge."""

    timestamp_iso: str
    monotonic_s: float
    direction: SnifferDirection
    kind: SnifferPacketKind
    length: int
    raw_hex: str
    pc4_header: dict[str, int | None] | None = None
    unpacked_hex: str | None = None
    unpacked_ascii: str | None = None

    def to_jsonl(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


def _ascii_preview(data: bytes, max_chars: int = 128) -> str:
    return "".join(chr(b) if 32 <= b < 127 else "." for b in data[:max_chars])


def decode_sniffer_packet(
    raw: bytes | bytearray,
    *,
    direction: SnifferDirection,
    monotonic_s: float | None = None,
) -> SnifferRecord:
    """Decode any MIDI message into a structured SnifferRecord with PC4 7-bit unpacking."""
    data = bytes(raw)
    ts = datetime.now(UTC).isoformat()
    mono = time.monotonic() if monotonic_s is None else monotonic_s

    if len(data) >= 7 and data.startswith(PC4_SYSEX_PREFIX) and data[-1] == 0xF7:
        try:
            env = parse_pc4_envelope(data)
        except ValueError:
            env = None
        if env is not None:
            header: dict[str, int | None] = {
                "device_id": env.device_id,
                "command": env.command,
                "field_a": env.field_a,
                "field_b": env.field_b,
                "sub": env.sub,
                "status": env.status,
            }
            unpacked = env.payload_8bit
            return SnifferRecord(
                timestamp_iso=ts,
                monotonic_s=mono,
                direction=direction,
                kind="pc4_sysex",
                length=len(data),
                raw_hex=data.hex(" "),
                pc4_header=header,
                unpacked_hex=unpacked.hex(" ") if unpacked else None,
                unpacked_ascii=_ascii_preview(unpacked) if unpacked else None,
            )

    kind: SnifferPacketKind = "sysex" if (data and data[0] == 0xF0) else "channel"
    return SnifferRecord(
        timestamp_iso=ts,
        monotonic_s=mono,
        direction=direction,
        kind=kind,
        length=len(data),
        raw_hex=data.hex(" "),
    )


def diff_sniffer_records(a: SnifferRecord, b: SnifferRecord) -> dict[str, Any]:
    """Compare two decoded PC4 SysEx records byte-by-byte on both raw and 7-bit-unpacked payloads."""
    raw_a = bytes.fromhex(a.raw_hex) if a.raw_hex else b""
    raw_b = bytes.fromhex(b.raw_hex) if b.raw_hex else b""
    unp_a = bytes.fromhex(a.unpacked_hex) if a.unpacked_hex else b""
    unp_b = bytes.fromhex(b.unpacked_hex) if b.unpacked_hex else b""

    def _byte_diffs(x: bytes, y: bytes) -> list[dict[str, int | None]]:
        out: list[dict[str, int | None]] = []
        for idx in range(max(len(x), len(y))):
            bx = x[idx] if idx < len(x) else None
            by = y[idx] if idx < len(y) else None
            if bx != by:
                out.append({"offset": idx, "before": bx, "after": by})
        return out

    return {
        "raw_len_before": len(raw_a),
        "raw_len_after": len(raw_b),
        "raw_diffs": _byte_diffs(raw_a, raw_b),
        "unpacked_len_before": len(unp_a),
        "unpacked_len_after": len(unp_b),
        "unpacked_diffs": _byte_diffs(unp_a, unp_b),
    }


class MidiSnifferBridge:
    """Bidirectional passive MIDI bridge logging raw + 7-bit-unpacked PC4 SysEx to JSONL."""

    def __init__(
        self,
        editor_transport: MidiTransport,
        synth_transport: MidiTransport,
        *,
        log_path: Path | str | None = None,
    ) -> None:
        self._editor = editor_transport
        self._synth = synth_transport
        self._log_path = Path(log_path) if log_path is not None else None
        self._records: list[SnifferRecord] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def records(self) -> list[SnifferRecord]:
        with self._lock:
            return list(self._records)

    def _record_and_log(self, rec: SnifferRecord) -> None:
        with self._lock:
            self._records.append(rec)
            if self._log_path is not None:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8") as fh:
                    fh.write(rec.to_jsonl() + "\n")

    def relay_once(
        self,
        direction: SnifferDirection,
        raw: bytes | bytearray,
    ) -> SnifferRecord:
        """Forward a single packet passively and decode + log it."""
        data = bytes(raw)
        if direction == "editor_to_synth":
            self._synth.send(data)
        else:
            self._editor.send(data)
        rec = decode_sniffer_packet(data, direction=direction)
        self._record_and_log(rec)
        return rec

    def _pump_loop(
        self,
        src: MidiTransport,
        direction: SnifferDirection,
        poll_timeout_s: float = 0.05,
    ) -> None:
        while not self._stop_event.is_set():
            msg = src.receive(timeout_s=poll_timeout_s)
            if msg is not None:
                self.relay_once(direction, msg)

    def start(self) -> None:
        """Start background bidirectional relay threads."""
        if self._threads:
            return
        self._stop_event.clear()
        t1 = threading.Thread(
            target=self._pump_loop,
            args=(self._editor, "editor_to_synth"),
            name="kurzweil-sniff-e2s",
            daemon=True,
        )
        t2 = threading.Thread(
            target=self._pump_loop,
            args=(self._synth, "synth_to_editor"),
            name="kurzweil-sniff-s2e",
            daemon=True,
        )
        self._threads = [t1, t2]
        for t in self._threads:
            t.start()

    def stop(self, timeout_s: float = 1.0) -> None:
        """Stop background relay threads cleanly."""
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=timeout_s)
        self._threads.clear()

    def __enter__(self) -> MidiSnifferBridge:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
