"""High-level MIDI validation player with guaranteed All-Notes-Off panic cleanup."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from kurzweil_control.midi.transport import MidiTransport

_NOTE_OFFSETS: dict[str, int] = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "FB": 4,
    "E#": 5,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
    "CB": 11,
    "B#": 0,
}
_CANONICAL_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d)$")

CC_MOD_WHEEL = 1
CC_BANK_SELECT_MSB = 0
CC_BANK_SELECT_LSB = 32
CC_VOLUME = 7
CC_PAN = 10
CC_SUSTAIN = 64
CC_ALL_SOUND_OFF = 120
CC_ALL_NOTES_OFF = 123


def parse_note(note: int | str) -> int:
    """Convert a MIDI note number (0..127) or pitch name (e.g. 'C4' -> 60, 'F#3' -> 54) to int."""
    if isinstance(note, int) and not isinstance(note, bool):
        if not 0 <= note <= 127:
            raise ValueError(f"MIDI note out of range 0..127: {note}")
        return note
    if not isinstance(note, str):
        raise TypeError(f"Expected int or str for note, got {type(note).__name__}")

    stripped = note.strip()
    if stripped.isdigit():
        val = int(stripped)
        if not 0 <= val <= 127:
            raise ValueError(f"MIDI note out of range 0..127: {val}")
        return val

    match = _NOTE_RE.match(stripped)
    if not match:
        raise ValueError(f"Invalid note name: {note!r}")
    letter, accidental, octave_str = match.groups()
    key = (letter + accidental).upper()
    octave = int(octave_str)
    # Handle enharmonic edge cases B# / Cb across octave boundaries
    semitone = _NOTE_OFFSETS[key]
    if key == "B#":
        octave += 1
    elif key == "CB":
        octave -= 1
    midi_num = (octave + 1) * 12 + semitone
    if not 0 <= midi_num <= 127:
        raise ValueError(f"Note {note!r} resolves outside MIDI range 0..127 ({midi_num})")
    return midi_num


def note_name(midi_note: int) -> str:
    """Convert a MIDI note number (0..127) to canonical pitch name (60 -> 'C4')."""
    if not 0 <= midi_note <= 127:
        raise ValueError(f"MIDI note out of range 0..127: {midi_note}")
    octave = (midi_note // 12) - 1
    return f"{_CANONICAL_NAMES[midi_note % 12]}{octave}"


def _validate_channel(channel: int) -> int:
    if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel <= 15:
        raise ValueError(f"MIDI channel must be an int in 0..15, got {channel!r}")
    return channel


def _validate_u7(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 127:
        raise ValueError(f"{label} must be an int in 0..127, got {value!r}")
    return value


@dataclass(frozen=True)
class MidiEvent:
    """Timed MIDI event for play_sequence()."""

    time_s: float
    kind: Literal["note_on", "note_off", "cc", "program_change", "pitch_bend", "raw"]
    channel: int = 0
    data1: int = 0
    data2: int = 0
    raw: bytes | None = None


class MidiPlayer:
    """Sends MIDI notes, chords, sequences, and CC sweeps with panic safety."""

    def __init__(
        self,
        transport: MidiTransport,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._transport = transport
        self._sleep = sleep_fn

    @property
    def transport(self) -> MidiTransport:
        return self._transport

    def note_on(self, note: int | str, velocity: int = 90, channel: int = 0) -> None:
        ch = _validate_channel(channel)
        n = parse_note(note)
        vel = _validate_u7(velocity, "velocity")
        self._transport.send(bytes([0x90 | ch, n, vel]))

    def note_off(self, note: int | str, velocity: int = 0, channel: int = 0) -> None:
        ch = _validate_channel(channel)
        n = parse_note(note)
        vel = _validate_u7(velocity, "velocity")
        self._transport.send(bytes([0x80 | ch, n, vel]))

    def send_cc(self, cc: int, value: int, channel: int = 0) -> None:
        ch = _validate_channel(channel)
        c = _validate_u7(cc, "cc")
        v = _validate_u7(value, "value")
        self._transport.send(bytes([0xB0 | ch, c, v]))

    def send_program_change(self, program: int, channel: int = 0) -> None:
        ch = _validate_channel(channel)
        p = _validate_u7(program, "program")
        self._transport.send(bytes([0xC0 | ch, p]))

    def select_program_id(self, object_id: int, channel: int = 0) -> None:
        """Select a Kurzweil Program/Multi by ID via Bank Select LSB (CC 32) + Program Change."""
        if isinstance(object_id, bool) or not isinstance(object_id, int) or not 0 <= object_id <= 16383:
            raise ValueError(f"object_id must be an int in 0..16383, got {object_id!r}")
        ch = _validate_channel(channel)
        bank_lsb = object_id // 128
        pc = object_id % 128
        self.send_cc(CC_BANK_SELECT_LSB, bank_lsb, channel=ch)
        self.send_program_change(pc, channel=ch)

    def send_pitch_bend(self, value: int, channel: int = 0) -> None:
        """Send 14-bit pitch bend (-8192..+8191, 0=center)."""
        ch = _validate_channel(channel)
        if isinstance(value, bool) or not isinstance(value, int) or not -8192 <= value <= 8191:
            raise ValueError(f"pitch_bend must be an int in -8192..8191, got {value!r}")
        raw_val = value + 8192
        lsb = raw_val & 0x7F
        msb = (raw_val >> 7) & 0x7F
        self._transport.send(bytes([0xE0 | ch, lsb, msb]))

    def panic(self, channel: int | None = None) -> None:
        """Send Sustain Off (CC 64=0), All Notes Off (CC 123=0), and All Sound Off (CC 120=0)."""
        channels = range(16) if channel is None else (_validate_channel(channel),)
        for ch in channels:
            self.send_cc(CC_SUSTAIN, 0, channel=ch)
            self.send_cc(CC_ALL_NOTES_OFF, 0, channel=ch)
            self.send_cc(CC_ALL_SOUND_OFF, 0, channel=ch)

    def play_note(
        self,
        note: int | str,
        *,
        velocity: int = 90,
        duration_s: float = 1.0,
        channel: int = 0,
        release_s: float = 0.0,
        panic_on_exit: bool = True,
    ) -> None:
        """Play a single MIDI note with guaranteed note-off and All-Notes-Off cleanup."""
        ch = _validate_channel(channel)
        n = parse_note(note)
        vel = _validate_u7(velocity, "velocity")
        if duration_s < 0 or release_s < 0:
            raise ValueError("duration_s and release_s must be >= 0")

        note_is_on = False
        errored = False
        try:
            self.note_on(n, velocity=vel, channel=ch)
            note_is_on = True
            if duration_s > 0:
                self._sleep(duration_s)
            self.note_off(n, channel=ch)
            note_is_on = False
            if release_s > 0:
                self._sleep(release_s)
        except BaseException:
            errored = True
            raise
        finally:
            if note_is_on:
                self.note_off(n, channel=ch)
            if panic_on_exit or errored:
                self.panic(channel=ch)

    def play_chord(
        self,
        notes: Sequence[int | str],
        *,
        velocity: int = 90,
        duration_s: float = 1.5,
        channel: int = 0,
        strum_ms: float = 0.0,
        release_s: float = 0.0,
        panic_on_exit: bool = True,
    ) -> None:
        """Play a chord (with optional strum delay) and guaranteed panic cleanup."""
        if not notes:
            raise ValueError("notes cannot be empty")
        if duration_s < 0 or strum_ms < 0 or release_s < 0:
            raise ValueError("duration_s, strum_ms, and release_s must be >= 0")
        ch = _validate_channel(channel)
        parsed = [parse_note(n) for n in notes]
        vel = _validate_u7(velocity, "velocity")
        strum_s = strum_ms / 1000.0

        active: list[int] = []
        errored = False
        try:
            for idx, n in enumerate(parsed):
                self.note_on(n, velocity=vel, channel=ch)
                active.append(n)
                if strum_s > 0 and idx < len(parsed) - 1:
                    self._sleep(strum_s)
            if duration_s > 0:
                self._sleep(duration_s)
            for n in list(active):
                self.note_off(n, channel=ch)
                active.remove(n)
            if release_s > 0:
                self._sleep(release_s)
        except BaseException:
            errored = True
            raise
        finally:
            for n in active:
                self.note_off(n, channel=ch)
            if panic_on_exit or errored:
                self.panic(channel=ch)

    def play_sequence(
        self,
        events: Sequence[MidiEvent],
        *,
        panic_on_exit: bool = True,
    ) -> None:
        """Play a sequence of timed MidiEvents with guaranteed cleanup of active notes & channels."""
        ordered = sorted(events, key=lambda e: e.time_s)
        if ordered and ordered[0].time_s < 0:
            raise ValueError("MidiEvent.time_s must be >= 0")

        for ev in ordered:
            if ev.kind == "raw":
                if ev.raw is None:
                    raise ValueError("MidiEvent(kind='raw') requires raw bytes")
                raw_bytes = bytes(ev.raw)
                if not raw_bytes:
                    raise ValueError("MidiEvent(kind='raw') cannot be empty")
                if raw_bytes[0] == 0xF0 or 0xF0 in raw_bytes or 0xF7 in raw_bytes:
                    raise ValueError(
                        "SysEx messages (0xF0/0xF7) are not permitted in MidiEvent(kind='raw'); "
                        "use KurzweilAdapter and SafetyGuard for SysEx transmission"
                    )

        active_notes: set[tuple[int, int]] = set()
        touched_channels: set[int] = set()
        current_t = 0.0
        errored = False
        try:
            for ev in ordered:
                dt = ev.time_s - current_t
                if dt > 0:
                    self._sleep(dt)
                    current_t = ev.time_s

                if ev.kind == "raw":
                    if ev.raw is None:
                        raise ValueError("MidiEvent(kind='raw') requires raw bytes")
                    self._transport.send(ev.raw)
                    continue

                ch = _validate_channel(ev.channel)
                touched_channels.add(ch)
                if ev.kind == "note_on":
                    self.note_on(ev.data1, velocity=ev.data2, channel=ch)
                    if ev.data2 > 0:
                        active_notes.add((ch, ev.data1))
                    else:
                        active_notes.discard((ch, ev.data1))
                elif ev.kind == "note_off":
                    self.note_off(ev.data1, velocity=ev.data2, channel=ch)
                    active_notes.discard((ch, ev.data1))
                elif ev.kind == "cc":
                    self.send_cc(ev.data1, ev.data2, channel=ch)
                elif ev.kind == "program_change":
                    self.send_program_change(ev.data1, channel=ch)
                elif ev.kind == "pitch_bend":
                    self.send_pitch_bend(ev.data1, channel=ch)
                else:
                    raise ValueError(f"Unknown MidiEvent kind: {ev.kind!r}")
        except BaseException:
            errored = True
            raise
        finally:
            for ch, n in sorted(active_notes):
                self.note_off(n, channel=ch)
            if panic_on_exit or errored:
                for ch in sorted(touched_channels or {0}):
                    self.panic(channel=ch)

    def play_velocity_sweep(
        self,
        notes: Sequence[int | str] = ("C3", "C4", "C5"),
        velocities: Sequence[int] = (50, 90, 120),
        *,
        duration_s: float = 0.5,
        gap_s: float = 0.15,
        channel: int = 0,
        panic_on_exit: bool = True,
    ) -> None:
        """Audition a matrix of notes across velocity layers (useful for dynamics verification)."""
        ch = _validate_channel(channel)
        events: list[MidiEvent] = []
        t = 0.0
        for raw_note in notes:
            n = parse_note(raw_note)
            for vel in velocities:
                v = _validate_u7(vel, "velocity")
                events.append(MidiEvent(time_s=t, kind="note_on", channel=ch, data1=n, data2=v))
                t += duration_s
                events.append(MidiEvent(time_s=t, kind="note_off", channel=ch, data1=n, data2=0))
                t += gap_s
        self.play_sequence(events, panic_on_exit=panic_on_exit)

    def play_register_sweep(
        self,
        notes: Sequence[int | str] = ("C2", "C3", "C4", "C5", "C6"),
        *,
        velocity: int = 90,
        duration_s: float = 0.5,
        gap_s: float = 0.15,
        channel: int = 0,
        panic_on_exit: bool = True,
    ) -> None:
        """Audition a patch across keyboard registers."""
        self.play_velocity_sweep(
            notes=notes,
            velocities=(velocity,),
            duration_s=duration_s,
            gap_s=gap_s,
            channel=channel,
            panic_on_exit=panic_on_exit,
        )

    def play_cc_sweep(
        self,
        cc: int,
        *,
        start: int = 0,
        end: int = 127,
        steps: int = 16,
        duration_s: float = 1.0,
        channel: int = 0,
        hold_note: int | str | None = "C4",
        velocity: int = 90,
        reset_value: int | None = None,
        panic_on_exit: bool = True,
    ) -> None:
        """Sweep a MIDI CC smoothly from start to end while optionally holding a test note."""
        if steps < 2:
            raise ValueError("steps must be >= 2")
        if duration_s < 0:
            raise ValueError("duration_s must be >= 0")
        ch = _validate_channel(channel)
        c = _validate_u7(cc, "cc")
        s_val = _validate_u7(start, "start")
        e_val = _validate_u7(end, "end")

        events: list[MidiEvent] = []
        if hold_note is not None:
            n = parse_note(hold_note)
            vel = _validate_u7(velocity, "velocity")
            events.append(MidiEvent(time_s=0.0, kind="note_on", channel=ch, data1=n, data2=vel))

        for i in range(steps):
            frac = i / (steps - 1)
            val = round(s_val + (e_val - s_val) * frac)
            events.append(
                MidiEvent(time_s=duration_s * frac, kind="cc", channel=ch, data1=c, data2=val)
            )

        if hold_note is not None:
            events.append(
                MidiEvent(time_s=duration_s, kind="note_off", channel=ch, data1=parse_note(hold_note), data2=0)
            )
        if reset_value is not None:
            events.append(
                MidiEvent(
                    time_s=duration_s,
                    kind="cc",
                    channel=ch,
                    data1=c,
                    data2=_validate_u7(reset_value, "reset_value"),
                )
            )
        self.play_sequence(events, panic_on_exit=panic_on_exit)
