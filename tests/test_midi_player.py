"""Tests for MidiTransport, SysEx watchdog, UDI parser, MidiPlayer, and guaranteed panic cleanup."""

from __future__ import annotations

from pathlib import Path

import pytest

from kurzweil_control.midi import (
    CC_ALL_NOTES_OFF,
    CC_ALL_SOUND_OFF,
    CC_BANK_SELECT_LSB,
    CC_SUSTAIN,
    MidiEvent,
    MidiPlayer,
    MockMidiTransport,
    RtMidiTransport,
    SysExFramingError,
    SysExResponderTimeoutError,
    coremidi_info,
    list_coremidi_endpoints,
    note_name,
    parse_note,
    parse_universal_device_inquiry,
    validate_sysex_frame,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_parse_note_and_note_name() -> None:
    assert parse_note("C4") == 60
    assert parse_note("A4") == 69
    assert parse_note("C#4") == 61
    assert parse_note("Db4") == 61
    assert parse_note("C-1") == 0
    assert parse_note("G9") == 127
    assert parse_note(60) == 60
    assert note_name(60) == "C4"
    assert note_name(69) == "A4"

    with pytest.raises(ValueError):
        parse_note("H4")
    with pytest.raises(ValueError):
        parse_note(128)


def test_udi_parsing_against_real_pc4_fixture() -> None:
    udi_raw = (FIXTURES_DIR / "udi_rx_0.syx").read_bytes()
    reply = parse_universal_device_inquiry(udi_raw)
    assert reply.is_kurzweil is True
    assert reply.manufacturer_id == b"\x07"
    assert reply.family_code == 0x0046
    assert reply.member_code == 0x0001
    assert reply.model_name == "PC4"
    assert reply.firmware_version == "4.46"

    transport = MockMidiTransport()
    transport.add_responder(lambda req: udi_raw if req == b"\xf0\x7e\x7f\x06\x01\xf7" else None)
    live_reply = transport.universal_device_inquiry()
    assert live_reply == reply


def test_sysex_watchdog_detects_truncated_and_timeout() -> None:
    with pytest.raises(SysExFramingError, match="Unterminated"):
        validate_sysex_frame(b"\xf0\x07\x46\x01\x00\x05")
    with pytest.raises(SysExFramingError, match="high-bit"):
        validate_sysex_frame(b"\xf0\x07\x80\xf7")

    transport = MockMidiTransport()
    # Simulate PC4 OS 4.46 unterminated SysEx stall
    transport.add_responder(lambda _req: b"\xf0\x07\x46\x01\x00\x05\x00")
    with pytest.raises(SysExFramingError, match="Unterminated"):
        transport.transact_sysex(b"\xf0\x7e\x7f\x06\x01\xf7", timeout_s=0.1)

    silent_transport = MockMidiTransport()
    with pytest.raises(SysExResponderTimeoutError):
        silent_transport.transact_sysex(b"\xf0\x7e\x7f\x06\x01\xf7", timeout_s=0.02)


def test_play_note_and_panic_on_normal_exit() -> None:
    transport = MockMidiTransport()
    sleeps: list[float] = []
    player = MidiPlayer(transport, sleep_fn=sleeps.append)

    player.play_note("C4", velocity=95, duration_s=0.8, channel=2)
    assert sleeps == [0.8]
    assert transport.sent_messages == [
        bytes([0x92, 60, 95]),
        bytes([0x82, 60, 0]),
        bytes([0xB2, CC_SUSTAIN, 0]),
        bytes([0xB2, CC_ALL_NOTES_OFF, 0]),
        bytes([0xB2, CC_ALL_SOUND_OFF, 0]),
    ]


def test_play_note_guaranteed_panic_on_interruption() -> None:
    transport = MockMidiTransport()

    def _interrupt(_dt: float) -> None:
        raise KeyboardInterrupt("user cancelled")

    player = MidiPlayer(transport, sleep_fn=_interrupt)
    with pytest.raises(KeyboardInterrupt):
        player.play_note("C4", velocity=100, duration_s=2.0, channel=0, panic_on_exit=False)

    # Even with panic_on_exit=False, an exception guarantees note_off + full panic cleanup!
    assert transport.sent_messages == [
        bytes([0x90, 60, 100]),
        bytes([0x80, 60, 0]),
        bytes([0xB0, CC_SUSTAIN, 0]),
        bytes([0xB0, CC_ALL_NOTES_OFF, 0]),
        bytes([0xB0, CC_ALL_SOUND_OFF, 0]),
    ]


def test_play_chord_with_strum_and_interruption_cleanup() -> None:
    transport = MockMidiTransport()
    sleeps: list[float] = []
    player = MidiPlayer(transport, sleep_fn=sleeps.append)

    player.play_chord(["C4", "E4", "G4"], velocity=88, duration_s=1.0, strum_ms=25.0, channel=1)
    assert sleeps == [0.025, 0.025, 1.0]
    assert transport.sent_messages[:3] == [
        bytes([0x91, 60, 88]),
        bytes([0x91, 64, 88]),
        bytes([0x91, 67, 88]),
    ]
    assert transport.sent_messages[3:6] == [
        bytes([0x81, 60, 0]),
        bytes([0x81, 64, 0]),
        bytes([0x81, 67, 0]),
    ]
    assert transport.sent_messages[-3:] == [
        bytes([0xB1, CC_SUSTAIN, 0]),
        bytes([0xB1, CC_ALL_NOTES_OFF, 0]),
        bytes([0xB1, CC_ALL_SOUND_OFF, 0]),
    ]

    # Interruption mid-strum: only already-sounded notes get note_off + full panic cleanup
    transport.clear_history()
    call_count = 0

    def _interrupt_after_first(_dt: float) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise KeyboardInterrupt("aborted chord")

    interrupt_player = MidiPlayer(transport, sleep_fn=_interrupt_after_first)
    with pytest.raises(KeyboardInterrupt):
        interrupt_player.play_chord(
            ["C4", "E4", "G4"],
            velocity=88,
            duration_s=1.0,
            strum_ms=25.0,
            channel=1,
            panic_on_exit=False,
        )

    assert transport.sent_messages == [
        bytes([0x91, 60, 88]),
        bytes([0x91, 64, 88]),
        bytes([0x81, 60, 0]),
        bytes([0x81, 64, 0]),
        bytes([0xB1, CC_SUSTAIN, 0]),
        bytes([0xB1, CC_ALL_NOTES_OFF, 0]),
        bytes([0xB1, CC_ALL_SOUND_OFF, 0]),
    ]


def test_play_sequence_interruption_cleanup_and_bool_rejection() -> None:
    transport = MockMidiTransport()

    def _interrupt_mid_seq(_dt: float) -> None:
        raise RuntimeError("mid-sequence failure")

    player = MidiPlayer(transport, sleep_fn=_interrupt_mid_seq)
    events = [
        MidiEvent(time_s=0.0, kind="note_on", channel=0, data1=60, data2=90),
        MidiEvent(time_s=0.0, kind="note_on", channel=2, data1=67, data2=85),
        MidiEvent(time_s=0.5, kind="note_off", channel=0, data1=60, data2=0),
    ]
    with pytest.raises(RuntimeError, match="mid-sequence failure"):
        player.play_sequence(events, panic_on_exit=False)

    assert transport.sent_messages == [
        bytes([0x90, 60, 90]),
        bytes([0x92, 67, 85]),
        bytes([0x80, 60, 0]),
        bytes([0x82, 67, 0]),
        bytes([0xB0, CC_SUSTAIN, 0]),
        bytes([0xB0, CC_ALL_NOTES_OFF, 0]),
        bytes([0xB0, CC_ALL_SOUND_OFF, 0]),
        bytes([0xB2, CC_SUSTAIN, 0]),
        bytes([0xB2, CC_ALL_NOTES_OFF, 0]),
        bytes([0xB2, CC_ALL_SOUND_OFF, 0]),
    ]

    with pytest.raises(ValueError):
        player.note_on(60, velocity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        player.note_on(60, channel=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        player.send_cc(True, 64)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        player.select_program_id(True)  # type: ignore[arg-type]


def test_play_sequence_velocity_register_and_cc_sweeps() -> None:
    transport = MockMidiTransport()
    sleeps: list[float] = []
    player = MidiPlayer(transport, sleep_fn=sleeps.append)

    player.select_program_id(4121, channel=0)
    # 4121 // 128 == 32, 4121 % 128 == 25
    assert transport.sent_messages == [
        bytes([0xB0, CC_BANK_SELECT_LSB, 32]),
        bytes([0xC0, 25]),
    ]

    transport.clear_history()
    player.play_velocity_sweep(notes=("C4",), velocities=(50, 110), duration_s=0.3, gap_s=0.1)
    note_ons = [m for m in transport.sent_messages if (m[0] & 0xF0) == 0x90]
    assert note_ons == [bytes([0x90, 60, 50]), bytes([0x90, 60, 110])]

    transport.clear_history()
    player.play_register_sweep(notes=("C3", "C4", "C5"), velocity=90, duration_s=0.2, gap_s=0.1)
    note_ons = [m for m in transport.sent_messages if (m[0] & 0xF0) == 0x90]
    assert [m[1] for m in note_ons] == [48, 60, 72]

    transport.clear_history()
    player.play_cc_sweep(cc=74, start=0, end=120, steps=5, duration_s=0.4, hold_note="C4")
    cc_vals = [m[2] for m in transport.sent_messages if (m[0] & 0xF0) == 0xB0 and m[1] == 74]
    assert cc_vals == [0, 30, 60, 90, 120]

    # Sequence with explicit channel validation
    with pytest.raises(ValueError):
        player.play_sequence([MidiEvent(time_s=0.0, kind="note_on", channel=16, data1=60, data2=90)])


def test_coremidi_info_helper_runs_safely() -> None:
    endpoints = list_coremidi_endpoints()
    assert isinstance(endpoints, list)


def test_player_rejects_sysex_in_raw_events() -> None:
    """M-06: MidiPlayer.play_sequence(kind='raw') rejects 0xF0/0xF7 SysEx frames."""
    transport = MockMidiTransport()
    player = MidiPlayer(transport, sleep_fn=lambda _dt: None)

    for bad_raw in (
        b"\xf0\x07\x46\x01\x00\x30\xf7",
        b"\xf0\x07\x46\x01",
        b"\x01\x02\xf7",
        b"\x90\x3c\xf0",
        b"",
    ):
        with pytest.raises(ValueError):
            player.play_sequence([MidiEvent(time_s=0.0, kind="raw", raw=bad_raw)])
    assert transport.sent_messages == []

    # Ordinary non-SysEx raw channel message still works
    player.play_sequence(
        [MidiEvent(time_s=0.0, kind="raw", raw=b"\xb0\x07\x64")],
        panic_on_exit=False,
    )
    assert transport.sent_messages == [b"\xb0\x07\x64"]


def test_rtmidi_rx_queue_bounded_drop_oldest() -> None:
    """L-02: RtMidiTransport._rx_queue is bounded by queue_size_limit and drops oldest safely."""
    with pytest.raises(ValueError):
        RtMidiTransport(queue_size_limit=0)

    rt = RtMidiTransport(queue_size_limit=3)
    assert rt._rx_queue.maxsize == 3

    for i in range(5):
        rt._on_midi_message(([0x90, 60 + i, 100], 0.0))

    drained = []
    while not rt._rx_queue.empty():
        drained.append(rt._rx_queue.get_nowait())
    assert drained == [
        bytes([0x90, 62, 100]),
        bytes([0x90, 63, 100]),
        bytes([0x90, 64, 100]),
    ]


def test_coremidi_dynamic_cfstring_buffer_and_lock() -> None:
    """L-06: Dynamic CFString sizing (>512B, capped at 64 KiB) and locked singleton."""
    assert hasattr(coremidi_info, "_BINDINGS_LOCK")
    assert coremidi_info._MAX_CFSTRING_BUFFER_BYTES == 65536

    long_text = "K" * 1200

    class _FakeCF:
        def __init__(self) -> None:
            self.last_buf_size = 0

        def CFStringGetLength(self, _ref: int) -> int:
            return len(long_text)

        def CFStringGetMaximumSizeForEncoding(self, length: int, _enc: int) -> int:
            return length * 3

        def CFStringGetCString(self, _ref: int, buf: object, buf_size: int, _enc: int) -> bool:
            self.last_buf_size = buf_size
            raw = long_text.encode("utf-8")
            assert len(raw) < buf_size
            # Write into ctypes c_char array buffer
            buf.value = raw  # type: ignore[attr-defined]
            return True

    bindings = object.__new__(coremidi_info._CoreMidiBindings)
    bindings.cf = _FakeCF()
    result = bindings._cf_to_py_str(12345)
    assert result == long_text
    assert bindings.cf.last_buf_size == len(long_text) * 3 + 1

    # Verify cap at 64 KiB for huge reported lengths
    class _HugeCF(_FakeCF):
        def CFStringGetMaximumSizeForEncoding(self, _length: int, _enc: int) -> int:
            return 10_000_000

        def CFStringGetCString(self, _ref: int, _buf: object, buf_size: int, _enc: int) -> bool:
            self.last_buf_size = buf_size
            return False

    bindings.cf = _HugeCF()
    assert bindings._cf_to_py_str(12345) == ""
    assert bindings.cf.last_buf_size == 65536
