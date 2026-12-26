"""Tests for PC4 7-bit LSB-first bitstream, legacy K2x00 codecs, envelopes, and passive sniffer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kurzweil_control.midi.transport import MockMidiTransport
from kurzweil_control.protocol.bitstream import (
    PC4_STATUS_OK,
    PC4_SYSEX_PREFIX,
    build_pc4_frame,
    pack_7bit_lsb,
    pack_7bit_msb,
    pack_nibblized,
    parse_pc4_envelope,
    unpack_7bit_lsb,
    unpack_7bit_msb,
    unpack_nibblized,
)
from kurzweil_control.protocol.sniffer import (
    MidiSnifferBridge,
    decode_sniffer_packet,
    diff_sniffer_records,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _pc4_syx_fixtures() -> list[Path]:
    return sorted(
        p
        for p in FIXTURES_DIR.glob("*.syx")
        if p.read_bytes().startswith(PC4_SYSEX_PREFIX) and len(p.read_bytes()) > 13
    )


def test_pc4_fixtures_present() -> None:
    fixtures = _pc4_syx_fixtures()
    assert len(fixtures) >= 20, f"Expected captured PC4 .syx fixtures, found {len(fixtures)}"
    assert (FIXTURES_DIR / "udi_rx_0.syx").is_file()
    assert (FIXTURES_DIR / "dir_4601_00_rx_0.syx").is_file()
    assert (FIXTURES_DIR / "cmd04_prog2_rx_0.syx").is_file()


@pytest.mark.parametrize("syx_path", _pc4_syx_fixtures(), ids=lambda p: p.name)
def test_7bit_lsb_exact_roundtrip_against_real_pc4_captures(syx_path: Path) -> None:
    raw = syx_path.read_bytes()
    env = parse_pc4_envelope(raw)
    assert env.is_ok
    assert env.status == PC4_STATUS_OK
    assert env.payload_7bit == raw[12:-1]

    repacked = pack_7bit_lsb(env.payload_8bit)
    assert repacked == env.payload_7bit, f"Round-trip mismatch on {syx_path.name}"


def test_c04_table04_unpacked_user_ids() -> None:
    env = parse_pc4_envelope((FIXTURES_DIR / "c04_id1_t04_rx_0.syx").read_bytes())
    assert env.command == 0x04
    assert env.field_b == 0x04
    assert env.is_ok
    # Confirmed sequential 16-bit big-endian User IDs starting at 0x1000 (4096)
    first_ids = [
        int.from_bytes(env.payload_8bit[2 + i * 2 : 4 + i * 2], "big")
        for i in range(8)
    ]
    assert first_ids == list(range(4096, 4104))


def test_c04_table03_unpacked_multitimbral_channels() -> None:
    env = parse_pc4_envelope((FIXTURES_DIR / "c04_id1_t03_rx_0.syx").read_bytes())
    assert env.command == 0x04
    assert env.field_b == 0x03
    assert len(env.payload_8bit) == 130
    # Channel 0 pan=64 (0x40), volume=127 (0x7F)
    assert env.payload_8bit[5] == 0x40
    assert env.payload_8bit[6] == 0x7F


def test_c05_all_16_channels_unpack_to_24_bytes() -> None:
    for ch in range(16):
        path = FIXTURES_DIR / f"c05_b8_{ch:02x}_rx_0.syx"
        env = parse_pc4_envelope(path.read_bytes())
        assert env.command == 0x05
        assert env.is_ok
        assert len(env.payload_8bit) == 24


def test_c04_empty_table_status() -> None:
    env = parse_pc4_envelope((FIXTURES_DIR / "c04_id1_t06_rx_0.syx").read_bytes())
    assert env.command == 0x04
    assert env.is_ok
    assert env.payload_7bit == b""
    assert env.payload_8bit == b""


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"\x00",
        b"\xff",
        b"Kurzweil PC4 OS 4.46",
        bytes(range(256)),
        b"\xaa\x55\x00\xff\x7f\x80\x01\xfe" * 17,
    ],
)
def test_all_codecs_roundtrip_arbitrary_bytes(payload: bytes) -> None:
    lsb_packed = pack_7bit_lsb(payload)
    assert all(b < 0x80 for b in lsb_packed)
    assert unpack_7bit_lsb(lsb_packed) == payload

    msb_packed = pack_7bit_msb(payload)
    assert all(b < 0x80 for b in msb_packed)
    assert unpack_7bit_msb(msb_packed) == payload

    nib_packed = pack_nibblized(payload)
    assert all(b <= 0x0F for b in nib_packed)
    assert len(nib_packed) == len(payload) * 2
    assert unpack_nibblized(nib_packed) == payload


def test_codec_validation_errors() -> None:
    with pytest.raises(ValueError, match="illegal 8-bit"):
        unpack_7bit_lsb(b"\x01\x80\x02")
    with pytest.raises(ValueError, match="illegal 8-bit"):
        unpack_7bit_msb(b"\x7f\xff")
    with pytest.raises(ValueError, match="odd input length"):
        unpack_nibblized(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="nibble out of range"):
        unpack_nibblized(b"\x01\x10")


def test_build_and_parse_short_pc4_command() -> None:
    mode_prog = build_pc4_frame(0x00, 0x30)
    assert mode_prog == b"\xf0\x07\x46\x01\x00\x30\xf7"
    env = parse_pc4_envelope(mode_prog)
    assert env.device_id == 0x00
    assert env.command == 0x30
    assert env.status is None


def test_sniffer_decode_diff_and_bridge_jsonl(tmp_path: Path) -> None:
    ch0 = (FIXTURES_DIR / "c05_b8_00_rx_0.syx").read_bytes()
    ch1 = (FIXTURES_DIR / "c05_b8_01_rx_0.syx").read_bytes()

    rec0 = decode_sniffer_packet(ch0, direction="synth_to_editor", monotonic_s=1.0)
    rec1 = decode_sniffer_packet(ch1, direction="synth_to_editor", monotonic_s=1.5)
    assert rec0.kind == "pc4_sysex"
    assert rec0.pc4_header is not None
    assert rec0.pc4_header["command"] == 0x05
    assert rec0.unpacked_hex is not None

    diff = diff_sniffer_records(rec0, rec1)
    assert len(diff["raw_diffs"]) > 0

    editor = MockMidiTransport()
    synth = MockMidiTransport()
    log_file = tmp_path / "sniff.jsonl"
    bridge = MidiSnifferBridge(editor, synth, log_path=log_file)
    req = build_pc4_frame(0x00, 0x30)
    bridge.relay_once("editor_to_synth", req)
    bridge.relay_once("synth_to_editor", ch0)

    assert synth.sent_messages == [req]
    assert editor.sent_messages == [ch0]
    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["direction"] == "editor_to_synth"
    assert lines[1]["pc4_header"]["status"] == PC4_STATUS_OK


def test_sniffer_survives_malformed_pc4_sysex_frame() -> None:
    corrupt = b"\xf0\x07\x46\x01\x00\x80\xf7"
    rec = decode_sniffer_packet(corrupt, direction="synth_to_editor", monotonic_s=2.0)
    assert rec.kind == "sysex"
    assert rec.pc4_header is None
    assert rec.raw_hex == corrupt.hex(" ")
