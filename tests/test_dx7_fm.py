"""Tests for Yamaha DX7 .syx VCED (163B) & VMEM (4104B) encoder/decoder and checksums."""

from __future__ import annotations

from pathlib import Path

import pytest

from kurzweil_control.models.fm import FmOperator, FmPatch, FmRateLevelEnv
from kurzweil_control.protocol.dx7_fm import (
    VCED_PAYLOAD_SIZE,
    VCED_TOTAL_SIZE,
    VMEM_PAYLOAD_SIZE,
    VMEM_TOTAL_SIZE,
    VMEM_VOICE_COUNT,
    Dx7SysexError,
    decode_dx7_syx,
    decode_vced,
    decode_vmem,
    dx7_checksum,
    encode_vced,
    encode_vmem,
    load_dx7_file,
    save_dx7_vced,
    save_dx7_vmem,
)


def _make_stress_patch(name: str = "STRESS FM1") -> FmPatch:
    ops = [
        FmOperator(
            index=i,
            eg=FmRateLevelEnv(
                rates=(10 + i * 11, 20 + i * 9, 30 + i * 7, 40 + i * 5),
                levels=(99 - i * 3, 85 - i * 5, 60 - i * 4, i * 2),
            ),
            kbd_level_scale_break_point=20 + i * 10,
            kbd_level_scale_left_depth=i * 12,
            kbd_level_scale_right_depth=90 - i * 10,
            kbd_level_scale_left_curve=i % 4,
            kbd_level_scale_right_curve=(i + 2) % 4,
            kbd_rate_scaling=i % 8,
            amp_mod_sensitivity=i % 4,
            key_velocity_sensitivity=(i + 1) % 8,
            output_level=40 + i * 9,
            osc_mode=i % 2,
            freq_coarse=(i * 5) % 32,
            freq_fine=(i * 17) % 100,
            detune=(i * 2) % 15,
        )
        for i in range(1, 7)
    ]
    return FmPatch(
        name=name,
        algorithm=19,
        feedback=5,
        osc_key_sync=False,
        pitch_eg=FmRateLevelEnv(rates=(90, 80, 70, 60), levels=(55, 45, 52, 50)),
        lfo_speed=47,
        lfo_delay=12,
        lfo_pitch_mod_depth=18,
        lfo_amp_mod_depth=24,
        lfo_sync=False,
        lfo_wave=4,
        lfo_pitch_mod_sens=5,
        transpose=36,
        operators=ops,
    )


def test_dx7_checksum_twos_complement() -> None:
    payload = bytes([1, 2, 3, 99, 50, 127])
    ck = dx7_checksum(payload)
    assert 0 <= ck <= 0x7F
    assert (sum(payload) + ck) & 0x7F == 0
    assert dx7_checksum(b"\x00" * 155) == 0


def test_vced_163b_framing_and_roundtrip() -> None:
    for patch in (FmPatch.init_sine(), FmPatch.init_epiano(), _make_stress_patch()):
        syx = encode_vced(patch, channel=2)
        assert len(syx) == VCED_TOTAL_SIZE
        assert syx[:6] == bytes([0xF0, 0x43, 0x02, 0x00, 0x01, 0x1B])
        assert syx[-1] == 0xF7
        assert all(b < 0x80 for b in syx[1:-1])

        payload = syx[6 : 6 + VCED_PAYLOAD_SIZE]
        assert syx[-2] == dx7_checksum(payload)

        decoded = decode_vced(syx)
        assert decoded == patch


def test_vmem_4104b_framing_and_roundtrip() -> None:
    patches = [
        FmPatch.init_sine("SINE 01"),
        FmPatch.init_epiano("EP TINE"),
        _make_stress_patch("BRASS 03"),
    ]
    syx = encode_vmem(patches, channel=0, pad_with_init=True)
    assert len(syx) == VMEM_TOTAL_SIZE
    assert syx[:6] == bytes([0xF0, 0x43, 0x00, 0x09, 0x20, 0x00])
    assert syx[-1] == 0xF7
    assert all(b < 0x80 for b in syx[1:-1])

    payload = syx[6 : 6 + VMEM_PAYLOAD_SIZE]
    assert syx[-2] == dx7_checksum(payload)

    bank = decode_vmem(syx)
    assert len(bank) == VMEM_VOICE_COUNT
    assert bank[0] == patches[0]
    assert bank[1] == patches[1]
    assert bank[2] == patches[2]
    assert bank[3].name == "INIT 04"


def test_checksum_mismatch_rejected() -> None:
    vced = bytearray(encode_vced(FmPatch.init_epiano()))
    vced[-2] ^= 0x01
    with pytest.raises(Dx7SysexError, match="checksum mismatch"):
        decode_vced(bytes(vced))

    vmem = bytearray(encode_vmem([FmPatch.init_epiano()]))
    vmem[-2] ^= 0x01
    with pytest.raises(Dx7SysexError, match="checksum mismatch"):
        decode_vmem(bytes(vmem))


def test_auto_detect_and_file_helpers(tmp_path: Path) -> None:
    ep = FmPatch.init_epiano("MY EPIANO")
    vced_path = save_dx7_vced(ep, tmp_path / "ep.syx")
    loaded_vced = load_dx7_file(vced_path)
    assert loaded_vced == [ep]

    vmem_path = save_dx7_vmem([ep, _make_stress_patch("LEAD 02")], tmp_path / "bank.syx")
    loaded_vmem = load_dx7_file(vmem_path)
    assert len(loaded_vmem) == 32
    assert loaded_vmem[0] == ep
    assert loaded_vmem[1].name == "LEAD 02"

    with pytest.raises(Dx7SysexError):
        decode_dx7_syx(b"\xf0\x43\x00\x00\xf7")


def test_dx7_security_no_header_leak_size_cap_and_7bit_channel_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H-01, H-04, L-03 security regressions for dx7_fm.py."""
    # H-01: Unrecognized file bytes MUST NOT leak via error message hex header
    secret = b"SECRET_TOKEN_DATA"
    with pytest.raises(Dx7SysexError) as exc_info:
        decode_dx7_syx(secret)
    assert secret[:6].hex(" ") not in str(exc_info.value)
    assert secret[:6].hex() not in str(exc_info.value)

    # Also no header leak for 163B / 4104B non-DX7 payloads with F0..F7 framing
    fake_163 = b"\xf0" + b"SECRET" + (b"\x01" * (VCED_TOTAL_SIZE - 8)) + b"\xf7"
    with pytest.raises(Dx7SysexError) as exc_vced:
        decode_vced(fake_163)
    assert fake_163[:6].hex(" ") not in str(exc_vced.value)

    fake_4104 = b"\xf0" + b"SECRET" + (b"\x01" * (VMEM_TOTAL_SIZE - 8)) + b"\xf7"
    with pytest.raises(Dx7SysexError) as exc_vmem:
        decode_vmem(fake_4104)
    assert fake_4104[:6].hex(" ") not in str(exc_vmem.value)

    # H-04: load_dx7_file checks is_file() and st_size <= 4104 BEFORE calling read_bytes()
    oversized = tmp_path / "huge.syx"
    oversized.write_bytes(b"\x00" * (VMEM_TOTAL_SIZE + 1))

    def _forbid_read_bytes(self: Path) -> bytes:
        raise AssertionError("read_bytes() must not be called on oversized or non-file paths")

    monkeypatch.setattr(Path, "read_bytes", _forbid_read_bytes)
    with pytest.raises(Dx7SysexError, match="exceeds maximum allowed size"):
        load_dx7_file(oversized)
    with pytest.raises(Dx7SysexError, match="not a regular file"):
        load_dx7_file(tmp_path)

    # L-03: decode_vced & decode_vmem enforce 7-bit data (< 0x80) and channel byte (0x00..0x0F)
    vced_hi = bytearray(encode_vced(FmPatch.init_sine()))
    vced_hi[10] = 0x80
    with pytest.raises(Dx7SysexError, match="non-7-bit"):
        decode_vced(bytes(vced_hi), verify_checksum=False)

    vced_ch = bytearray(encode_vced(FmPatch.init_sine()))
    vced_ch[2] = 0x10
    with pytest.raises(Dx7SysexError, match="0x00..0x0F"):
        decode_vced(bytes(vced_ch), verify_checksum=False)

    vmem_hi = bytearray(encode_vmem([FmPatch.init_sine()]))
    vmem_hi[100] = 0xFF
    with pytest.raises(Dx7SysexError, match="non-7-bit"):
        decode_vmem(bytes(vmem_hi), verify_checksum=False)

    vmem_ch = bytearray(encode_vmem([FmPatch.init_sine()]))
    vmem_ch[2] = 0x7F
    with pytest.raises(Dx7SysexError, match="0x00..0x0F"):
        decode_vmem(bytes(vmem_ch), verify_checksum=False)
