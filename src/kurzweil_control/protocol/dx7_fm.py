"""Complete Yamaha DX7 .syx (1-voice VCED 163B & 32-voice VMEM 4104B) encoder/decoder."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from kurzweil_control.models.fm import FmOperator, FmPatch, FmRateLevelEnv

DX7_MANUFACTURER_ID = 0x43
DX7_FORMAT_VCED = 0x00
DX7_FORMAT_VMEM = 0x09

VCED_PAYLOAD_SIZE = 155
VCED_TOTAL_SIZE = 163  # 6-byte header + 155-byte payload + checksum + F7

VMEM_VOICE_SIZE = 128
VMEM_VOICE_COUNT = 32
VMEM_PAYLOAD_SIZE = VMEM_VOICE_SIZE * VMEM_VOICE_COUNT  # 4096
VMEM_TOTAL_SIZE = 4104  # 6-byte header + 4096-byte payload + checksum + F7


class Dx7SysexError(ValueError):
    """Raised when a DX7 VCED or VMEM SysEx payload is malformed or fails checksum."""


def dx7_checksum(payload: bytes | bytearray) -> int:
    """Compute Yamaha DX7 exact 7-bit two's-complement checksum: (-sum(payload)) & 0x7F."""
    return (-sum(payload)) & 0x7F


def _encode_vced_payload(patch: FmPatch) -> bytes:
    """Encode an FmPatch into the 155-byte DX7 VCED voice data payload."""
    buf = bytearray(VCED_PAYLOAD_SIZE)
    # DX7 wire order is OP6 down to OP1 (21 bytes each)
    for wire_idx, op_num in enumerate((6, 5, 4, 3, 2, 1)):
        op = patch.operator(op_num)
        base = wire_idx * 21
        buf[base + 0 : base + 4] = bytes(op.eg.rates)
        buf[base + 4 : base + 8] = bytes(op.eg.levels)
        buf[base + 8] = op.kbd_level_scale_break_point
        buf[base + 9] = op.kbd_level_scale_left_depth
        buf[base + 10] = op.kbd_level_scale_right_depth
        buf[base + 11] = op.kbd_level_scale_left_curve
        buf[base + 12] = op.kbd_level_scale_right_curve
        buf[base + 13] = op.kbd_rate_scaling
        buf[base + 14] = op.amp_mod_sensitivity
        buf[base + 15] = op.key_velocity_sensitivity
        buf[base + 16] = op.output_level
        buf[base + 17] = op.osc_mode
        buf[base + 18] = op.freq_coarse
        buf[base + 19] = op.freq_fine
        buf[base + 20] = op.detune

    # Global voice parameters (29 bytes, offsets 126..154)
    buf[126:130] = bytes(patch.pitch_eg.rates)
    buf[130:134] = bytes(patch.pitch_eg.levels)
    buf[134] = patch.algorithm - 1
    buf[135] = patch.feedback
    buf[136] = 1 if patch.osc_key_sync else 0
    buf[137] = patch.lfo_speed
    buf[138] = patch.lfo_delay
    buf[139] = patch.lfo_pitch_mod_depth
    buf[140] = patch.lfo_amp_mod_depth
    buf[141] = 1 if patch.lfo_sync else 0
    buf[142] = patch.lfo_wave
    buf[143] = patch.lfo_pitch_mod_sens
    buf[144] = patch.transpose
    buf[145:155] = patch.dx7_name.encode("ascii")
    return bytes(buf)


def _decode_vced_payload(payload: bytes) -> FmPatch:
    """Decode a 155-byte DX7 VCED voice data payload into an FmPatch."""
    if len(payload) != VCED_PAYLOAD_SIZE:
        raise Dx7SysexError(f"Expected {VCED_PAYLOAD_SIZE}-byte VCED payload, got {len(payload)}")

    operators: list[FmOperator] = []
    for wire_idx, op_num in enumerate((6, 5, 4, 3, 2, 1)):
        base = wire_idx * 21
        op = FmOperator(
            index=op_num,
            eg=FmRateLevelEnv(
                rates=(
                    min(payload[base + 0], 99),
                    min(payload[base + 1], 99),
                    min(payload[base + 2], 99),
                    min(payload[base + 3], 99),
                ),
                levels=(
                    min(payload[base + 4], 99),
                    min(payload[base + 5], 99),
                    min(payload[base + 6], 99),
                    min(payload[base + 7], 99),
                ),
            ),
            kbd_level_scale_break_point=min(payload[base + 8], 99),
            kbd_level_scale_left_depth=min(payload[base + 9], 99),
            kbd_level_scale_right_depth=min(payload[base + 10], 99),
            kbd_level_scale_left_curve=payload[base + 11] & 0x03,
            kbd_level_scale_right_curve=payload[base + 12] & 0x03,
            kbd_rate_scaling=payload[base + 13] & 0x07,
            amp_mod_sensitivity=payload[base + 14] & 0x03,
            key_velocity_sensitivity=payload[base + 15] & 0x07,
            output_level=min(payload[base + 16], 99),
            osc_mode=payload[base + 17] & 0x01,
            freq_coarse=payload[base + 18] & 0x1F,
            freq_fine=min(payload[base + 19], 99),
            detune=min(payload[base + 20], 14),
        )
        operators.append(op)

    name_bytes = bytes(b if 32 <= b < 127 else 32 for b in payload[145:155])
    return FmPatch(
        name=name_bytes.decode("ascii").rstrip(),
        algorithm=(payload[134] & 0x1F) + 1,
        feedback=payload[135] & 0x07,
        osc_key_sync=bool(payload[136] & 0x01),
        pitch_eg=FmRateLevelEnv(
            rates=(
                min(payload[126], 99),
                min(payload[127], 99),
                min(payload[128], 99),
                min(payload[129], 99),
            ),
            levels=(
                min(payload[130], 99),
                min(payload[131], 99),
                min(payload[132], 99),
                min(payload[133], 99),
            ),
        ),
        lfo_speed=min(payload[137], 99),
        lfo_delay=min(payload[138], 99),
        lfo_pitch_mod_depth=min(payload[139], 99),
        lfo_amp_mod_depth=min(payload[140], 99),
        lfo_sync=bool(payload[141] & 0x01),
        lfo_wave=min(payload[142] & 0x07, 5),
        lfo_pitch_mod_sens=payload[143] & 0x07,
        transpose=min(payload[144], 48),
        operators=operators,
    )


def _encode_vmem_voice(patch: FmPatch) -> bytes:
    """Pack a single FmPatch into the 128-byte DX7 VMEM bulk voice slot format."""
    buf = bytearray(VMEM_VOICE_SIZE)
    for wire_idx, op_num in enumerate((6, 5, 4, 3, 2, 1)):
        op = patch.operator(op_num)
        base = wire_idx * 17
        buf[base + 0 : base + 4] = bytes(op.eg.rates)
        buf[base + 4 : base + 8] = bytes(op.eg.levels)
        buf[base + 8] = op.kbd_level_scale_break_point
        buf[base + 9] = op.kbd_level_scale_left_depth
        buf[base + 10] = op.kbd_level_scale_right_depth
        buf[base + 11] = ((op.kbd_level_scale_right_curve & 0x03) << 2) | (
            op.kbd_level_scale_left_curve & 0x03
        )
        buf[base + 12] = ((op.detune & 0x0F) << 3) | (op.kbd_rate_scaling & 0x07)
        buf[base + 13] = ((op.key_velocity_sensitivity & 0x07) << 2) | (
            op.amp_mod_sensitivity & 0x03
        )
        buf[base + 14] = op.output_level
        buf[base + 15] = ((op.freq_coarse & 0x1F) << 1) | (op.osc_mode & 0x01)
        buf[base + 16] = op.freq_fine

    buf[102:106] = bytes(patch.pitch_eg.rates)
    buf[106:110] = bytes(patch.pitch_eg.levels)
    buf[110] = (patch.algorithm - 1) & 0x1F
    buf[111] = ((1 if patch.osc_key_sync else 0) << 3) | (patch.feedback & 0x07)
    buf[112] = patch.lfo_speed
    buf[113] = patch.lfo_delay
    buf[114] = patch.lfo_pitch_mod_depth
    buf[115] = patch.lfo_amp_mod_depth
    buf[116] = (
        ((patch.lfo_pitch_mod_sens & 0x07) << 4)
        | ((patch.lfo_wave & 0x07) << 1)
        | (1 if patch.lfo_sync else 0)
    )
    buf[117] = patch.transpose
    buf[118:128] = patch.dx7_name.encode("ascii")
    return bytes(buf)


def _decode_vmem_voice(slot: bytes) -> FmPatch:
    """Unpack a single 128-byte DX7 VMEM bulk voice slot into an FmPatch."""
    if len(slot) != VMEM_VOICE_SIZE:
        raise Dx7SysexError(f"Expected {VMEM_VOICE_SIZE}-byte VMEM voice, got {len(slot)}")

    operators: list[FmOperator] = []
    for wire_idx, op_num in enumerate((6, 5, 4, 3, 2, 1)):
        base = wire_idx * 17
        curves = slot[base + 11]
        det_rs = slot[base + 12]
        kvs_ams = slot[base + 13]
        fc_mode = slot[base + 15]
        op = FmOperator(
            index=op_num,
            eg=FmRateLevelEnv(
                rates=(
                    min(slot[base + 0], 99),
                    min(slot[base + 1], 99),
                    min(slot[base + 2], 99),
                    min(slot[base + 3], 99),
                ),
                levels=(
                    min(slot[base + 4], 99),
                    min(slot[base + 5], 99),
                    min(slot[base + 6], 99),
                    min(slot[base + 7], 99),
                ),
            ),
            kbd_level_scale_break_point=min(slot[base + 8], 99),
            kbd_level_scale_left_depth=min(slot[base + 9], 99),
            kbd_level_scale_right_depth=min(slot[base + 10], 99),
            kbd_level_scale_left_curve=curves & 0x03,
            kbd_level_scale_right_curve=(curves >> 2) & 0x03,
            kbd_rate_scaling=det_rs & 0x07,
            detune=min((det_rs >> 3) & 0x0F, 14),
            amp_mod_sensitivity=kvs_ams & 0x03,
            key_velocity_sensitivity=(kvs_ams >> 2) & 0x07,
            output_level=min(slot[base + 14], 99),
            osc_mode=fc_mode & 0x01,
            freq_coarse=(fc_mode >> 1) & 0x1F,
            freq_fine=min(slot[base + 16], 99),
        )
        operators.append(op)

    oks_fb = slot[111]
    lfo_pack = slot[116]
    name_bytes = bytes(b if 32 <= b < 127 else 32 for b in slot[118:128])
    return FmPatch(
        name=name_bytes.decode("ascii").rstrip(),
        algorithm=(slot[110] & 0x1F) + 1,
        feedback=oks_fb & 0x07,
        osc_key_sync=bool((oks_fb >> 3) & 0x01),
        pitch_eg=FmRateLevelEnv(
            rates=(
                min(slot[102], 99),
                min(slot[103], 99),
                min(slot[104], 99),
                min(slot[105], 99),
            ),
            levels=(
                min(slot[106], 99),
                min(slot[107], 99),
                min(slot[108], 99),
                min(slot[109], 99),
            ),
        ),
        lfo_speed=min(slot[112], 99),
        lfo_delay=min(slot[113], 99),
        lfo_pitch_mod_depth=min(slot[114], 99),
        lfo_amp_mod_depth=min(slot[115], 99),
        lfo_sync=bool(lfo_pack & 0x01),
        lfo_wave=min((lfo_pack >> 1) & 0x07, 5),
        lfo_pitch_mod_sens=(lfo_pack >> 4) & 0x07,
        transpose=min(slot[117], 48),
        operators=operators,
    )


def encode_vced(patch: FmPatch, *, channel: int = 0) -> bytes:
    """Encode a single FmPatch as a 163-byte Yamaha DX7 VCED SysEx packet."""
    if not 0 <= channel <= 15:
        raise ValueError(f"channel must be 0..15, got {channel}")
    payload = _encode_vced_payload(patch)
    checksum = dx7_checksum(payload)
    header = bytes([0xF0, DX7_MANUFACTURER_ID, channel & 0x0F, DX7_FORMAT_VCED, 0x01, 0x1B])
    return header + payload + bytes([checksum, 0xF7])


def decode_vced(syx: bytes | bytearray, *, verify_checksum: bool = True) -> FmPatch:
    """Decode a 163-byte Yamaha DX7 VCED SysEx packet into an FmPatch."""
    raw = bytes(syx)
    if len(raw) != VCED_TOTAL_SIZE:
        raise Dx7SysexError(f"Expected {VCED_TOTAL_SIZE}-byte DX7 VCED packet, got {len(raw)}")
    if raw[0] != 0xF0 or raw[-1] != 0xF7:
        raise Dx7SysexError("DX7 VCED packet missing F0/F7 framing")
    if not all(b < 0x80 for b in raw[1:-1]):
        raise Dx7SysexError("DX7 VCED packet contains illegal non-7-bit data byte (>= 0x80)")
    if not 0x00 <= raw[2] <= 0x0F:
        raise Dx7SysexError("Invalid DX7 VCED sub-status/channel byte (must be 0x00..0x0F)")
    if raw[1] != DX7_MANUFACTURER_ID or raw[3] != DX7_FORMAT_VCED:
        raise Dx7SysexError("Invalid DX7 VCED manufacturer or format header")
    if raw[4] != 0x01 or raw[5] != 0x1B:
        raise Dx7SysexError("Unexpected DX7 VCED byte count header")

    payload = raw[6 : 6 + VCED_PAYLOAD_SIZE]
    checksum = raw[6 + VCED_PAYLOAD_SIZE]
    expected = dx7_checksum(payload)
    if verify_checksum and checksum != expected:
        raise Dx7SysexError(
            f"DX7 VCED checksum mismatch: got 0x{checksum:02X}, expected 0x{expected:02X}"
        )
    return _decode_vced_payload(payload)


def encode_vmem(
    patches: Sequence[FmPatch],
    *,
    channel: int = 0,
    pad_with_init: bool = True,
) -> bytes:
    """Encode up to 32 FmPatches as a 4104-byte Yamaha DX7 VMEM 32-voice bulk SysEx bank."""
    if not 0 <= channel <= 15:
        raise ValueError(f"channel must be 0..15, got {channel}")
    if len(patches) > VMEM_VOICE_COUNT:
        raise ValueError(f"DX7 VMEM bank holds at most {VMEM_VOICE_COUNT} voices, got {len(patches)}")
    if len(patches) < VMEM_VOICE_COUNT and not pad_with_init:
        raise ValueError(
            f"DX7 VMEM requires exactly {VMEM_VOICE_COUNT} voices when pad_with_init=False "
            f"(got {len(patches)})"
        )

    voice_list = list(patches)
    while len(voice_list) < VMEM_VOICE_COUNT:
        voice_list.append(FmPatch.init_sine(name=f"INIT {len(voice_list) + 1:02d}"))

    payload = b"".join(_encode_vmem_voice(p) for p in voice_list)
    checksum = dx7_checksum(payload)
    header = bytes([0xF0, DX7_MANUFACTURER_ID, channel & 0x0F, DX7_FORMAT_VMEM, 0x20, 0x00])
    return header + payload + bytes([checksum, 0xF7])


def decode_vmem(syx: bytes | bytearray, *, verify_checksum: bool = True) -> list[FmPatch]:
    """Decode a 4104-byte Yamaha DX7 VMEM 32-voice bulk SysEx bank into 32 FmPatches."""
    raw = bytes(syx)
    if len(raw) != VMEM_TOTAL_SIZE:
        raise Dx7SysexError(f"Expected {VMEM_TOTAL_SIZE}-byte DX7 VMEM packet, got {len(raw)}")
    if raw[0] != 0xF0 or raw[-1] != 0xF7:
        raise Dx7SysexError("DX7 VMEM packet missing F0/F7 framing")
    if not all(b < 0x80 for b in raw[1:-1]):
        raise Dx7SysexError("DX7 VMEM packet contains illegal non-7-bit data byte (>= 0x80)")
    if not 0x00 <= raw[2] <= 0x0F:
        raise Dx7SysexError("Invalid DX7 VMEM sub-status/channel byte (must be 0x00..0x0F)")
    if raw[1] != DX7_MANUFACTURER_ID or raw[3] != DX7_FORMAT_VMEM:
        raise Dx7SysexError("Invalid DX7 VMEM manufacturer or format header")
    if raw[4] != 0x20 or raw[5] != 0x00:
        raise Dx7SysexError("Unexpected DX7 VMEM byte count header")

    payload = raw[6 : 6 + VMEM_PAYLOAD_SIZE]
    checksum = raw[6 + VMEM_PAYLOAD_SIZE]
    expected = dx7_checksum(payload)
    if verify_checksum and checksum != expected:
        raise Dx7SysexError(
            f"DX7 VMEM checksum mismatch: got 0x{checksum:02X}, expected 0x{expected:02X}"
        )

    return [
        _decode_vmem_voice(payload[i * VMEM_VOICE_SIZE : (i + 1) * VMEM_VOICE_SIZE])
        for i in range(VMEM_VOICE_COUNT)
    ]


def decode_dx7_syx(syx: bytes | bytearray, *, verify_checksum: bool = True) -> list[FmPatch]:
    """Auto-detect and decode either a 1-voice VCED (163B) or 32-voice VMEM (4104B) DX7 SysEx."""
    raw = bytes(syx)
    if len(raw) == VCED_TOTAL_SIZE and len(raw) > 3 and raw[3] == DX7_FORMAT_VCED:
        return [decode_vced(raw, verify_checksum=verify_checksum)]
    if len(raw) == VMEM_TOTAL_SIZE and len(raw) > 3 and raw[3] == DX7_FORMAT_VMEM:
        return decode_vmem(raw, verify_checksum=verify_checksum)
    raise Dx7SysexError(
        f"Unrecognized DX7 SysEx format (expected {VCED_TOTAL_SIZE}B VCED or "
        f"{VMEM_TOTAL_SIZE}B VMEM, got {len(raw)}B)"
    )


def load_dx7_file(path: Path | str, *, verify_checksum: bool = True) -> list[FmPatch]:
    """Load and decode a Yamaha DX7 .syx file (VCED or VMEM)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"DX7 SysEx file not found: {p}")
    if not p.is_file():
        raise Dx7SysexError(f"DX7 SysEx path is not a regular file: {p}")
    size = p.stat().st_size
    if size > VMEM_TOTAL_SIZE:
        raise Dx7SysexError(
            f"DX7 SysEx file exceeds maximum allowed size ({size} > {VMEM_TOTAL_SIZE} bytes)"
        )
    data = p.read_bytes()
    return decode_dx7_syx(data, verify_checksum=verify_checksum)


def save_dx7_vced(patch: FmPatch, path: Path | str, *, channel: int = 0) -> Path:
    """Encode and write a single-voice DX7 VCED .syx file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_vced(patch, channel=channel))
    return out


def save_dx7_vmem(
    patches: Sequence[FmPatch],
    path: Path | str,
    *,
    channel: int = 0,
    pad_with_init: bool = True,
) -> Path:
    """Encode and write a 32-voice DX7 VMEM .syx bank file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_vmem(patches, channel=channel, pad_with_init=pad_with_init))
    return out
