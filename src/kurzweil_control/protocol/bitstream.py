"""SysEx bitstream codecs: PC4 7-bit LSB-first (verified) + legacy K2x00 MSB-first & nibblized."""

from __future__ import annotations

from dataclasses import dataclass

PC4_SYSEX_PREFIX = b"\xf0\x07\x46\x01"
PC4_STATUS_OK = 0x01
PC4_STATUS_REJECTED = 0x20


def _validate_7bit(data: bytes | bytearray, codec_name: str) -> None:
    for idx, b in enumerate(data):
        if b >= 0x80:
            raise ValueError(
                f"{codec_name}: illegal 8-bit value 0x{b:02X} at offset {idx} (must be < 0x80)"
            )


def pack_7bit_lsb(data: bytes | bytearray) -> bytes:
    """Pack 8-bit binary bytes into PC4 continuous 7-bit LSB-first MIDI SysEx bytes."""
    bits = 0
    nbits = 0
    out = bytearray()
    for b in data:
        bits |= (b & 0xFF) << nbits
        nbits += 8
        while nbits >= 7:
            out.append(bits & 0x7F)
            bits >>= 7
            nbits -= 7
    if nbits > 0:
        out.append(bits & 0x7F)
    return bytes(out)


def unpack_7bit_lsb(data: bytes | bytearray) -> bytes:
    """Unpack PC4 continuous 7-bit LSB-first MIDI SysEx bytes into 8-bit binary bytes."""
    _validate_7bit(data, "unpack_7bit_lsb")
    bits = 0
    nbits = 0
    out = bytearray()
    for b in data:
        bits |= (b & 0x7F) << nbits
        nbits += 7
        while nbits >= 8:
            out.append(bits & 0xFF)
            bits >>= 8
            nbits -= 8
    return bytes(out)


def pack_7bit_msb(data: bytes | bytearray) -> bytes:
    """Pack 8-bit binary bytes into legacy Kurzweil K2x00 7-bit MSB-first bitstream."""
    bits = 0
    nbits = 0
    out = bytearray()
    for b in data:
        bits = (bits << 8) | (b & 0xFF)
        nbits += 8
        while nbits >= 7:
            nbits -= 7
            out.append((bits >> nbits) & 0x7F)
            bits &= (1 << nbits) - 1
    if nbits > 0:
        out.append((bits << (7 - nbits)) & 0x7F)
    return bytes(out)


def unpack_7bit_msb(data: bytes | bytearray) -> bytes:
    """Unpack legacy Kurzweil K2x00 7-bit MSB-first bitstream into 8-bit binary bytes."""
    _validate_7bit(data, "unpack_7bit_msb")
    bits = 0
    nbits = 0
    out = bytearray()
    for b in data:
        bits = (bits << 7) | (b & 0x7F)
        nbits += 7
        while nbits >= 8:
            nbits -= 8
            out.append((bits >> nbits) & 0xFF)
            bits &= (1 << nbits) - 1
    return bytes(out)


def pack_nibblized(data: bytes | bytearray) -> bytes:
    """Pack 8-bit binary bytes into legacy Kurzweil K2x00 nibblized (high-nibble, low-nibble) bytes."""
    out = bytearray(len(data) * 2)
    for idx, b in enumerate(data):
        out[idx * 2] = (b >> 4) & 0x0F
        out[idx * 2 + 1] = b & 0x0F
    return bytes(out)


def unpack_nibblized(data: bytes | bytearray) -> bytes:
    """Unpack legacy Kurzweil K2x00 nibblized SysEx bytes into 8-bit binary bytes."""
    if len(data) % 2 != 0:
        raise ValueError(f"unpack_nibblized: odd input length {len(data)}")
    out = bytearray(len(data) // 2)
    for idx in range(0, len(data), 2):
        hi = data[idx]
        lo = data[idx + 1]
        if hi > 0x0F or lo > 0x0F:
            raise ValueError(
                f"unpack_nibblized: nibble out of range 0..15 at offset {idx}: ({hi:#x}, {lo:#x})"
            )
        out[idx // 2] = (hi << 4) | lo
    return bytes(out)


@dataclass(frozen=True)
class PC4Envelope:
    """Parsed Kurzweil PC4 native SysEx frame (F0 07 46 01 <dev> <cmd> ... F7)."""

    raw: bytes
    device_id: int
    command: int
    field_a: int | None
    field_b: int | None
    sub: int | None
    status: int | None
    payload_7bit: bytes
    payload_8bit: bytes

    @property
    def is_ok(self) -> bool:
        return self.status == PC4_STATUS_OK

    @property
    def is_rejected(self) -> bool:
        return self.status == PC4_STATUS_REJECTED


def build_pc4_frame(
    device_id: int,
    command: int,
    body: bytes | bytearray = b"",
) -> bytes:
    """Construct a validated Kurzweil PC4 native SysEx frame."""
    if not 0 <= device_id <= 0x7F:
        raise ValueError(f"device_id must be 0..127, got {device_id}")
    if not 0 <= command <= 0x7F:
        raise ValueError(f"command must be 0..127, got {command}")
    _validate_7bit(body, "build_pc4_frame")
    return PC4_SYSEX_PREFIX + bytes([device_id, command]) + bytes(body) + b"\xf7"


def parse_pc4_envelope(frame: bytes | bytearray) -> PC4Envelope:
    """Decode a Kurzweil PC4 native SysEx frame (both short commands and 12-byte response envelopes)."""
    raw = bytes(frame)
    if len(raw) < 7 or not raw.startswith(PC4_SYSEX_PREFIX) or raw[-1] != 0xF7:
        raise ValueError(f"Not a valid PC4 F0 07 46 01 SysEx frame (len={len(raw)})")
    _validate_7bit(raw[1:-1], "parse_pc4_envelope")

    device_id = raw[4]
    command = raw[5]

    if len(raw) >= 13:
        field_a = (raw[6] << 7) | raw[7]
        field_b = (raw[8] << 7) | raw[9]
        sub = raw[10]
        status = raw[11]
        payload_7bit = raw[12:-1]
        payload_8bit = unpack_7bit_lsb(payload_7bit) if payload_7bit else b""
        return PC4Envelope(
            raw=raw,
            device_id=device_id,
            command=command,
            field_a=field_a,
            field_b=field_b,
            sub=sub,
            status=status,
            payload_7bit=payload_7bit,
            payload_8bit=payload_8bit,
        )

    payload_7bit = raw[6:-1]
    return PC4Envelope(
        raw=raw,
        device_id=device_id,
        command=command,
        field_a=None,
        field_b=None,
        sub=None,
        status=None,
        payload_7bit=payload_7bit,
        payload_8bit=b"",
    )
