"""Verified Kurzweil PC4 native SysEx (F0 07 46 01) and NRPN/KSA (CC 110-119) protocol definitions.

All opcodes, framing rules, and payload encodings in this module were extracted passively from
PC4 SoundEditor and verified read-only against live Kurzweil PC4 OS 4.46 hardware.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

from kurzweil_control.protocol.bitstream import (
    PC4_SYSEX_PREFIX,
    build_pc4_frame,
    pack_7bit_lsb,
    unpack_7bit_lsb,
)

PC4_MANUFACTURER_ID = 0x07
PC4_FAMILY_ID = 0x46
PC4_MODEL_ID = 0x01
PC4_DEFAULT_DEVICE_ID = 0x00
PC4_OMNI_DEVICE_ID = 0x7F

PC4_MODE_ROM_USER = 0x20
PC4_USER_ID_START = 4096
PC4_MAX_OBJECT_ID = 8191

PC4_RESPONSE_HEADER_LEN = 12
PC4_ASCII_NAME_OFFSET = 12
PC4_ASCII_NAME_LENGTH = 20
PC4_NAMED_PAYLOAD_OFFSET = 32

NRPN_SIGNED_CENTER = 8192  # 0x2000


class PC4Status(IntEnum):
    """Status byte at offset 11 of a 12-byte PC4 SysEx response header."""

    OK = 0x01
    REJECTED = 0x20
    NOT_FOUND = 0x24


class PC4SectionCommand(IntEnum):
    """Top-level command bytes for Dump_Request (read) and Dump_Send (write)."""

    PROGRAM = 0x02
    MASTER = 0x04
    VAST_ALG = 0x05
    MULTI = 0x0B
    FX_PRESET = 0x0C
    FX_CHAIN = 0x0D


class PC4ProgramSection(IntEnum):
    """Section selectors for cmd 0x02 (Program)."""

    COMMON = 0x00
    VAST_LAYER = 0x01
    KB3 = 0x02
    SUMMARY = 0x03
    INFO = 0x04
    VPT = 0x05
    ARP = 0x06
    EXTRA = 0x07
    FM_LAYER = 0x09
    CC_SEQ = 0x0A
    PAD = 0x0B
    WRITE_COMMIT = 0x11


class PC4MasterSection(IntEnum):
    """Table selectors for cmd 0x04 (Master / Global settings)."""

    MIDI = 0x00
    FX = 0x01
    EDIT_CATEGORIES = 0x02
    CHANNEL_VOL_PAN_PROG = 0x03
    GM_BANK_MAP = 0x04
    AUDIO_EQ = 0x05


class PC4VastAlgSection(IntEnum):
    """Section selectors for cmd 0x05 (V.A.S.T. Algorithm)."""

    ROM_USER = 0x00
    EDIT_BUFFER = 0x01


class PC4MultiSection(IntEnum):
    """Section selectors for cmd 0x0B (Multi / Setup)."""

    BASE = 0x00
    FX = 0x01
    ZONE = 0x02
    SUMMARY = 0x03
    CC_SEQ = 0x04
    ZONE_ADDITIONAL = 0x05
    WRITE_COMMIT = 0x11


class PC4FXChainSection(IntEnum):
    """Section selectors for cmd 0x0D (FX Chain).

    Sections 0x10..0x1F address individual FX box parameter payloads (0..15),
    verified passively from PC4 SoundEditor `_DumpReq_Module.ASK_FX_CHAINBOX`
    and live PC4 OS 4.46 read/write verification.
    """

    BASE_AND_BOXES = 0x00
    VIRTUAL_PARAMS = 0x04
    BOX_0 = 0x10
    BOX_1 = 0x11
    BOX_2 = 0x12
    BOX_3 = 0x13
    BOX_4 = 0x14
    BOX_5 = 0x15
    BOX_6 = 0x16
    BOX_7 = 0x17
    BOX_8 = 0x18
    BOX_9 = 0x19
    BOX_10 = 0x1A
    BOX_11 = 0x1B
    BOX_12 = 0x1C
    BOX_13 = 0x1D
    BOX_14 = 0x1E
    BOX_15 = 0x1F
    WRITE_COMMIT = 0x11


class PC4ControlCommand(IntEnum):
    """Direct PC4 native SysEx control commands (F0 07 46 01 <dev> <cmd> ... F7)."""

    SELECT_MULTI = 0x11
    FXBOX_ENTER = 0x12
    FXBOX_LEAVE = 0x13
    SELECT_PROGRAM = 0x20
    FXBOX_INSERT = 0x23
    FXBOX_DELETE = 0x24
    FXBOX_BYPASS = 0x25
    FXBOX_UNBYPASS = 0x26
    MODE_PROGRAM = 0x30
    MODE_MULTI = 0x31
    GET_CHANNEL = 0x33
    SET_CHANNEL = 0x40
    FXBOX_CHANGE = 0x48


class PC4ObjectManagerCommand(IntEnum):
    """Object Manager wrapper command bytes (host TX = 0x5A, synth RX = 0x5B)."""

    TX = 0x5A
    RX = 0x5B


class PC4ObjectSubOp(IntEnum):
    """Sub-opcodes inside 0x5A / 0x5B Object Manager messages."""

    LOAD = 0x01
    DACK = 0x02
    DNAK = 0x03
    DIR = 0x04
    INFO = 0x05
    NEW = 0x06
    DELETE = 0x07
    OPEN = 0x20
    SAVE = 0x21
    SAVE_AS = 0x22
    CLOSE = 0x23


class PC4ObjectTypeId(IntEnum):
    """PC4-native 14-bit object type IDs used by the 0x5A Object Manager."""

    SAMPLE = 0x67
    SHIFT_PATTERN = 0x70
    KEYMAP_LEGACY = 0x85
    MULTI = 0x8A
    SONG = 0x95
    PROGRAM = 0x97
    FX_CHAIN = 0x9B
    FX_ALG = 0x9C
    VAST_ALG = 0x9D
    KEYMAP = 0x9E
    ARP_PRESET = 0xA3
    INTONATION_PATTERN = 0xA4
    CC_SEQ_PRESET = 0xA8
    VELOCITY_PATTERN = 0xAE


class PC4NrpnCC(IntEnum):
    """Kurzweil real-time Edit Buffer parameter control MIDI CC numbers (CC 110-119)."""

    SPACE = 110  # 0x6E
    SUB_BLOCK = 111  # 0x6F
    PAGE = 112  # 0x70
    PARAM_HI = 113  # 0x71
    PARAM_LO = 114  # 0x72
    KSA_PREFIX = 115  # 0x73
    KSA_VAL_B2 = 116  # 0x74
    KSA_VAL_B1 = 117  # 0x75
    VAL_MSB = 118  # 0x76
    VAL_LSB = 119  # 0x77


class PC4NrpnSpace(IntEnum):
    """Verified Kurzweil CC 110 parameter spaces."""

    VAST_ALG = 0x0B
    SYSTEM_MODE = 0x0C


# Strict verified opcode / section / flag allowlists (Rule 4: never send unverified F0 07 46 01 opcodes)
VERIFIED_SECTION_COMMANDS: frozenset[int] = frozenset(int(c) for c in PC4SectionCommand)

VERIFIED_SECTIONS_BY_CMD: dict[int, frozenset[int]] = {
    int(PC4SectionCommand.PROGRAM): frozenset(int(s) for s in PC4ProgramSection),
    int(PC4SectionCommand.MASTER): frozenset(int(s) for s in PC4MasterSection),
    int(PC4SectionCommand.VAST_ALG): frozenset(int(s) for s in PC4VastAlgSection),
    int(PC4SectionCommand.MULTI): frozenset(int(s) for s in PC4MultiSection),
    int(PC4SectionCommand.FX_PRESET): frozenset({0x00}),
    int(PC4SectionCommand.FX_CHAIN): frozenset(int(s) for s in PC4FXChainSection),
}

VERIFIED_DUMP_SEND_FLAGS: frozenset[int] = frozenset({0x00, 0x01, 0x03, 0x11})

VERIFIED_FXBOX_COMMANDS: frozenset[PC4ControlCommand] = frozenset(
    {
        PC4ControlCommand.FXBOX_ENTER,
        PC4ControlCommand.FXBOX_LEAVE,
        PC4ControlCommand.FXBOX_INSERT,
        PC4ControlCommand.FXBOX_DELETE,
        PC4ControlCommand.FXBOX_BYPASS,
        PC4ControlCommand.FXBOX_UNBYPASS,
        PC4ControlCommand.FXBOX_CHANGE,
    }
)
_VERIFIED_FXBOX_COMMAND_INTS: frozenset[int] = frozenset(int(c) for c in VERIFIED_FXBOX_COMMANDS)

# Base sections whose response payload begins with 20 raw ASCII name bytes at [12..31]
# followed by 7-bit LSB-first packed data starting at offset 32.
NAMED_SECTIONS: frozenset[tuple[int, int]] = frozenset(
    {
        (int(PC4SectionCommand.PROGRAM), int(PC4ProgramSection.COMMON)),
        (int(PC4SectionCommand.MULTI), int(PC4MultiSection.BASE)),
        (int(PC4SectionCommand.FX_CHAIN), int(PC4FXChainSection.BASE_AND_BOXES)),
    }
)


@dataclass(frozen=True)
class PC4SectionResponse:
    """Decoded response from a PC4 Dump_Request (cmd 0x02/0x04/0x05/0x0B/0x0C/0x0D)."""

    raw: bytes
    device_id: int
    command: int
    object_id: int
    mode_or_ch: int
    section: int
    sub_idx: int
    status: int
    name: str | None
    payload_7bit: bytes
    payload_8bit: bytes

    @property
    def is_ok(self) -> bool:
        return self.status == PC4Status.OK

    @property
    def is_not_found(self) -> bool:
        return self.status == PC4Status.NOT_FOUND

    @property
    def is_rejected(self) -> bool:
        return self.status == PC4Status.REJECTED


@dataclass(frozen=True)
class PC4ObjectManagerResponse:
    """Decoded response from a PC4 0x5B Object Manager reply."""

    raw: bytes
    device_id: int
    sub_op: int
    object_type: int
    object_id: int
    payload: bytes


@dataclass(frozen=True)
class PC4NrpnAddress:
    """5-byte Kurzweil CC 110-114 parameter address for live Edit Buffer editing."""

    space: int
    sub_block: int
    page: int
    param_hi: int
    param_lo: int


NAMED_NRPN_ALIASES: dict[str, PC4NrpnAddress] = {
    "system.mode": PC4NrpnAddress(
        space=int(PC4NrpnSpace.SYSTEM_MODE),
        sub_block=0,
        page=0,
        param_hi=0,
        param_lo=0x0B,
    ),
    "vast.alg.input": PC4NrpnAddress(
        space=int(PC4NrpnSpace.VAST_ALG),
        sub_block=0,
        page=0,
        param_hi=0,
        param_lo=0x01,
    ),
    "vast.alg.output": PC4NrpnAddress(
        space=int(PC4NrpnSpace.VAST_ALG),
        sub_block=0,
        page=0,
        param_hi=0,
        param_lo=0x03,
    ),
    "vast.alg.out_mode": PC4NrpnAddress(
        space=int(PC4NrpnSpace.VAST_ALG),
        sub_block=0,
        page=0,
        param_hi=0,
        param_lo=0x04,
    ),
    "vast.alg.connect": PC4NrpnAddress(
        space=int(PC4NrpnSpace.VAST_ALG),
        sub_block=0,
        page=0,
        param_hi=0,
        param_lo=0x05,
    ),
    "vast.alg.enter": PC4NrpnAddress(
        space=int(PC4NrpnSpace.VAST_ALG),
        sub_block=0,
        page=0,
        param_hi=0,
        param_lo=0x06,
    ),
    "vast.alg.leave": PC4NrpnAddress(
        space=int(PC4NrpnSpace.VAST_ALG),
        sub_block=0,
        page=0,
        param_hi=0,
        param_lo=0x08,
    ),
}

# Flash-committing NRPN aliases kept separate from volatile Edit Buffer aliases
FLASH_COMMIT_NRPN_ALIASES: dict[str, PC4NrpnAddress] = {
    "vast.alg.save": PC4NrpnAddress(
        space=int(PC4NrpnSpace.VAST_ALG),
        sub_block=0,
        page=0,
        param_hi=0,
        param_lo=0x07,
    ),
}


def _check_u7(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0x7F:
        raise ValueError(f"{name} must be an integer in 0..127, got {value!r}")
    return value


def _check_u14(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0x3FFF:
        raise ValueError(f"{name} must be an integer in 0..16383, got {value!r}")
    return value


def _check_channel(channel: int) -> int:
    if isinstance(channel, bool) or not isinstance(channel, int) or not 0 <= channel <= 15:
        raise ValueError(
            f"channel must be an integer in 0..15, got {channel!r} "
            "(PC4 OS 4.46 stalls SysEx on out-of-range channel indices)"
        )
    return channel


def _check_mode_or_ch(mode_or_ch: int, cmd: int) -> int:
    """Ensure mode_or_ch is strictly an edit-buffer channel (0..15) or ROM/User selector (0x20)."""
    if isinstance(mode_or_ch, bool) or not isinstance(mode_or_ch, int):
        raise ValueError(f"mode_or_ch must be an int, got {mode_or_ch!r}")
    if mode_or_ch == PC4_MODE_ROM_USER:
        if cmd == int(PC4SectionCommand.MASTER):
            raise ValueError("Master table queries (cmd 0x04) require mode_or_ch=0")
        return mode_or_ch
    if 0 <= mode_or_ch <= 15:
        return mode_or_ch
    raise ValueError(
        f"Unsafe mode_or_ch={mode_or_ch:#x} for cmd={cmd:#x}: must be 0..15 (edit buffer channel) "
        f"or 0x20 (ROM/User by ID). Values >= 0x10 on cmd 0x05 stall PC4 OS 4.46 SysEx."
    )


def encode_u14_be(value: int) -> tuple[int, int]:
    """Encode 14-bit integer as big-endian 7-bit pair (hi, lo)."""
    v = _check_u14(value, "value")
    return (v >> 7) & 0x7F, v & 0x7F


def decode_u14_be(hi: int, lo: int) -> int:
    """Decode big-endian 7-bit pair (hi, lo) into a 14-bit integer."""
    return (_check_u7(hi, "hi") << 7) | _check_u7(lo, "lo")


def encode_u14_le(value: int) -> tuple[int, int]:
    """Encode 14-bit integer as little-endian 7-bit pair (lo, hi) for 0x5A/0x5B Object Manager."""
    v = _check_u14(value, "value")
    return v & 0x7F, (v >> 7) & 0x7F


def decode_u14_le(lo: int, hi: int) -> int:
    """Decode little-endian 7-bit pair (lo, hi) from 0x5A/0x5B Object Manager into a 14-bit int."""
    return _check_u7(lo, "lo") | (_check_u7(hi, "hi") << 7)


def encode_ascii_name(name: str, length: int = PC4_ASCII_NAME_LENGTH) -> bytes:
    """Encode an object name to fixed-width 7-bit printable ASCII, null-padded."""
    cleaned = bytes(
        b if 0x20 <= b <= 0x7E else ord("?")
        for b in name.encode("ascii", errors="replace")[:length]
    )
    return cleaned.ljust(length, b"\x00")


def decode_ascii_name(raw_name: bytes | bytearray) -> str:
    """Decode a null-padded 7-bit ASCII object name field."""
    head = bytes(raw_name).split(b"\x00", 1)[0]
    return head.decode("ascii", errors="replace").rstrip()


def _check_verified_section_cmd(cmd: int | PC4SectionCommand) -> int:
    c = _check_u7(cmd, "cmd")
    if c not in VERIFIED_SECTION_COMMANDS:
        raise ValueError(
            f"Unverified PC4 section command 0x{c:02X}; must be a verified PC4SectionCommand "
            f"({sorted(hex(x) for x in VERIFIED_SECTION_COMMANDS)})"
        )
    return c


def _check_verified_section(cmd: int, section: int) -> int:
    sec = _check_u7(section, "section")
    allowed = VERIFIED_SECTIONS_BY_CMD[cmd]
    if sec not in allowed:
        if cmd == int(PC4SectionCommand.MASTER):
            raise ValueError(f"Master table section must be 0..5, got {sec}")
        raise ValueError(
            f"Unverified section 0x{sec:02X} for PC4 cmd 0x{cmd:02X}; "
            f"allowed sections: {sorted(hex(x) for x in allowed)}"
        )
    return sec


def _check_verified_dump_send_flag(flag: int) -> int:
    flg = _check_u7(flag, "flag")
    if flg not in VERIFIED_DUMP_SEND_FLAGS:
        raise ValueError(
            f"Unverified Dump_Send flag 0x{flg:02X}; must be one of "
            f"{sorted(hex(x) for x in VERIFIED_DUMP_SEND_FLAGS)}"
        )
    return flg


def build_dump_request(
    cmd: int | PC4SectionCommand,
    object_id: int = 0,
    *,
    mode_or_ch: int = PC4_MODE_ROM_USER,
    section: int = 0,
    sub_idx: int = 0,
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    """Build a verified 13-byte PC4 Dump_Request SysEx frame."""
    c = _check_verified_section_cmd(cmd)
    moc = _check_mode_or_ch(mode_or_ch, c)
    sec = _check_verified_section(c, section)
    sub = _check_u7(sub_idx, "sub_idx")
    id_hi, id_lo = encode_u14_be(object_id)

    body = bytes([id_hi, id_lo, moc, sec, sub, 0x00])
    return build_pc4_frame(device_id, c, body)


def build_dump_send(
    cmd: int | PC4SectionCommand,
    object_id: int,
    payload_8bit: bytes | bytearray,
    *,
    mode_or_ch: int = PC4_MODE_ROM_USER,
    section: int = 0,
    sub_idx: int = 0,
    flag: int = 0,
    name: str | None = None,
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    """Build a PC4 Dump_Send SysEx frame (section write / Edit Buffer update / object commit)."""
    c = _check_verified_section_cmd(cmd)
    moc = _check_mode_or_ch(mode_or_ch, c)
    sec = _check_verified_section(c, section)
    sub = _check_u7(sub_idx, "sub_idx")
    flg = _check_verified_dump_send_flag(flag)
    id_hi, id_lo = encode_u14_be(object_id)

    encoded_payload = bytearray()
    if name is not None:
        encoded_payload.extend(encode_ascii_name(name, PC4_ASCII_NAME_LENGTH))
    if payload_8bit:
        encoded_payload.extend(pack_7bit_lsb(payload_8bit))

    body = bytes([id_hi, id_lo, moc, sec, sub, flg]) + bytes(encoded_payload)
    return build_pc4_frame(device_id, c, body)


def parse_section_response(frame: bytes | bytearray) -> PC4SectionResponse:
    """Parse a PC4 Dump_Request response frame, handling named 20-byte ASCII headers cleanly."""
    raw = bytes(frame)
    if len(raw) < 13 or not raw.startswith(PC4_SYSEX_PREFIX) or raw[-1] != 0xF7:
        raise ValueError(f"Not a valid PC4 section response frame (len={len(raw)})")
    for idx, b in enumerate(raw[1:-1], start=1):
        if b >= 0x80:
            raise ValueError(f"Illegal non-7-bit byte 0x{b:02X} at offset {idx}")

    device_id = raw[4]
    command = raw[5]
    object_id = decode_u14_be(raw[6], raw[7])
    mode_or_ch = raw[8]
    section = raw[9]
    sub_idx = raw[10]
    status = raw[11]

    if status != PC4Status.OK or len(raw) == 13:
        return PC4SectionResponse(
            raw=raw,
            device_id=device_id,
            command=command,
            object_id=object_id,
            mode_or_ch=mode_or_ch,
            section=section,
            sub_idx=sub_idx,
            status=status,
            name=None,
            payload_7bit=b"",
            payload_8bit=b"",
        )

    if (command, section) in NAMED_SECTIONS and len(raw) >= PC4_NAMED_PAYLOAD_OFFSET + 1:
        name: str | None = decode_ascii_name(raw[PC4_ASCII_NAME_OFFSET:PC4_NAMED_PAYLOAD_OFFSET])
        payload_7bit = raw[PC4_NAMED_PAYLOAD_OFFSET:-1]
    else:
        name = None
        payload_7bit = raw[PC4_RESPONSE_HEADER_LEN:-1]

    payload_8bit = unpack_7bit_lsb(payload_7bit) if payload_7bit else b""
    return PC4SectionResponse(
        raw=raw,
        device_id=device_id,
        command=command,
        object_id=object_id,
        mode_or_ch=mode_or_ch,
        section=section,
        sub_idx=sub_idx,
        status=status,
        name=name,
        payload_7bit=payload_7bit,
        payload_8bit=payload_8bit,
    )


# ---------------------------------------------------------------------------
# Direct Control Commands (Master_Module)
# ---------------------------------------------------------------------------


def build_mode_program(device_id: int = PC4_DEFAULT_DEVICE_ID) -> bytes:
    return build_pc4_frame(device_id, int(PC4ControlCommand.MODE_PROGRAM))


def build_mode_multi(device_id: int = PC4_DEFAULT_DEVICE_ID) -> bytes:
    return build_pc4_frame(device_id, int(PC4ControlCommand.MODE_MULTI))


def build_get_channel(device_id: int = PC4_DEFAULT_DEVICE_ID) -> bytes:
    return build_pc4_frame(device_id, int(PC4ControlCommand.GET_CHANNEL))


def parse_get_channel_response(frame: bytes | bytearray) -> int:
    """Parse F0 07 46 01 <dev> 33 00 00 00 00 00 <ch> F7 -> 0..15."""
    raw = bytes(frame)
    if (
        len(raw) != 13
        or not raw.startswith(PC4_SYSEX_PREFIX)
        or raw[5] != int(PC4ControlCommand.GET_CHANNEL)
        or raw[-1] != 0xF7
    ):
        raise ValueError(f"Not a valid PC4 GET_CHANNEL response: {raw.hex(' ')}")
    return _check_channel(raw[11])


def build_set_channel(channel: int, device_id: int = PC4_DEFAULT_DEVICE_ID) -> bytes:
    ch = _check_channel(channel)
    return build_pc4_frame(device_id, int(PC4ControlCommand.SET_CHANNEL), bytes([ch]))


def build_select_program(
    channel: int,
    program_id: int,
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    ch = _check_channel(channel)
    bank, prog = encode_u14_be(program_id)
    return build_pc4_frame(
        device_id,
        int(PC4ControlCommand.SELECT_PROGRAM),
        bytes([ch, bank, prog]),
    )


def build_select_multi(multi_id: int, device_id: int = PC4_DEFAULT_DEVICE_ID) -> bytes:
    bank, prog = encode_u14_be(multi_id)
    return build_pc4_frame(
        device_id,
        int(PC4ControlCommand.SELECT_MULTI),
        bytes([bank, prog]),
    )


def build_fxbox_command(
    cmd: PC4ControlCommand,
    channel: int,
    box_idx: int,
    *extra: int,
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    if isinstance(cmd, bool) or not isinstance(cmd, int) or int(cmd) not in _VERIFIED_FXBOX_COMMAND_INTS:
        raise ValueError(
            f"Unverified FX box command {cmd!r}; must be one of "
            f"{sorted(c.name for c in VERIFIED_FXBOX_COMMANDS)}"
        )
    ch = _check_channel(channel)
    box = _check_u7(box_idx, "box_idx")
    args = bytes([ch, box] + [_check_u7(x, "fxbox_arg") for x in extra])
    return build_pc4_frame(device_id, int(cmd), args)


# ---------------------------------------------------------------------------
# 0x5A / 0x5B Object Manager (7-bit little-endian type & ID!)
# ---------------------------------------------------------------------------


def build_object_manager_frame(
    sub_op: int | PC4ObjectSubOp,
    object_type: int | PC4ObjectTypeId,
    object_id: int,
    *,
    extra: bytes | bytearray = b"",
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    """Build F0 07 46 01 <dev> 5A <sub_op> 00 <type_lo> <type_hi> <id_lo> <id_hi> [extra] F7."""
    sop = _check_u7(sub_op, "sub_op")
    type_lo, type_hi = encode_u14_le(object_type)
    id_lo, id_hi = encode_u14_le(object_id)
    body = bytes([sop, 0x00, type_lo, type_hi, id_lo, id_hi]) + bytes(extra)
    return build_pc4_frame(device_id, int(PC4ObjectManagerCommand.TX), body)


def build_open_object(
    object_type: int | PC4ObjectTypeId,
    object_id: int,
    *,
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    return build_object_manager_frame(
        PC4ObjectSubOp.OPEN, object_type, object_id, device_id=device_id
    )


def build_save_object(
    object_type: int | PC4ObjectTypeId,
    object_id: int,
    *,
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    return build_object_manager_frame(
        PC4ObjectSubOp.SAVE, object_type, object_id, device_id=device_id
    )


def build_save_object_as(
    object_type: int | PC4ObjectTypeId,
    object_id: int,
    name: str,
    *,
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    clean_name = bytes(
        b if 0x20 <= b <= 0x7E else ord("?")
        for b in name.encode("ascii", errors="replace")[:PC4_ASCII_NAME_LENGTH]
    )
    return build_object_manager_frame(
        PC4ObjectSubOp.SAVE_AS,
        object_type,
        object_id,
        extra=clean_name,
        device_id=device_id,
    )


def build_delete_object(
    object_type: int | PC4ObjectTypeId,
    object_id: int,
    *,
    device_id: int = PC4_DEFAULT_DEVICE_ID,
) -> bytes:
    return build_object_manager_frame(
        PC4ObjectSubOp.DELETE, object_type, object_id, device_id=device_id
    )


def parse_object_manager_response(frame: bytes | bytearray) -> PC4ObjectManagerResponse:
    """Parse a PC4 0x5B Object Manager reply frame."""
    raw = bytes(frame)
    if (
        len(raw) < 13
        or not raw.startswith(PC4_SYSEX_PREFIX)
        or raw[5] not in (int(PC4ObjectManagerCommand.RX), int(PC4ObjectManagerCommand.TX))
        or raw[-1] != 0xF7
    ):
        raise ValueError(f"Not a valid PC4 0x5A/0x5B Object Manager frame (len={len(raw)})")
    for idx, b in enumerate(raw[1:-1], start=1):
        if b >= 0x80:
            raise ValueError(f"Illegal non-7-bit byte 0x{b:02X} at offset {idx}")

    device_id = raw[4]
    sub_op = raw[6]
    object_type = decode_u14_le(raw[8], raw[9])
    object_id = decode_u14_le(raw[10], raw[11])
    return PC4ObjectManagerResponse(
        raw=raw,
        device_id=device_id,
        sub_op=sub_op,
        object_type=object_type,
        object_id=object_id,
        payload=raw[12:-1],
    )


# ---------------------------------------------------------------------------
# Kurzweil CC 110-119 Live Edit-Buffer NRPN / KSA Parameter Control
# ---------------------------------------------------------------------------


def encode_signed_offset14(value: int) -> tuple[int, int]:
    """Encode signed 14-bit value (-8192..8191) as offset-binary (msb, lsb) centered at 8192."""
    if isinstance(value, bool) or not isinstance(value, int) or not -8192 <= value <= 8191:
        raise ValueError(f"Signed 14-bit NRPN value must be in -8192..8191, got {value!r}")
    shifted = value + NRPN_SIGNED_CENTER
    return (shifted >> 7) & 0x7F, shifted & 0x7F


def decode_signed_offset14(msb: int, lsb: int) -> int:
    """Decode offset-binary 14-bit (msb, lsb) back to signed int (-8192..8191)."""
    return ((_check_u7(msb, "msb") << 7) | _check_u7(lsb, "lsb")) - NRPN_SIGNED_CENTER


def build_nrpn_messages(
    channel: int,
    space: int,
    sub_block: int,
    page: int,
    param_hi: int,
    param_lo: int,
    value: int,
) -> list[bytes]:
    """Build the 7-CC Kurzweil live Edit Buffer NRPN sequence (CC 110..114, 118, 119)."""
    ch = _check_channel(channel)
    status = 0xB0 | ch
    val_msb, val_lsb = encode_signed_offset14(value)
    pairs = (
        (int(PC4NrpnCC.SPACE), _check_u7(space, "space")),
        (int(PC4NrpnCC.SUB_BLOCK), _check_u7(sub_block, "sub_block")),
        (int(PC4NrpnCC.PAGE), _check_u7(page, "page")),
        (int(PC4NrpnCC.PARAM_HI), _check_u7(param_hi, "param_hi")),
        (int(PC4NrpnCC.PARAM_LO), _check_u7(param_lo, "param_lo")),
        (int(PC4NrpnCC.VAL_MSB), val_msb),
        (int(PC4NrpnCC.VAL_LSB), val_lsb),
    )
    return [bytes([status, cc, val]) for cc, val in pairs]


def build_ksa_messages(
    channel: int,
    prefix: int,
    sub_block: int,
    page: int,
    param_hi: int,
    param_lo: int,
    value: int,
) -> list[bytes]:
    """Build the extended Kurzweil KSA 9-CC sequence (CC 115, 111..114, 116..119) for wide values."""
    ch = _check_channel(channel)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFFFFFFF:
        raise ValueError(f"KSA unsigned 28-bit value out of range: {value!r}")
    status = 0xB0 | ch
    b3 = (value >> 21) & 0x7F
    b2 = (value >> 14) & 0x7F
    b1 = (value >> 7) & 0x7F
    b0 = value & 0x7F
    pairs = (
        (int(PC4NrpnCC.KSA_PREFIX), _check_u7(prefix, "prefix")),
        (int(PC4NrpnCC.SUB_BLOCK), _check_u7(sub_block, "sub_block")),
        (int(PC4NrpnCC.PAGE), _check_u7(page, "page")),
        (int(PC4NrpnCC.PARAM_HI), _check_u7(param_hi, "param_hi")),
        (int(PC4NrpnCC.PARAM_LO), _check_u7(param_lo, "param_lo")),
        (int(PC4NrpnCC.KSA_VAL_B2), b3),
        (int(PC4NrpnCC.KSA_VAL_B1), b2),
        (int(PC4NrpnCC.VAL_MSB), b1),
        (int(PC4NrpnCC.VAL_LSB), b0),
    )
    return [bytes([status, cc, val]) for cc, val in pairs]


def parse_nrpn_path(
    param_path: str,
    *,
    layer: int = 1,
    allow_flash_commit: bool = False,
) -> PC4NrpnAddress:
    """Resolve either a named volatile alias (e.g. 'system.mode') or raw 'nrpn:space:sub:page:hi:lo'."""
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise ValueError(f"layer must be an integer in 1..32, got {layer!r}")
    key = param_path.strip().lower()
    if key in NAMED_NRPN_ALIASES:
        return NAMED_NRPN_ALIASES[key]
    if allow_flash_commit and key in FLASH_COMMIT_NRPN_ALIASES:
        return FLASH_COMMIT_NRPN_ALIASES[key]
    if key.startswith("nrpn:"):
        parts = key.split(":")[1:]
        if len(parts) == 4:
            # Shorthand nrpn:space:page:hi:lo using 1-indexed layer -> 0-indexed sub_block
            if layer < 1 or layer > 32:
                raise ValueError(f"layer must be 1..32, got {layer}")
            space, page, hi, lo = (int(p, 0) for p in parts)
            return PC4NrpnAddress(
                space=_check_u7(space, "space"),
                sub_block=_check_u7(layer - 1, "sub_block"),
                page=_check_u7(page, "page"),
                param_hi=_check_u7(hi, "param_hi"),
                param_lo=_check_u7(lo, "param_lo"),
            )
        if len(parts) == 5:
            space, sub, page, hi, lo = (int(p, 0) for p in parts)
            return PC4NrpnAddress(
                space=_check_u7(space, "space"),
                sub_block=_check_u7(sub, "sub_block"),
                page=_check_u7(page, "page"),
                param_hi=_check_u7(hi, "param_hi"),
                param_lo=_check_u7(lo, "param_lo"),
            )
    raise ValueError(
        f"Unsupported PC4 NRPN parameter path {param_path!r}. "
        f"Use a known alias ({sorted(NAMED_NRPN_ALIASES)}) or 'nrpn:<space>:<sub_block>:<page>:<hi>:<lo>'."
    )


# ---------------------------------------------------------------------------
# Verified Global Table Decoders (cmd 0x04)
# ---------------------------------------------------------------------------


def parse_channel_program_table(payload_8bit: bytes) -> list[tuple[int, int, int, int]]:
    """Parse Master table 0x03 (130 bytes) -> 16 tuples of (channel, program_id, pan, volume)."""
    if len(payload_8bit) < 130:
        raise ValueError(
            f"Master table 0x03 payload too short: expected >= 130 bytes, got {len(payload_8bit)}"
        )
    entries: list[tuple[int, int, int, int]] = []
    for ch in range(16):
        off = 2 + ch * 8
        prog_id = struct.unpack_from(">H", payload_8bit, off)[0]
        pan = payload_8bit[off + 3]
        vol = payload_8bit[off + 4]
        entries.append((ch, prog_id, pan, vol))
    return entries


def parse_factory_categories(payload_8bit: bytes) -> list[int]:
    """Parse Master table 0x02 (>= 0x42 bytes) -> 13 Factory Program Category starting IDs."""
    if len(payload_8bit) < 0x42:
        raise ValueError(
            f"Master table 0x02 payload too short: expected >= 66 bytes, got {len(payload_8bit)}"
        )
    return list(struct.unpack_from(">13H", payload_8bit, 0x28))
