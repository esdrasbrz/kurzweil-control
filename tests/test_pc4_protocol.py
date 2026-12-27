"""Unit tests (offline via MockMidiTransport + real .syx fixtures) and opt-in hardware tests for PC4."""

from __future__ import annotations

from pathlib import Path

import pytest

from kurzweil_control.midi.transport import (
    MockMidiTransport,
    RtMidiTransport,
    SysExError,
    SysExResponderTimeoutError,
)
from kurzweil_control.models.fm import FmPatch
from kurzweil_control.protocol.bitstream import build_pc4_frame, pack_7bit_lsb
from kurzweil_control.protocol.dx7_fm import encode_vced, encode_vmem
from kurzweil_control.protocol.pc4 import PC4Adapter
from kurzweil_control.protocol.pc4_opcodes import (
    FLASH_COMMIT_NRPN_ALIASES,
    NAMED_NRPN_ALIASES,
    PC4_ASCII_NAME_LENGTH,
    PC4_MODE_ROM_USER,
    PC4_OMNI_DEVICE_ID,
    VERIFIED_FXBOX_COMMANDS,
    PC4ControlCommand,
    PC4FXChainSection,
    PC4MasterSection,
    PC4MultiSection,
    PC4NrpnCC,
    PC4ObjectManagerCommand,
    PC4ObjectSubOp,
    PC4ObjectTypeId,
    PC4ProgramSection,
    PC4SectionCommand,
    PC4Status,
    build_delete_object,
    build_dump_request,
    build_dump_send,
    build_fxbox_command,
    build_get_channel,
    build_ksa_messages,
    build_mode_multi,
    build_mode_program,
    build_nrpn_messages,
    build_open_object,
    build_save_object,
    build_save_object_as,
    build_select_multi,
    build_select_program,
    build_set_channel,
    decode_signed_offset14,
    decode_u14_be,
    decode_u14_le,
    encode_ascii_name,
    encode_signed_offset14,
    encode_u14_be,
    encode_u14_le,
    parse_channel_program_table,
    parse_factory_categories,
    parse_get_channel_response,
    parse_nrpn_path,
    parse_object_manager_response,
    parse_section_response,
)
from kurzweil_control.protocol.safety import (
    FactoryOverwriteError,
    OccupiedSlotError,
    OutOfBoundsError,
    SafetyGuard,
    SafetyViolationError,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
VERIFIED_DIR = FIXTURES_DIR / "pc4_verified"


def _load_fixture(path: Path) -> bytes:
    return path.read_bytes()


def _make_mock_section_response(
    cmd: PC4SectionCommand,
    object_id: int,
    payload_8bit: bytes,
    *,
    mode_or_ch: int = PC4_MODE_ROM_USER,
    section: int = 0,
    sub_idx: int = 0,
    status: int = PC4Status.OK,
    name: str | None = None,
    device_id: int = 0,
) -> bytes:
    """Build a synthetic synth RX section response frame (byte 11 is status, not TX flag)."""
    id_hi, id_lo = encode_u14_be(object_id)
    encoded = bytearray()
    if name is not None:
        encoded.extend(encode_ascii_name(name, PC4_ASCII_NAME_LENGTH))
    if payload_8bit:
        encoded.extend(pack_7bit_lsb(payload_8bit))
    body = bytes([id_hi, id_lo, mode_or_ch, section, sub_idx, status]) + bytes(encoded)
    return build_pc4_frame(device_id, int(cmd), body)


# ---------------------------------------------------------------------------
# Opcode Builders, Codecs & Real .syx Fixture Parsing
# ---------------------------------------------------------------------------


def test_u14_be_and_le_roundtrip() -> None:
    for val in (0, 1, 127, 128, 151, 4096, 4121, 4900, 8191, 16383):
        hi, lo = encode_u14_be(val)
        assert decode_u14_be(hi, lo) == val
        lo_le, hi_le = encode_u14_le(val)
        assert decode_u14_le(lo_le, hi_le) == val

    # Verified live encodings: 4121 = 0x20 0x19 BE; 4900 = 0x26 0x24 BE
    assert encode_u14_be(4121) == (0x20, 0x19)
    assert encode_u14_be(4900) == (0x26, 0x24)
    # 0x5A Object Manager uses 7-bit LE: Program 0x97 = (0x17, 0x01), 4900 = (0x24, 0x26)
    assert encode_u14_le(PC4ObjectTypeId.PROGRAM) == (0x17, 0x01)
    assert encode_u14_le(4900) == (0x24, 0x26)


def test_dump_request_matches_verified_live_tx_frames() -> None:
    assert build_dump_request(
        PC4SectionCommand.PROGRAM, 1, section=PC4ProgramSection.COMMON
    ) == bytes.fromhex("F0 07 46 01 00 02 00 01 20 00 00 00 F7")
    assert build_dump_request(
        PC4SectionCommand.PROGRAM, 1, section=PC4ProgramSection.VAST_LAYER, sub_idx=0
    ) == bytes.fromhex("F0 07 46 01 00 02 00 01 20 01 00 00 F7")
    assert build_dump_request(
        PC4SectionCommand.PROGRAM, 4121, section=PC4ProgramSection.INFO
    ) == bytes.fromhex("F0 07 46 01 00 02 20 19 20 04 00 00 F7")
    assert build_dump_request(
        PC4SectionCommand.PROGRAM, 4900, section=PC4ProgramSection.INFO
    ) == bytes.fromhex("F0 07 46 01 00 02 26 24 20 04 00 00 F7")
    assert build_dump_request(
        PC4SectionCommand.PROGRAM, 0, mode_or_ch=8, section=PC4ProgramSection.COMMON
    ) == bytes.fromhex("F0 07 46 01 00 02 00 00 08 00 00 00 F7")
    assert build_dump_request(
        PC4SectionCommand.MULTI, 1, section=PC4MultiSection.BASE
    ) == bytes.fromhex("F0 07 46 01 00 0B 00 01 20 00 00 00 F7")
    assert build_dump_request(
        PC4SectionCommand.FX_CHAIN, 1, section=PC4FXChainSection.BASE_AND_BOXES
    ) == bytes.fromhex("F0 07 46 01 00 0D 00 01 20 00 00 00 F7")
    assert build_dump_request(
        PC4SectionCommand.MASTER, 0, mode_or_ch=0, section=PC4MasterSection.CHANNEL_VOL_PAN_PROG
    ) == bytes.fromhex("F0 07 46 01 00 04 00 00 00 03 00 00 F7")


def test_dump_request_rejects_unsafe_channel_and_master_bounds() -> None:
    # PC4 OS 4.46 stalls SysEx if mode_or_ch == 0x10 (16) is sent to cmd 0x05!
    with pytest.raises(ValueError, match="Unsafe mode_or_ch"):
        build_dump_request(PC4SectionCommand.VAST_ALG, 0, mode_or_ch=16, section=0)
    with pytest.raises(ValueError, match="Unsafe mode_or_ch"):
        build_dump_request(PC4SectionCommand.PROGRAM, 0, mode_or_ch=16, section=0)
    with pytest.raises(ValueError, match="Master table section"):
        build_dump_request(PC4SectionCommand.MASTER, 0, mode_or_ch=0, section=6)
    with pytest.raises(ValueError, match="require mode_or_ch=0"):
        build_dump_request(PC4SectionCommand.MASTER, 0, mode_or_ch=PC4_MODE_ROM_USER, section=0)


def test_parse_named_and_unnamed_verified_fixtures() -> None:
    # Named base sections (20-byte ASCII name at [12..31] + 7-bit LSB payload at [32..-2])
    prog1 = parse_section_response(_load_fixture(VERIFIED_DIR / "prog1_comm_rx_0.syx"))
    assert prog1.is_ok
    assert prog1.object_id == 1
    assert prog1.name == "Dyn 9ft Grand"
    assert len(prog1.payload_8bit) > 100

    multi1 = parse_section_response(_load_fixture(VERIFIED_DIR / "multi1_base_rx_0.syx"))
    assert multi1.is_ok
    assert multi1.object_id == 1
    assert multi1.name == "Piano/AC Bass"
    assert len(multi1.payload_8bit) > 30

    fx1 = parse_section_response(_load_fixture(VERIFIED_DIR / "fxchain1_rx_0.syx"))
    assert fx1.is_ok
    assert fx1.object_id == 1
    assert fx1.name == "Little Booth"
    assert len(fx1.payload_8bit) > 300

    edit0 = parse_section_response(_load_fixture(VERIFIED_DIR / "edit_ch0_comm_rx_0.syx"))
    assert edit0.is_ok
    assert edit0.mode_or_ch == 0
    assert edit0.name is not None and len(edit0.name) > 0

    # Non-named sections (no 20-byte ASCII header)
    layer0 = parse_section_response(_load_fixture(VERIFIED_DIR / "prog1_layer0_rx_0.syx"))
    assert layer0.is_ok
    assert layer0.name is None
    assert len(layer0.payload_8bit) > 300

    summary1 = parse_section_response(_load_fixture(VERIFIED_DIR / "prog1_summary_rx_0.syx"))
    assert summary1.is_ok
    assert summary1.name is None
    assert len(summary1.payload_8bit) > 1000

    u4121 = parse_section_response(_load_fixture(VERIFIED_DIR / "user4121_info_rx_0.syx"))
    assert u4121.is_ok
    assert u4121.object_id == 4121
    assert u4121.name is None

    # Empty slot (status = 0x24)
    empty4900 = parse_section_response(_load_fixture(VERIFIED_DIR / "scratch4900_info_rx_0.syx"))
    assert not empty4900.is_ok
    assert empty4900.is_not_found
    assert empty4900.status == PC4Status.NOT_FOUND
    assert empty4900.name is None
    assert empty4900.payload_8bit == b""

    # Active channel (cmd 0x33)
    ch = parse_get_channel_response(_load_fixture(VERIFIED_DIR / "get_channel_rx_0.syx"))
    assert ch == 8


def test_parse_global_tables_from_real_fixtures() -> None:
    t03 = parse_section_response(_load_fixture(FIXTURES_DIR / "c04_id1_t03_rx_0.syx"))
    assert t03.is_ok
    channels = parse_channel_program_table(t03.payload_8bit)
    assert len(channels) == 16
    by_ch = {ch: (pid, pan, vol) for ch, pid, pan, vol in channels}
    assert by_ch[0] == (595, 64, 127)
    assert by_ch[4] == (4121, 64, 127)
    assert by_ch[8] == (5, 64, 127)
    assert by_ch[10] == (4151, 64, 127)

    t02 = parse_section_response(_load_fixture(FIXTURES_DIR / "cmd04_prog2_rx_0.syx"))
    assert t02.is_ok
    cats = parse_factory_categories(t02.payload_8bit)
    assert cats == [1, 43, 84, 119, 256, 418, 483, 653, 723, 775, 811, 860, 974]


def test_dump_send_roundtrip_named_and_unnamed() -> None:
    payload = bytes(range(32))
    frame_named = build_dump_send(
        PC4SectionCommand.PROGRAM,
        4900,
        payload,
        mode_or_ch=PC4_MODE_ROM_USER,
        section=PC4ProgramSection.COMMON,
        flag=0x00,
        name="Warm Analog Pad",
    )
    assert frame_named[11] == 0x00
    # Synthesize synth RX response (status=0x01) from same payload for parser check
    rx_named = bytes([*frame_named[:11], int(PC4Status.OK), *frame_named[12:]])
    parsed = parse_section_response(rx_named)
    assert parsed.is_ok
    assert parsed.object_id == 4900
    assert parsed.name == "Warm Analog Pad"
    assert parsed.payload_8bit == payload

    frame_layer = build_dump_send(
        PC4SectionCommand.PROGRAM,
        4900,
        payload,
        mode_or_ch=0,
        section=PC4ProgramSection.VAST_LAYER,
        sub_idx=2,
        flag=0x11,
    )
    assert frame_layer[11] == 0x11
    rx_layer = bytes([*frame_layer[:11], int(PC4Status.OK), *frame_layer[12:]])
    parsed_l = parse_section_response(rx_layer)
    assert parsed_l.name is None
    assert parsed_l.mode_or_ch == 0
    assert parsed_l.sub_idx == 2
    assert parsed_l.payload_8bit == payload

    # Verified Dump_Send flags (0x01 WRITE_DATA, 0x03 WRITE_META) and FX_CHAIN BOX_0..BOX_15
    for good_flag in (0x01, 0x03):
        f = build_dump_send(
            PC4SectionCommand.FX_CHAIN,
            4900,
            payload,
            section=PC4FXChainSection.BOX_5,
            flag=good_flag,
        )
        assert f[9] == 0x15
        assert f[11] == good_flag

    # Unverified Dump_Send flags (e.g. 0x02, 0x20) are strictly rejected (C-01)
    for bad_flag in (0x02, 0x04, 0x20, 0x7F):
        with pytest.raises(ValueError, match="flag"):
            build_dump_send(
                PC4SectionCommand.PROGRAM,
                4900,
                b"",
                section=PC4ProgramSection.COMMON,
                flag=bad_flag,
            )


def test_object_manager_5a_encoding_and_decoding() -> None:
    open_f = build_open_object(PC4ObjectTypeId.PROGRAM, 4900)
    assert open_f == bytes.fromhex("F0 07 46 01 00 5A 20 00 17 01 24 26 F7")

    del_f = build_delete_object(PC4ObjectTypeId.PROGRAM, 4900)
    assert del_f == bytes.fromhex("F0 07 46 01 00 5A 07 00 17 01 24 26 F7")

    save_f = build_save_object(PC4ObjectTypeId.MULTI, 4901)
    assert save_f == bytes.fromhex("F0 07 46 01 00 5A 21 00 0A 01 25 26 F7")

    save_as_f = build_save_object_as(PC4ObjectTypeId.FX_CHAIN, 4902, "Lush Hall")
    parsed = parse_object_manager_response(
        bytes([*save_as_f[:5], int(PC4ObjectManagerCommand.RX), *save_as_f[6:]])
    )
    assert parsed.sub_op == PC4ObjectSubOp.SAVE_AS
    assert parsed.object_type == PC4ObjectTypeId.FX_CHAIN
    assert parsed.object_id == 4902
    assert parsed.payload == b"Lush Hall"


def test_nrpn_signed_offset14_and_cc_messages() -> None:
    assert encode_signed_offset14(0) == (0x40, 0x00)
    assert encode_signed_offset14(1) == (0x40, 0x01)
    assert encode_signed_offset14(-1) == (0x3F, 0x7F)
    assert encode_signed_offset14(-8192) == (0x00, 0x00)
    assert encode_signed_offset14(8191) == (0x7F, 0x7F)
    for v in (-8192, -100, -1, 0, 1, 64, 127, 4096, 8191):
        assert decode_signed_offset14(*encode_signed_offset14(v)) == v

    with pytest.raises(ValueError):
        encode_signed_offset14(8192)
    with pytest.raises(ValueError):
        encode_signed_offset14(-8193)

    # Matches verified Forte/PC4 system.mode sequence (space=0x0C, param_lo=0x0B, val=1 -> Program)
    addr = parse_nrpn_path("system.mode")
    msgs = build_nrpn_messages(
        0, addr.space, addr.sub_block, addr.page, addr.param_hi, addr.param_lo, 1
    )
    assert msgs == [
        bytes([0xB0, PC4NrpnCC.SPACE, 0x0C]),
        bytes([0xB0, PC4NrpnCC.SUB_BLOCK, 0x00]),
        bytes([0xB0, PC4NrpnCC.PAGE, 0x00]),
        bytes([0xB0, PC4NrpnCC.PARAM_HI, 0x00]),
        bytes([0xB0, PC4NrpnCC.PARAM_LO, 0x0B]),
        bytes([0xB0, PC4NrpnCC.VAL_MSB, 0x40]),
        bytes([0xB0, PC4NrpnCC.VAL_LSB, 0x01]),
    ]

    # Raw 4-part shorthand uses layer-1 as sub_block
    raw_addr = parse_nrpn_path("nrpn:0x02:0x01:0x00:0x10", layer=3)
    assert (raw_addr.space, raw_addr.sub_block, raw_addr.page, raw_addr.param_hi, raw_addr.param_lo) == (
        2,
        2,
        1,
        0,
        0x10,
    )

    ksa = build_ksa_messages(2, 0x03, 0, 1, 0, 5, 0x123456)
    assert len(ksa) == 9
    assert ksa[0] == bytes([0xB2, PC4NrpnCC.KSA_PREFIX, 0x03])


# ---------------------------------------------------------------------------
# PC4Adapter Tests with MockMidiTransport
# ---------------------------------------------------------------------------


def _make_mock_pc4() -> tuple[MockMidiTransport, PC4Adapter]:
    transport = MockMidiTransport()

    udi_reply = _load_fixture(FIXTURES_DIR / "udi_rx_0.syx")
    get_ch_reply = _load_fixture(VERIFIED_DIR / "get_channel_rx_0.syx")
    t02_reply = _load_fixture(FIXTURES_DIR / "cmd04_prog2_rx_0.syx")
    t03_reply = _load_fixture(FIXTURES_DIR / "c04_id1_t03_rx_0.syx")
    prog1_comm = _load_fixture(VERIFIED_DIR / "prog1_comm_rx_0.syx")
    prog1_sum = _load_fixture(VERIFIED_DIR / "prog1_summary_rx_0.syx")
    prog1_info = _load_fixture(VERIFIED_DIR / "prog1_info_rx_0.syx")
    prog1_l0 = _load_fixture(VERIFIED_DIR / "prog1_layer0_rx_0.syx")
    edit0_comm = _load_fixture(VERIFIED_DIR / "edit_ch0_comm_rx_0.syx")
    multi1_base = _load_fixture(VERIFIED_DIR / "multi1_base_rx_0.syx")
    multi1_sum = _load_fixture(VERIFIED_DIR / "multi1_summary_rx_0.syx")
    fx1_base = _load_fixture(VERIFIED_DIR / "fxchain1_rx_0.syx")
    u4121_info = _load_fixture(VERIFIED_DIR / "user4121_info_rx_0.syx")
    empty4900 = _load_fixture(VERIFIED_DIR / "scratch4900_info_rx_0.syx")

    u4121_comm = _make_mock_section_response(
        PC4SectionCommand.PROGRAM,
        4121,
        b"\x01\x02\x03\x04",
        mode_or_ch=PC4_MODE_ROM_USER,
        section=PC4ProgramSection.COMMON,
        status=PC4Status.OK,
        name="Funkensteinz'AHP",
    )
    u4151_comm = _make_mock_section_response(
        PC4SectionCommand.PROGRAM,
        4151,
        b"\x05\x06\x07\x08",
        mode_or_ch=PC4_MODE_ROM_USER,
        section=PC4ProgramSection.COMMON,
        status=PC4Status.OK,
        name="Hybrid Synbrass",
    )

    def responder(req: bytes) -> bytes | None:
        if req == bytes.fromhex("F0 7E 7F 06 01 F7"):
            return udi_reply
        if req == build_get_channel(0):
            return get_ch_reply
        if len(req) == 13 and req.startswith(b"\xf0\x07\x46\x01\x00"):
            cmd = req[5]
            oid = decode_u14_be(req[6], req[7])
            moc = req[8]
            sec = req[9]
            sub = req[10]
            if cmd == PC4SectionCommand.MASTER:
                if sec == PC4MasterSection.EDIT_CATEGORIES:
                    return t02_reply
                if sec == PC4MasterSection.CHANNEL_VOL_PAN_PROG:
                    return t03_reply
            if cmd == PC4SectionCommand.PROGRAM:
                if moc == 0 and sec == PC4ProgramSection.COMMON:
                    return edit0_comm
                if moc == PC4_MODE_ROM_USER:
                    if oid == 1 and sec == PC4ProgramSection.COMMON:
                        return prog1_comm
                    if oid == 1 and sec == PC4ProgramSection.SUMMARY:
                        return prog1_sum
                    if oid == 1 and sec == PC4ProgramSection.INFO:
                        return prog1_info
                    if oid == 1 and sec == PC4ProgramSection.VAST_LAYER and sub == 0:
                        return prog1_l0
                    if oid == 4121 and sec == PC4ProgramSection.COMMON:
                        return u4121_comm
                    if oid == 4121 and sec == PC4ProgramSection.INFO:
                        return u4121_info
                    if oid == 4151 and sec == PC4ProgramSection.COMMON:
                        return u4151_comm
                    return empty4900
            if cmd == PC4SectionCommand.MULTI and moc == PC4_MODE_ROM_USER:
                if oid == 1 and sec == PC4MultiSection.BASE:
                    return multi1_base
                if oid == 1 and sec == PC4MultiSection.SUMMARY:
                    return multi1_sum
                return bytes([0xF0, 0x07, 0x46, 0x01, 0x00, 0x0B, 0x00, 0x7F, 0x20, sec, sub, 0x24, 0xF7])
            if cmd == PC4SectionCommand.FX_CHAIN and moc == PC4_MODE_ROM_USER:
                if oid == 1 and sec == PC4FXChainSection.BASE_AND_BOXES:
                    return fx1_base
                return bytes([0xF0, 0x07, 0x46, 0x01, 0x00, 0x0D, 0x00, 0x7F, 0x20, sec, sub, 0x24, 0xF7])
        return None

    transport.add_responder(responder)
    guard = SafetyGuard(initial_occupied_ids={4121, 4151})
    adapter = PC4Adapter(transport, device_id=0, safety=guard)
    return transport, adapter


def test_adapter_identify_mode_channel_and_selection() -> None:
    transport, adapter = _make_mock_pc4()
    assert adapter.model_name == "pc4"

    udi = adapter.identify()
    assert udi.is_kurzweil
    assert udi.model_name == "PC4"
    assert udi.firmware_version == "4.46"

    assert adapter.get_active_channel() == 8
    adapter.set_channel(2)
    assert transport.sent_messages[-1] == build_set_channel(2)

    adapter.set_mode("multi")
    assert adapter.get_mode() == "multi"
    assert transport.sent_messages[-1] == build_mode_multi()
    adapter.set_mode("program")
    assert adapter.get_mode() == "program"
    assert transport.sent_messages[-1] == build_mode_program()

    transport.clear_history()
    adapter.select_program(4121, channel=4)
    assert transport.sent_messages == [bytes([0xB4, 32, 32]), bytes([0xC4, 25])]

    transport.clear_history()
    adapter.select_program(4121, channel=4, use_native_sysex=True)
    assert transport.sent_messages == [build_select_program(4, 4121)]

    transport.clear_history()
    adapter.select_multi(4096)
    assert transport.sent_messages == [build_select_multi(4096)]


def test_adapter_reads_global_program_multi_fx_edit_and_directory() -> None:
    _, adapter = _make_mock_pc4()

    ch_states = adapter.read_channel_states()
    assert len(ch_states) == 16
    assert ch_states[0].program_id == 595
    assert ch_states[4].program_id == 4121

    cats = adapter.read_factory_categories()
    assert cats[0] == 1 and cats[-1] == 974

    prog = adapter.read_program(1, include_summary=True, include_info=True, layer_indices=(0,))
    assert prog.name == "Dyn 9ft Grand"
    assert len(prog.summary) > 1000
    assert len(prog.info) > 500
    assert 0 in prog.vast_layers

    with pytest.raises(KeyError):
        adapter.read_program(4900)

    multi = adapter.read_multi(1, include_fx=False, include_summary=True)
    assert multi.name == "Piano/AC Bass"
    assert len(multi.summary) > 10

    fx = adapter.read_fx_chain(1, include_vp=False)
    assert fx.name == "Little Booth"

    edit = adapter.read_edit_buffer(channel=0)
    assert edit.channel == 0
    assert len(edit.name) > 0

    assert adapter.is_slot_empty("program", 4900) is True
    assert adapter.is_slot_empty("program", 4121) is False

    occupied = adapter.snapshot_occupied_user_slots("program", id_start=4120, id_end=4152)
    assert occupied == {4121, 4151}
    assert 4121 in adapter.safety.occupied_ids
    assert 4151 in adapter.safety.occupied_ids


def test_adapter_edit_buffer_nrpn_and_cc() -> None:
    transport, adapter = _make_mock_pc4()
    transport.clear_history()

    adapter.set_edit_param("nrpn:2:0:1:0:16", 64, channel=1)
    assert len(transport.sent_messages) == 7
    assert transport.sent_messages[0] == bytes([0xB1, 110, 2])
    assert transport.sent_messages[-2] == bytes([0xB1, 118, 0x40])
    assert transport.sent_messages[-1] == bytes([0xB1, 119, 0x40])
    assert adapter.get_edit_param("nrpn:2:0:1:0:16", channel=1) == 64

    transport.clear_history()
    adapter.send_cc(3, 74, 100)
    assert transport.sent_messages == [bytes([0xB3, 74, 100])]

    transport.clear_history()
    adapter.send_fxbox_control(PC4ControlCommand.FXBOX_BYPASS, 0, 1, 0)
    assert transport.sent_messages == [bytes.fromhex("F0 07 46 01 00 25 00 01 00 F7")]


def test_adapter_safety_guard_blocks_factory_occupied_and_oob_channel() -> None:
    transport, adapter = _make_mock_pc4()
    transport.clear_history()

    # Factory IDs (< 4096) are unconditionally blocked on write, save, and delete
    with pytest.raises(FactoryOverwriteError):
        adapter.write_object("program", 1, b"\x00\x01")
    with pytest.raises(FactoryOverwriteError):
        adapter.save_object_as("program", 4095, "Illegal")
    with pytest.raises(FactoryOverwriteError):
        adapter.delete_object("program", 1)

    # Pre-existing occupied User IDs (4121, 4151) are blocked unless explicitly overridden
    with pytest.raises(OccupiedSlotError):
        adapter.write_object("program", 4121, b"\x00\x01")
    with pytest.raises(OccupiedSlotError):
        adapter.save_object_as("program", 4151, "Overwrite")
    with pytest.raises(OccupiedSlotError):
        adapter.delete_object("program", 4121)

    # Out-of-bounds channel (ch=16) is blocked everywhere (prevents PC4 OS 4.46 SysEx stall!)
    with pytest.raises(OutOfBoundsError):
        adapter.read_object_section(PC4SectionCommand.VAST_ALG, 0, 0, mode_or_ch=16)
    with pytest.raises(OutOfBoundsError):
        adapter.read_edit_buffer(channel=16)
    with pytest.raises(OutOfBoundsError):
        adapter.set_edit_param("system.mode", 1, channel=16)
    with pytest.raises(OutOfBoundsError):
        adapter.send_cc(16, 7, 100)
    with pytest.raises(OutOfBoundsError):
        adapter.select_program(1, channel=16)

    # Zero bytes transmitted on any blocked operation
    assert transport.sent_messages == []

    # Scratch slot session allocates 4900, permits write/save, and auto-deletes in finally!
    with adapter.safety.scratch_slot_session(
        delete_fn=lambda sid: adapter.delete_object("program", sid),
    ) as slot_id:
        assert slot_id == 4900
        adapter.save_object_as("program", slot_id, "Scratch Test")
        assert transport.sent_messages[-1] == build_save_object_as(
            PC4ObjectTypeId.PROGRAM, 4900, "Scratch Test"
        )

    assert transport.sent_messages[-1] == build_delete_object(PC4ObjectTypeId.PROGRAM, 4900)
    assert 4900 not in adapter.safety.occupied_ids

    # Explicit override works when user explicitly passes allow_overwrite_id / allow_delete_id
    transport.clear_history()
    adapter.save_object_as("program", 4121, "Approved", allow_overwrite_id=4121)
    assert len(transport.sent_messages) == 1
    adapter.delete_object("program", 4121, allow_delete_id=4121)
    assert len(transport.sent_messages) == 2


def test_verifier_regressions_write_commit_bools_omni_and_rejected() -> None:
    transport, adapter = _make_mock_pc4()
    transport.clear_history()

    # 1. WRITE_COMMIT (section=0x11) with mode_or_ch=0 MUST still trigger SafetyGuard!
    with pytest.raises(FactoryOverwriteError):
        adapter.write_object_section(
            PC4SectionCommand.PROGRAM,
            1,
            PC4ProgramSection.WRITE_COMMIT,
            b"\x01\x02",
            mode_or_ch=0,
        )
    with pytest.raises(OccupiedSlotError):
        adapter.write_object_section(
            PC4SectionCommand.PROGRAM,
            4121,
            PC4ProgramSection.WRITE_COMMIT,
            b"\x01\x02",
            mode_or_ch=0,
        )

    # 2. Bool values rejected across opcodes and adapter methods
    with pytest.raises(ValueError):
        build_dump_request(True, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_dump_send(PC4SectionCommand.PROGRAM, 4900, b"\x00", section=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_dump_send(PC4SectionCommand.MASTER, 0, b"\x00", mode_or_ch=0, section=6)
    with pytest.raises(ValueError):
        parse_nrpn_path("nrpn:2:1:0:16", layer=True)  # type: ignore[arg-type]
    with pytest.raises(OutOfBoundsError):
        adapter.write_object_section(True, 4900, 0, b"\x00")  # type: ignore[arg-type]
    with pytest.raises(OutOfBoundsError):
        adapter.read_object_section(PC4SectionCommand.PROGRAM, 1, True)  # type: ignore[arg-type]
    with pytest.raises(OutOfBoundsError):
        adapter.read_global_table(True)  # type: ignore[arg-type]
    assert transport.sent_messages == []

    # 3. Omni device_id=0x7F accepts replies sent with hardware device_id=0x00
    omni_transport = MockMidiTransport()
    get_ch_reply = _load_fixture(VERIFIED_DIR / "get_channel_rx_0.syx")
    prog1_comm = _load_fixture(VERIFIED_DIR / "prog1_comm_rx_0.syx")

    def omni_responder(req: bytes) -> bytes | None:
        if req == build_get_channel(PC4_OMNI_DEVICE_ID):
            return get_ch_reply  # reply has dev_id=0x00!
        if len(req) == 13 and req[4] == PC4_OMNI_DEVICE_ID and req[5] == PC4SectionCommand.PROGRAM:
            return prog1_comm  # reply has dev_id=0x00!
        return None

    omni_transport.add_responder(omni_responder)
    omni_adapter = PC4Adapter(omni_transport, device_id=PC4_OMNI_DEVICE_ID)
    assert omni_adapter.get_active_channel(timeout_s=0.5) == 8
    assert omni_adapter.read_program(1, include_summary=False, timeout_s=0.5).name == "Dyn 9ft Grand"
    # Verify explicit timeout_s=0.0 is passed through (not replaced by default_timeout_s=1.5)
    with pytest.raises(SysExResponderTimeoutError, match=r"0\.00s"):
        omni_adapter.get_active_channel(timeout_s=0.0)

    # 4. status=0x20 (REJECTED) raises SysExError in read_program and is_slot_empty
    rej_transport = MockMidiTransport()
    rejected_frame = bytes.fromhex("F0 07 46 01 00 02 00 01 20 00 00 20 F7")
    rej_transport.add_responder(lambda _req: rejected_frame)
    rej_adapter = PC4Adapter(rej_transport)
    with pytest.raises(SysExError, match="0x20"):
        rej_adapter.read_program(1)
    with pytest.raises(SysExError, match="0x20"):
        rej_adapter.is_slot_empty("program", 4900)


def test_flag_0x11_safety_guard_and_commit_edit_buffer_program() -> None:
    transport, adapter = _make_mock_pc4()
    transport.clear_history()

    # flag=0x11 (Write_Prog_Obj commit) with mode_or_ch=0 MUST be gated by SafetyGuard!
    with pytest.raises(FactoryOverwriteError):
        adapter.write_object_section(
            PC4SectionCommand.PROGRAM,
            1,
            PC4ProgramSection.COMMON,
            b"",
            mode_or_ch=0,
            flag=0x11,
            name="Illegal",
        )
    with pytest.raises(FactoryOverwriteError):
        adapter.write_object_section(
            PC4SectionCommand.PROGRAM,
            4095,
            PC4ProgramSection.COMMON,
            b"",
            mode_or_ch=0,
            flag=0x11,
            name="Illegal",
        )
    with pytest.raises(OccupiedSlotError):
        adapter.write_object_section(
            PC4SectionCommand.PROGRAM,
            4121,
            PC4ProgramSection.COMMON,
            b"",
            mode_or_ch=0,
            flag=0x11,
            name="Overwrite",
        )

    # commit_edit_buffer_program enforces Factory, occupied User, and channel bounds
    with pytest.raises(FactoryOverwriteError):
        adapter.commit_edit_buffer_program(1, "Illegal", channel=0)
    with pytest.raises(OccupiedSlotError):
        adapter.commit_edit_buffer_program(4121, "Overwrite", channel=8)
    with pytest.raises(OutOfBoundsError):
        adapter.commit_edit_buffer_program(4900, "BadCh", channel=16)
    with pytest.raises(OutOfBoundsError):
        adapter.commit_edit_buffer_program(4900, "BoolCh", channel=True)  # type: ignore[arg-type]
    assert transport.sent_messages == []

    # Probe empty scratch slot 4900 first, then verify exact 33-byte Write_Prog_Obj commit frame
    assert adapter.is_slot_empty("program", 4900) is True
    transport.clear_history()
    adapter.commit_edit_buffer_program(4900, "AI_TEST_TMP", channel=8)
    expected_name = b"AI_TEST_TMP".ljust(20, b"\x00")
    expected_frame = (
        bytes.fromhex("F0 07 46 01 00 02 26 24 08 00 00 11") + expected_name + b"\xf7"
    )
    assert len(expected_frame) == 33
    assert transport.sent_messages == [expected_frame]
    assert 4900 in adapter.safety.occupied_ids

    # Second commit to now-occupied 4900 is blocked without explicit allow_overwrite_id
    with pytest.raises(OccupiedSlotError):
        adapter.commit_edit_buffer_program(4900, "AI_TEST_2", channel=8)

    # Explicit override works for occupied slot
    transport.clear_history()
    adapter.commit_edit_buffer_program(4121, "Approved", channel=4, allow_overwrite_id=4121)
    assert len(transport.sent_messages) == 1
    assert transport.sent_messages[0][:12] == bytes.fromhex("F0 07 46 01 00 02 20 19 04 00 00 11")


def test_adapter_send_dx7_sysex_validation() -> None:
    transport, adapter = _make_mock_pc4()
    voice = FmPatch.init_sine(name="E.PIANO 1")
    vced = encode_vced(voice)
    vmem = encode_vmem([voice])

    transport.clear_history()
    assert adapter.send_dx7_sysex(vced) == "vced"
    assert transport.sent_messages == [vced]

    # H-06: 4104-byte VMEM bulk banks are rejected unless allow_bulk_vmem=True
    with pytest.raises(SafetyViolationError, match="allow_bulk_vmem"):
        adapter.send_dx7_sysex(vmem)
    assert transport.sent_messages == [vced]

    assert adapter.send_dx7_sysex(vmem, allow_bulk_vmem=True) == "vmem"
    assert transport.sent_messages == [vced, vmem]

    with pytest.raises(ValueError, match="163B"):
        adapter.send_dx7_sysex(b"\xf0\x43\x00\x00\xf7")
    with pytest.raises(ValueError, match="Yamaha manufacturer ID"):
        bad = bytearray(vced)
        bad[1] = 0x07
        adapter.send_dx7_sysex(bytes(bad))


def test_security_c01_opcode_allowlists_and_master_write_ban() -> None:
    """C-01: Prevent cmd=0x5A DELETE smuggling, MASTER global flash writes, and unverified opcodes."""
    transport, adapter = _make_mock_pc4()
    transport.clear_history()

    # Exact C-01 attack: smuggle 0x5A 0x07 Factory Multi DELETE through write_object_section
    with pytest.raises(OutOfBoundsError):
        adapter.write_object_section(
            0x5A,
            0x07 << 7,
            0x01,
            b"",
            sub_idx=0x01,
            mode_or_ch=0x0A,
            flag=0x00,
        )

    # Master global settings (cmd 0x04) are read-only; write_object_section refuses with SafetyViolationError
    with pytest.raises(SafetyViolationError, match="Master/Global"):
        adapter.write_object_section(
            PC4SectionCommand.MASTER,
            0,
            PC4MasterSection.MIDI,
            b"\x00\x01",
            mode_or_ch=0,
        )

    # Unverified section commands and unverified section numbers rejected in opcodes and adapter
    with pytest.raises(ValueError, match="Unverified PC4 section command"):
        build_dump_request(0x5A, 1)
    with pytest.raises(ValueError, match="Unverified PC4 section command"):
        build_dump_send(0x5A, 4900, b"")
    with pytest.raises(OutOfBoundsError):
        adapter.read_object_section(0x5A, 1, 0)
    with pytest.raises(ValueError, match="Unverified section"):
        build_dump_request(PC4SectionCommand.PROGRAM, 1, section=0x08)
    with pytest.raises(ValueError, match="Unverified section"):
        build_dump_send(PC4SectionCommand.FX_CHAIN, 4900, b"", section=0x02)
    with pytest.raises(OutOfBoundsError):
        adapter.read_object_section(PC4SectionCommand.PROGRAM, 1, 0x08)
    with pytest.raises(OutOfBoundsError):
        adapter.write_object_section(PC4SectionCommand.PROGRAM, 4900, 0x08, b"")
    with pytest.raises(OutOfBoundsError):
        adapter.write_object_section(
            PC4SectionCommand.PROGRAM, 4900, PC4ProgramSection.COMMON, b"", flag=0x02
        )

    # FX-box commands restricted strictly to the 7 verified FXBOX_* opcodes
    for bad_fx_cmd in (
        PC4ControlCommand.SELECT_PROGRAM,
        PC4ControlCommand.MODE_MULTI,
        PC4ControlCommand.SET_CHANNEL,
        0x5A,
    ):
        with pytest.raises(ValueError, match="FX box"):
            build_fxbox_command(bad_fx_cmd, 0, 0)  # type: ignore[arg-type]
        with pytest.raises(OutOfBoundsError):
            adapter.send_fxbox_control(bad_fx_cmd, 0, 0)  # type: ignore[arg-type]

    assert transport.sent_messages == []

    # All 7 verified FXBOX opcodes succeed
    for good_fx_cmd in VERIFIED_FXBOX_COMMANDS:
        adapter.send_fxbox_control(good_fx_cmd, 0, 1)
    assert len(transport.sent_messages) == 7


def test_security_h02_fail_closed_auto_probe_and_cross_type_isolation() -> None:
    """H-02: Fresh SafetyGuard fails closed via auto-probe; Multi checks cannot unprotect Program."""
    transport, adapter = _make_mock_pc4()
    # Replace safety with a FRESH empty SafetyGuard (nothing pre-populated!)
    fresh_adapter = PC4Adapter(transport, device_id=0, safety=SafetyGuard())
    transport.clear_history()

    # Every flash write/save/delete on occupied Program 4121 auto-probes and refuses!
    for op in (
        lambda: fresh_adapter.save_object_as("program", 4121, "Clobber"),
        lambda: fresh_adapter.save_object("program", 4121),
        lambda: fresh_adapter.write_object("program", 4121, b"\x01\x02"),
        lambda: fresh_adapter.commit_edit_buffer_program(4121, "Clobber", channel=0),
        lambda: fresh_adapter.delete_object("program", 4121),
    ):
        with pytest.raises(OccupiedSlotError):
            op()

    # Only read probe (cmd=0x02, mode=0x20, len=13) was ever sent — zero 0x5A or Dump_Send frames!
    assert len(transport.sent_messages) == 1
    assert transport.sent_messages[0][5] == int(PC4SectionCommand.PROGRAM)
    assert len(transport.sent_messages[0]) == 13

    # Cross-type isolation: probing empty Multi 4121 must NOT unprotect occupied Program 4121!
    assert fresh_adapter.is_slot_empty("multi", 4121) is True
    assert fresh_adapter.safety.is_verified_empty(4121, object_type="multi") is True
    assert fresh_adapter.safety.is_occupied(4121, object_type="program") is True
    with pytest.raises(OccupiedSlotError):
        fresh_adapter.save_object_as("program", 4121, "CrossTypeAttack")

    # Unprobeable types (keymap/song) fail closed unless explicit allow_overwrite_id / allow_delete_id
    transport.clear_history()
    with pytest.raises(OccupiedSlotError):
        fresh_adapter.save_object_as("keymap", 4900, "Keymap")
    with pytest.raises(OccupiedSlotError):
        fresh_adapter.delete_object("song", 4900)
    assert transport.sent_messages == []

    # Explicit override permits unprobeable User slot (while Factory IDs still refuse)
    with pytest.raises(FactoryOverwriteError):
        fresh_adapter.save_object_as("keymap", 100, "Factory", allow_overwrite_id=100)
    fresh_adapter.save_object_as("keymap", 4900, "Approved", allow_overwrite_id=4900)
    assert len(transport.sent_messages) == 1


def test_security_h04_list_objects_max_scan_and_m05_flash_commit_nrpn() -> None:
    """H-04: list_objects enforces max_scan cap; M-05: vast.alg.save removed from volatile aliases."""
    transport, adapter = _make_mock_pc4()
    transport.clear_history()

    # H-04: Unbounded 0..16383 scan rejected before transmitting a single SysEx frame
    with pytest.raises(ValueError, match="max_scan"):
        adapter.list_objects("program", id_start=0, id_end=16383)
    with pytest.raises(ValueError, match="max_scan"):
        adapter.list_objects("program", id_start=4096, id_end=4608)  # 513 > 512
    assert transport.sent_messages == []

    # M-05: vast.alg.save is NOT in volatile NAMED_NRPN_ALIASES and rejected by default
    assert "vast.alg.save" not in NAMED_NRPN_ALIASES
    assert "vast.alg.save" in FLASH_COMMIT_NRPN_ALIASES
    with pytest.raises(ValueError, match="Unsupported PC4 NRPN"):
        parse_nrpn_path("vast.alg.save")
    with pytest.raises(ValueError, match="Unsupported PC4 NRPN"):
        adapter.set_edit_param("vast.alg.save", 1)
    assert transport.sent_messages == []

    # Explicit opt-in still resolves FLASH_COMMIT_NRPN_ALIASES
    save_addr = parse_nrpn_path("vast.alg.save", allow_flash_commit=True)
    assert (save_addr.space, save_addr.param_lo) == (0x0B, 0x07)


def test_find_first_empty_user_slot_and_verify_saved_object() -> None:
    """find_first_empty_user_slot uses O(log N) probes and save_program_to_user_slot verifies readback."""
    from kurzweil_control.midi.transport import MockMidiTransport, SysExError
    from kurzweil_control.protocol.bitstream import build_pc4_frame
    from kurzweil_control.protocol.pc4_opcodes import (
        PC4_SYSEX_PREFIX,
        PC4ControlCommand,
        decode_u14_be,
        encode_ascii_name,
        encode_u14_be,
    )

    occupied = set(range(4096, 4259))  # 163 contiguous occupied User slots (4096..4258)
    persisted: dict[int, str] = {pid: f"User_{pid}" for pid in occupied}
    persist_writes = True

    transport = MockMidiTransport()

    def _responder(raw: bytes) -> bytes | None:
        if not raw.startswith(PC4_SYSEX_PREFIX) or len(raw) < 7:
            return None
        cmd = raw[5]
        if cmd == int(PC4ControlCommand.GET_CHANNEL):
            return build_pc4_frame(0, cmd, bytes([0, 0, 0, 0, 0, 8]))
        if cmd == int(PC4SectionCommand.PROGRAM):
            oid = decode_u14_be(raw[6], raw[7])
            if len(raw) == 13:
                hi, lo = encode_u14_be(oid)
                if oid in persisted:
                    body = bytes([hi, lo, raw[8], raw[9], raw[10], int(PC4Status.OK)]) + encode_ascii_name(persisted[oid])
                else:
                    body = bytes([hi, lo, raw[8], raw[9], raw[10], int(PC4Status.NOT_FOUND)])
                return build_pc4_frame(0, cmd, body)
            if len(raw) >= 33 and raw[11] == int(PC4ProgramSection.WRITE_COMMIT) and persist_writes:
                persisted[oid] = raw[12:32].decode("ascii", errors="ignore").rstrip("\x00 ")
        return None

    transport.add_responder(_responder)
    adapter = PC4Adapter(transport)

    # 1. Exponential + binary empty-slot search finds 4259 in far fewer than 164 probes!
    transport.clear_history()
    slot = adapter.find_first_empty_user_slot("program")
    assert slot == 4259
    assert len(transport.sent_messages) < 25

    # 2. save_program_to_user_slot auto-detects active channel 8, commits, verifies, and selects
    saved_slot, verified_name, eff_ch = adapter.save_program_to_user_slot(None, "A LOBA FM EP", settle_s=0.0)
    assert saved_slot == 4259
    assert verified_name == "A LOBA FM EP"
    assert eff_ch == 8

    # 3. verify_saved_object raises SysExError when synth fails to persist (0x24 NOT_FOUND)
    persist_writes = False
    with pytest.raises(SysExError, match="Save verification failed"):
        adapter.save_program_to_user_slot(4260, "LOST PATCH", settle_s=0.0)


def test_find_next_semantics_on_empty_slots_when_higher_slot_exists() -> None:
    """PC4 OS 4.46 Dump_Request returns the next existing object_id > req when req is empty."""
    from kurzweil_control.midi.transport import MockMidiTransport
    from kurzweil_control.protocol.bitstream import build_pc4_frame
    from kurzweil_control.protocol.pc4_opcodes import (
        PC4_SYSEX_PREFIX,
        decode_u14_be,
        encode_ascii_name,
        encode_u14_be,
    )

    # 4096..4258 occupied, 4259..4899 EMPTY, 4900 occupied ("SCRATCH TEST")
    persisted: dict[int, str] = {pid: f"User_{pid}" for pid in range(4096, 4259)}
    persisted[4900] = "SCRATCH TEST"
    sorted_ids = sorted(persisted)

    transport = MockMidiTransport()

    def _find_next_responder(raw: bytes) -> bytes | None:
        if not raw.startswith(PC4_SYSEX_PREFIX) or len(raw) != 13:
            return None
        cmd = raw[5]
        if cmd != int(PC4SectionCommand.PROGRAM):
            return None
        req_id = decode_u14_be(raw[6], raw[7])
        nxt = next((i for i in sorted_ids if i >= req_id), None)
        if nxt is None:
            hi, lo = encode_u14_be(127)
            body = bytes([hi, lo, raw[8], raw[9], raw[10], int(PC4Status.NOT_FOUND)])
        else:
            hi, lo = encode_u14_be(nxt)
            body = bytes([hi, lo, raw[8], raw[9], raw[10], int(PC4Status.OK)]) + encode_ascii_name(persisted[nxt])
        return build_pc4_frame(0, cmd, body)

    transport.add_responder(_find_next_responder)
    adapter = PC4Adapter(transport)

    # Probing empty 4259 returns FindNext 4900 -> MUST be recognized as empty!
    assert adapter.is_slot_empty("program", 4259) is True
    assert adapter.is_slot_empty("program", 4900) is False
    with pytest.raises(KeyError, match="4259"):
        adapter.read_program(4259, include_summary=False)

    # find_first_empty_user_slot finds 4259 cleanly even though 4900 exists!
    assert adapter.find_first_empty_user_slot("program") == 4259

    # list_objects skips empty gap 4259..4899 in a single jump!
    transport.clear_history()
    found = adapter.list_objects("program", user_only=True, id_start=4257, id_end=4905, max_scan=700)
    assert [o.object_id for o in found] == [4257, 4258, 4900]
    assert len(transport.sent_messages) <= 10


# ---------------------------------------------------------------------------
# Opt-in Live Hardware Integration Tests (Strictly Read-Only!)
# ---------------------------------------------------------------------------


@pytest.mark.hardware
def test_hardware_pc4_readonly_discovery() -> None:
    """Verify live read-only communication against a USB-connected Kurzweil PC4."""
    with RtMidiTransport("PC4") as transport:
        adapter = PC4Adapter(transport)
        udi = adapter.identify()
        assert udi.is_kurzweil
        assert udi.model_name == "PC4"

        active_ch = adapter.get_active_channel()
        assert 0 <= active_ch <= 15

        prog1 = adapter.read_program(1, include_summary=True)
        assert prog1.name == "Dyn 9ft Grand"
        assert len(prog1.common) > 0

        multi1 = adapter.read_multi(1, include_fx=False)
        assert multi1.name.startswith("Piano/AC Bass")

        fx1 = adapter.read_fx_chain(1, include_vp=False)
        assert fx1.name.startswith("Little Booth")

        edit = adapter.read_edit_buffer(channel=active_ch)
        assert len(edit.name) > 0

        cats = adapter.read_factory_categories()
        assert len(cats) == 13 and cats[0] == 1

        assert adapter.is_slot_empty("program", 4900) is True
