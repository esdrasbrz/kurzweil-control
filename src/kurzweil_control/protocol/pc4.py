"""Verified Kurzweil PC4 protocol adapter (PC4Adapter(KurzweilAdapter))."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from kurzweil_control.midi.transport import MidiTransport, SysExError, validate_sysex_frame
from kurzweil_control.protocol.base import (
    ChannelState,
    KurzweilAdapter,
    ObjectSummary,
    ObjectType,
    SynthMode,
)
from kurzweil_control.protocol.dx7_fm import (
    DX7_MANUFACTURER_ID,
    VCED_TOTAL_SIZE,
    VMEM_TOTAL_SIZE,
    decode_dx7_syx,
)
from kurzweil_control.protocol.pc4_opcodes import (
    PC4_MODE_ROM_USER,
    PC4_OMNI_DEVICE_ID,
    PC4_SYSEX_PREFIX,
    VERIFIED_DUMP_SEND_FLAGS,
    VERIFIED_FXBOX_COMMANDS,
    VERIFIED_SECTION_COMMANDS,
    VERIFIED_SECTIONS_BY_CMD,
    PC4ControlCommand,
    PC4FXChainSection,
    PC4MasterSection,
    PC4MultiSection,
    PC4NrpnAddress,
    PC4ObjectTypeId,
    PC4ProgramSection,
    PC4SectionCommand,
    PC4SectionResponse,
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
    parse_channel_program_table,
    parse_factory_categories,
    parse_get_channel_response,
    parse_nrpn_path,
    parse_section_response,
)
from kurzweil_control.protocol.safety import (
    FactoryOverwriteError,
    OutOfBoundsError,
    SafetyGuard,
    SafetyViolationError,
)

_OBJECT_TYPE_TO_SECTION_CMD: dict[ObjectType, tuple[PC4SectionCommand, int]] = {
    "program": (PC4SectionCommand.PROGRAM, int(PC4ProgramSection.COMMON)),
    "multi": (PC4SectionCommand.MULTI, int(PC4MultiSection.BASE)),
    "fx_chain": (PC4SectionCommand.FX_CHAIN, int(PC4FXChainSection.BASE_AND_BOXES)),
}

_OBJECT_TYPE_TO_WRITE_SECTION: dict[ObjectType, tuple[PC4SectionCommand, int]] = {
    "program": (PC4SectionCommand.PROGRAM, int(PC4ProgramSection.WRITE_COMMIT)),
    "multi": (PC4SectionCommand.MULTI, int(PC4MultiSection.WRITE_COMMIT)),
    "fx_chain": (PC4SectionCommand.FX_CHAIN, int(PC4FXChainSection.WRITE_COMMIT)),
}

_OBJECT_TYPE_TO_PC4_ID: dict[ObjectType, PC4ObjectTypeId] = {
    "program": PC4ObjectTypeId.PROGRAM,
    "multi": PC4ObjectTypeId.MULTI,
    "fx_chain": PC4ObjectTypeId.FX_CHAIN,
    "keymap": PC4ObjectTypeId.KEYMAP,
    "song": PC4ObjectTypeId.SONG,
}

_SECTION_CMD_TO_OBJECT_TYPE: dict[int, str] = {
    int(PC4SectionCommand.PROGRAM): "program",
    int(PC4SectionCommand.MULTI): "multi",
    int(PC4SectionCommand.FX_CHAIN): "fx_chain",
    int(PC4SectionCommand.VAST_ALG): "vast_alg",
    int(PC4SectionCommand.FX_PRESET): "fx_preset",
}


@dataclass(frozen=True)
class PC4ProgramDump:
    """Read-only snapshot of a Kurzweil PC4 Program object."""

    program_id: int
    name: str
    common: bytes
    summary: bytes = b""
    info: bytes = b""
    vast_layers: dict[int, bytes] = field(default_factory=dict)
    fm_layers: dict[int, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class PC4MultiDump:
    """Read-only snapshot of a Kurzweil PC4 Multi / Setup object."""

    multi_id: int
    name: str
    base: bytes
    fx: bytes = b""
    summary: bytes = b""
    zones: dict[int, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class PC4FXChainDump:
    """Read-only snapshot of a Kurzweil PC4 FX Chain object."""

    chain_id: int
    name: str
    base_and_boxes: bytes
    virtual_params: bytes = b""


@dataclass(frozen=True)
class PC4EditBufferDump:
    """Read-only snapshot of the active PC4 Program Edit Buffer on a MIDI channel."""

    channel: int
    program_id: int
    name: str
    common: bytes
    summary: bytes = b""


class PC4Adapter(KurzweilAdapter):
    """Kurzweil PC4 protocol adapter (F0 07 46 01 SysEx + CC 110-119 live Edit Buffer NRPN)."""

    def __init__(
        self,
        transport: MidiTransport,
        *,
        device_id: int = 0,
        safety: SafetyGuard | None = None,
        default_timeout_s: float = 1.5,
    ) -> None:
        super().__init__(transport, device_id=device_id, safety=safety)
        self._default_timeout_s = default_timeout_s
        self._current_mode: SynthMode = "program"
        self._edit_param_cache: dict[tuple[int, str, int], Any] = {}

    @property
    def model_name(self) -> str:
        return "pc4"

    # ------------------------------------------------------------------
    # Mode, Channel & Program/Multi Selection
    # ------------------------------------------------------------------

    def get_mode(self) -> SynthMode:
        """Return the last tracked synthesizer mode ('program' or 'multi')."""
        return self._current_mode

    def set_mode(self, mode: SynthMode) -> None:
        """Switch PC4 between Program Mode (0x30) and Multi Mode (0x31)."""
        if mode == "program":
            self._transport.send_sysex(build_mode_program(self._device_id))
            self._current_mode = "program"
        elif mode == "multi":
            self._transport.send_sysex(build_mode_multi(self._device_id))
            self._current_mode = "multi"
        else:
            raise ValueError(f"Unsupported synth mode: {mode!r} (expected 'program' or 'multi')")

    def get_active_channel(self, *, timeout_s: float | None = None) -> int:
        """Query the active front-panel MIDI channel (0..15) via cmd 0x33."""
        req = build_get_channel(self._device_id)
        effective_timeout = self._default_timeout_s if timeout_s is None else timeout_s
        replies = self._transport.transact_sysex(
            req,
            timeout_s=effective_timeout,
            predicate=lambda m: (
                len(m) == 13
                and m.startswith(PC4_SYSEX_PREFIX)
                and (self._device_id == PC4_OMNI_DEVICE_ID or m[4] == self._device_id)
                and m[5] == int(PC4ControlCommand.GET_CHANNEL)
            ),
        )
        ch = parse_get_channel_response(replies[0])
        return self._safety.validate_channel(ch)

    def set_channel(self, channel: int) -> None:
        """Set the active MIDI channel (0..15) via cmd 0x40."""
        ch = self._safety.validate_channel(channel)
        self._transport.send_sysex(build_set_channel(ch, self._device_id))

    def select_program(
        self,
        program_id: int,
        *,
        channel: int = 0,
        use_native_sysex: bool = False,
    ) -> None:
        """Select a Program by ID on a MIDI channel (0..15).

        By default transmits Bank Select LSB (CC 32 = id // 128) followed by Program Change
        (id % 128). Pass use_native_sysex=True to also transmit PC4 native cmd 0x20.
        """
        ch = self._safety.validate_channel(channel)
        pid = self._safety.validate_object_id(program_id)
        bank = (pid >> 7) & 0x7F
        prog = pid & 0x7F
        if use_native_sysex:
            self._transport.send_sysex(build_select_program(ch, pid, self._device_id))
        else:
            self._transport.send(bytes([0xB0 | ch, 32, bank]))
            self._transport.send(bytes([0xC0 | ch, prog]))

    def select_multi(self, multi_id: int, *, channel: int | None = None) -> None:
        """Select a Multi by ID via native cmd 0x11 (and optional Bank Select + PC on channel)."""
        mid = self._safety.validate_object_id(multi_id)
        self._transport.send_sysex(build_select_multi(mid, self._device_id))
        if channel is not None:
            ch = self._safety.validate_channel(channel)
            bank = (mid >> 7) & 0x7F
            prog = mid & 0x7F
            self._transport.send(bytes([0xB0 | ch, 32, bank]))
            self._transport.send(bytes([0xC0 | ch, prog]))

    # ------------------------------------------------------------------
    # Global / Master Tables (cmd 0x04)
    # ------------------------------------------------------------------

    def read_global_table(
        self,
        table_id: int | PC4MasterSection,
        *,
        timeout_s: float | None = None,
    ) -> bytes:
        """Read one of the 6 verified Master/Global tables (0x00..0x05) via cmd 0x04."""
        if isinstance(table_id, bool) or not isinstance(table_id, int):
            raise OutOfBoundsError(f"PC4 Master table_id must be an int in 0..5, got {table_id!r}")
        tid = int(table_id)
        if not 0 <= tid <= 5:
            raise OutOfBoundsError(f"PC4 Master table_id must be in 0..5, got {tid}")
        resp = self.read_object_section(
            PC4SectionCommand.MASTER,
            0,
            tid,
            sub_idx=0,
            mode_or_ch=0,
            timeout_s=timeout_s,
        )
        if not resp.is_ok:
            raise SysExError(f"PC4 Master table {tid} read failed (status=0x{resp.status:02X})")
        return resp.payload_8bit

    def read_channel_program_table(self, *, timeout_s: float | None = None) -> list[ChannelState]:
        """Read live 16-channel Program/Pan/Volume assignments from Master table 0x03."""
        raw = self.read_global_table(PC4MasterSection.CHANNEL_VOL_PAN_PROG, timeout_s=timeout_s)
        entries = parse_channel_program_table(raw)
        return [
            ChannelState(channel=ch, program_id=pid, pan=pan, volume=vol)
            for ch, pid, pan, vol in entries
        ]

    def read_channel_states(self) -> list[ChannelState]:
        """Implement KurzweilAdapter.read_channel_states via Master table 0x03."""
        return self.read_channel_program_table()

    def read_factory_categories(self, *, timeout_s: float | None = None) -> list[int]:
        """Read the 13 Factory Program Category starting IDs from Master table 0x02."""
        raw = self.read_global_table(PC4MasterSection.EDIT_CATEGORIES, timeout_s=timeout_s)
        return parse_factory_categories(raw)

    # ------------------------------------------------------------------
    # Section Reads & High-Level Object Readers
    # ------------------------------------------------------------------

    def read_object_section(
        self,
        cmd: int | PC4SectionCommand,
        obj_id: int,
        section: int,
        *,
        sub_idx: int = 0,
        mode_or_ch: int = PC4_MODE_ROM_USER,
        timeout_s: float | None = None,
    ) -> PC4SectionResponse:
        """Send a validated PC4 Dump_Request and return the parsed PC4SectionResponse."""
        if isinstance(cmd, bool) or not isinstance(cmd, int):
            raise OutOfBoundsError(f"cmd must be an int in 0..127, got {cmd!r}")
        if isinstance(section, bool) or not isinstance(section, int):
            raise OutOfBoundsError(f"section must be an int in 0..127, got {section!r}")
        if isinstance(sub_idx, bool) or not isinstance(sub_idx, int):
            raise OutOfBoundsError(f"sub_idx must be an int in 0..127, got {sub_idx!r}")
        cmd_int = self._safety.validate_u7(int(cmd), name="cmd")
        if cmd_int not in VERIFIED_SECTION_COMMANDS:
            raise OutOfBoundsError(
                f"Unverified PC4 section command 0x{cmd_int:02X}; must be a verified PC4SectionCommand"
            )
        self._safety.validate_object_id(obj_id)
        sec_int = self._safety.validate_u7(int(section), name="section")
        if sec_int not in VERIFIED_SECTIONS_BY_CMD[cmd_int]:
            raise OutOfBoundsError(
                f"Unverified section 0x{sec_int:02X} for PC4 cmd 0x{cmd_int:02X}"
            )
        self._safety.validate_u7(int(sub_idx), name="sub_idx")
        if isinstance(mode_or_ch, bool) or not isinstance(mode_or_ch, int):
            raise OutOfBoundsError(f"mode_or_ch must be 0..15 or 0x20, got {mode_or_ch!r}")
        if mode_or_ch != PC4_MODE_ROM_USER:
            # Hard guard: prevents PC4 OS 4.46 out-of-range channel stall (e.g. ch=16 on cmd 0x05)
            self._safety.validate_channel(mode_or_ch)

        req = build_dump_request(
            cmd_int,
            obj_id,
            mode_or_ch=mode_or_ch,
            section=section,
            sub_idx=sub_idx,
            device_id=self._device_id,
        )
        effective_timeout = self._default_timeout_s if timeout_s is None else timeout_s
        replies = self._transport.transact_sysex(
            req,
            timeout_s=effective_timeout,
            predicate=lambda m: (
                len(m) >= 13
                and m.startswith(PC4_SYSEX_PREFIX)
                and (self._device_id == PC4_OMNI_DEVICE_ID or m[4] == self._device_id)
                and m[5] == cmd_int
            ),
        )
        return parse_section_response(replies[0])

    def read_program(
        self,
        program_id: int,
        *,
        include_summary: bool = True,
        include_info: bool = False,
        layer_indices: tuple[int, ...] = (),
        fm_layer_indices: tuple[int, ...] = (),
        timeout_s: float | None = None,
    ) -> PC4ProgramDump:
        """Read a stored Factory or User Program by ID."""
        pid = self._safety.validate_object_id(program_id)
        comm = self.read_object_section(
            PC4SectionCommand.PROGRAM,
            pid,
            PC4ProgramSection.COMMON,
            timeout_s=timeout_s,
        )
        if comm.is_not_found or (comm.is_ok and comm.object_id != pid):
            raise KeyError(f"PC4 Program ID {pid} does not exist (status=0x24)")
        if not comm.is_ok:
            raise SysExError(f"Failed to read Program {pid} common (status=0x{comm.status:02X})")

        summary_bytes = b""
        if include_summary:
            s_resp = self.read_object_section(
                PC4SectionCommand.PROGRAM,
                pid,
                PC4ProgramSection.SUMMARY,
                timeout_s=timeout_s,
            )
            if s_resp.is_ok:
                summary_bytes = s_resp.payload_8bit

        info_bytes = b""
        if include_info:
            i_resp = self.read_object_section(
                PC4SectionCommand.PROGRAM,
                pid,
                PC4ProgramSection.INFO,
                timeout_s=timeout_s,
            )
            if i_resp.is_ok:
                info_bytes = i_resp.payload_8bit

        vast_layers: dict[int, bytes] = {}
        for idx in layer_indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx <= 31:
                raise OutOfBoundsError(f"VAST layer index must be 0..31, got {idx!r}")
            l_resp = self.read_object_section(
                PC4SectionCommand.PROGRAM,
                pid,
                PC4ProgramSection.VAST_LAYER,
                sub_idx=idx,
                timeout_s=timeout_s,
            )
            if l_resp.is_ok:
                vast_layers[idx] = l_resp.payload_8bit

        fm_layers: dict[int, bytes] = {}
        for idx in fm_layer_indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx <= 31:
                raise OutOfBoundsError(f"FM layer index must be 0..31, got {idx!r}")
            f_resp = self.read_object_section(
                PC4SectionCommand.PROGRAM,
                pid,
                PC4ProgramSection.FM_LAYER,
                sub_idx=idx,
                timeout_s=timeout_s,
            )
            if f_resp.is_ok:
                fm_layers[idx] = f_resp.payload_8bit

        return PC4ProgramDump(
            program_id=pid,
            name=comm.name or "",
            common=comm.payload_8bit,
            summary=summary_bytes,
            info=info_bytes,
            vast_layers=vast_layers,
            fm_layers=fm_layers,
        )

    def read_multi(
        self,
        multi_id: int,
        *,
        include_fx: bool = True,
        include_summary: bool = False,
        zone_indices: tuple[int, ...] = (),
        timeout_s: float | None = None,
    ) -> PC4MultiDump:
        """Read a stored Factory or User Multi (Setup) by ID."""
        mid = self._safety.validate_object_id(multi_id)
        base = self.read_object_section(
            PC4SectionCommand.MULTI,
            mid,
            PC4MultiSection.BASE,
            timeout_s=timeout_s,
        )
        if base.is_not_found or (base.is_ok and base.object_id != mid):
            raise KeyError(f"PC4 Multi ID {mid} does not exist (status=0x24)")
        if not base.is_ok:
            raise SysExError(f"Failed to read Multi {mid} base (status=0x{base.status:02X})")

        fx_bytes = b""
        if include_fx:
            fx_resp = self.read_object_section(
                PC4SectionCommand.MULTI,
                mid,
                PC4MultiSection.FX,
                timeout_s=timeout_s,
            )
            if fx_resp.is_ok:
                fx_bytes = fx_resp.payload_8bit

        summary_bytes = b""
        if include_summary:
            s_resp = self.read_object_section(
                PC4SectionCommand.MULTI,
                mid,
                PC4MultiSection.SUMMARY,
                timeout_s=timeout_s,
            )
            if s_resp.is_ok:
                summary_bytes = s_resp.payload_8bit

        zones: dict[int, bytes] = {}
        for z_idx in zone_indices:
            self._safety.validate_channel(z_idx)
            z_resp = self.read_object_section(
                PC4SectionCommand.MULTI,
                mid,
                PC4MultiSection.ZONE,
                sub_idx=z_idx,
                timeout_s=timeout_s,
            )
            if z_resp.is_ok:
                zones[z_idx] = z_resp.payload_8bit

        return PC4MultiDump(
            multi_id=mid,
            name=base.name or "",
            base=base.payload_8bit,
            fx=fx_bytes,
            summary=summary_bytes,
            zones=zones,
        )

    def read_fx_chain(
        self,
        chain_id: int,
        *,
        include_vp: bool = True,
        timeout_s: float | None = None,
    ) -> PC4FXChainDump:
        """Read a stored Factory or User FX Chain by ID."""
        cid = self._safety.validate_object_id(chain_id)
        base = self.read_object_section(
            PC4SectionCommand.FX_CHAIN,
            cid,
            PC4FXChainSection.BASE_AND_BOXES,
            timeout_s=timeout_s,
        )
        if base.is_not_found or (base.is_ok and base.object_id != cid):
            raise KeyError(f"PC4 FX Chain ID {cid} does not exist (status=0x24)")
        if not base.is_ok:
            raise SysExError(f"Failed to read FX Chain {cid} (status=0x{base.status:02X})")

        vp_bytes = b""
        if include_vp:
            vp_resp = self.read_object_section(
                PC4SectionCommand.FX_CHAIN,
                cid,
                PC4FXChainSection.VIRTUAL_PARAMS,
                timeout_s=timeout_s,
            )
            if vp_resp.is_ok:
                vp_bytes = vp_resp.payload_8bit

        return PC4FXChainDump(
            chain_id=cid,
            name=base.name or "",
            base_and_boxes=base.payload_8bit,
            virtual_params=vp_bytes,
        )

    def read_edit_buffer(
        self,
        channel: int = 0,
        *,
        include_summary: bool = False,
        timeout_s: float | None = None,
    ) -> PC4EditBufferDump:
        """Read the volatile live Edit Buffer Program Common (and optional Summary) on a channel."""
        ch = self._safety.validate_channel(channel)
        comm = self.read_object_section(
            PC4SectionCommand.PROGRAM,
            0,
            PC4ProgramSection.COMMON,
            mode_or_ch=ch,
            timeout_s=timeout_s,
        )
        if not comm.is_ok:
            raise SysExError(
                f"Failed to read Edit Buffer on channel {ch} (status=0x{comm.status:02X})"
            )

        summary_bytes = b""
        if include_summary:
            s_resp = self.read_object_section(
                PC4SectionCommand.PROGRAM,
                0,
                PC4ProgramSection.SUMMARY,
                mode_or_ch=ch,
                timeout_s=timeout_s,
            )
            if s_resp.is_ok:
                summary_bytes = s_resp.payload_8bit

        return PC4EditBufferDump(
            channel=ch,
            program_id=comm.object_id,
            name=comm.name or "",
            common=comm.payload_8bit,
            summary=summary_bytes,
        )

    def read_object(self, object_type: ObjectType, object_id: int) -> bytes:
        """Implement KurzweilAdapter.read_object for program, multi, and fx_chain."""
        if object_type not in _OBJECT_TYPE_TO_SECTION_CMD:
            raise ValueError(f"Unsupported object_type for section read: {object_type!r}")
        cmd, section = _OBJECT_TYPE_TO_SECTION_CMD[object_type]
        resp = self.read_object_section(cmd, object_id, section)
        if resp.is_not_found or (resp.is_ok and resp.object_id != object_id):
            raise KeyError(f"PC4 {object_type} ID {object_id} not found (status=0x24)")
        if not resp.is_ok:
            raise SysExError(
                f"Failed to read PC4 {object_type} {object_id} (status=0x{resp.status:02X})"
            )
        return resp.payload_8bit

    # ------------------------------------------------------------------
    # Directory / Slot Occupancy Scanning
    # ------------------------------------------------------------------

    def is_slot_empty(
        self,
        object_type: ObjectType,
        object_id: int,
        *,
        timeout_s: float | None = None,
    ) -> bool:
        """Check whether a Program, Multi, or FX Chain ID is empty.

        Note: On PC4 OS 4.46, Dump_Request uses FindNext semantics — probing an empty
        slot returns status=0x01 OK with `resp.object_id > object_id` whenever any higher
        object exists, and status=0x24 NOT_FOUND only when no object exists at or above
        `object_id`. Both cases indicate `object_id` itself is empty.
        """
        if object_type not in _OBJECT_TYPE_TO_SECTION_CMD:
            raise ValueError(f"Unsupported object_type for slot check: {object_type!r}")
        cmd, section = _OBJECT_TYPE_TO_SECTION_CMD[object_type]
        resp = self.read_object_section(cmd, object_id, section, timeout_s=timeout_s)
        if resp.is_not_found or (resp.is_ok and resp.object_id != object_id):
            self._safety.mark_slot_free(object_id, object_type=object_type)
            if resp.is_ok and resp.object_id >= self._safety.factory_id_limit:
                self._safety.mark_slot_occupied(resp.object_id, object_type=object_type)
            return True
        if resp.is_ok:
            if object_id >= self._safety.factory_id_limit:
                self._safety.mark_slot_occupied(object_id, object_type=object_type)
            return False
        raise SysExError(
            f"Unexpected status 0x{resp.status:02X} probing {object_type} ID {object_id}"
        )

    def list_objects(
        self,
        object_type: ObjectType = "program",
        *,
        user_only: bool = False,
        id_start: int | None = None,
        id_end: int | None = None,
        timeout_s: float = 0.5,
        max_scan: int = 512,
    ) -> list[ObjectSummary]:
        """Scan a bounded range of PC4 object IDs and return summaries of all existing objects.

        Leverages PC4 FindNext semantics (`resp.object_id >= oid`) to skip empty gaps cleanly.
        """
        if object_type not in _OBJECT_TYPE_TO_SECTION_CMD:
            raise ValueError(f"Unsupported object_type for listing: {object_type!r}")
        if isinstance(max_scan, bool) or not isinstance(max_scan, int) or max_scan < 1:
            raise ValueError(f"max_scan must be a positive integer, got {max_scan!r}")
        cmd, section = _OBJECT_TYPE_TO_SECTION_CMD[object_type]

        if id_start is None:
            start = self._safety.factory_id_limit if user_only else 1
        else:
            start = self._safety.validate_object_id(id_start)
            if user_only and start < self._safety.factory_id_limit:
                start = self._safety.factory_id_limit

        if id_end is None:
            end = (
                min(start + max_scan - 1, self._safety.scratch_id_max)
                if user_only
                else min(start + 127, self._safety.factory_id_limit - 1)
            )
        else:
            end = self._safety.validate_object_id(id_end)

        if end < start:
            raise ValueError(f"id_end ({end}) must be >= id_start ({start})")
        scan_count = end - start + 1
        if scan_count > max_scan:
            raise ValueError(
                f"Scan range {start}..{end} ({scan_count} IDs) exceeds max_scan={max_scan}. "
                "Narrow id_start/id_end or pass a larger max_scan explicitly."
            )

        results: list[ObjectSummary] = []
        occupied_user: set[int] = set()
        oid = start
        while oid <= end:
            resp = self.read_object_section(cmd, oid, section, timeout_s=timeout_s)
            if resp.is_not_found:
                if oid >= self._safety.factory_id_limit:
                    self._safety.mark_slot_free(oid, object_type=object_type)
                oid += 1
                continue
            if resp.is_ok:
                found_id = resp.object_id
                if found_id < oid:
                    # Guard against non-monotonic responses
                    oid += 1
                    continue
                if found_id > oid and oid >= self._safety.factory_id_limit:
                    self._safety.mark_slot_free(oid, object_type=object_type)
                if found_id > end:
                    # FindNext jumped past our scan window; remaining slots in [oid..end] are empty
                    if found_id >= self._safety.factory_id_limit:
                        self._safety.mark_slot_occupied(found_id, object_type=object_type)
                    break
                is_factory = found_id < self._safety.factory_id_limit
                if not is_factory:
                    occupied_user.add(found_id)
                results.append(
                    ObjectSummary(
                        object_id=found_id,
                        object_type=object_type,
                        name=resp.name or "",
                        is_factory=is_factory,
                        size_bytes=len(resp.payload_8bit),
                    )
                )
                oid = found_id + 1
                continue
            oid += 1
        if occupied_user:
            self._safety.record_occupied(occupied_user, object_type=object_type)
        return results

    def resolve_active_channel(self, channel: int | None = None) -> int:
        """Return validated channel if given, else query live active PC4 channel (fallback 0)."""
        if channel is not None:
            return self._safety.validate_channel(channel)
        try:
            return self.get_active_channel()
        except Exception:
            return 0

    def find_first_empty_user_slot(
        self,
        object_type: ObjectType = "program",
        *,
        start_id: int | None = None,
        end_id: int | None = None,
        timeout_s: float = 0.5,
    ) -> int:
        """Find a verified-empty User slot (>= 4096) in O(log N) SysEx probes.

        Uses exponential bracketing followed by binary search on contiguous User banks
        (typical ~10-15 probes instead of 160+ linear scans), always verifying via
        `is_slot_empty()` so SafetyGuard records the slot as verified empty.
        """
        if object_type not in _OBJECT_TYPE_TO_SECTION_CMD:
            raise ValueError(f"Unsupported object_type for empty-slot search: {object_type!r}")
        lo_bound = self._safety.factory_id_limit if start_id is None else max(
            self._safety.factory_id_limit, self._safety.validate_object_id(start_id)
        )
        # Default upper bound stays below the scratch range when searching general User slots
        default_hi = max(lo_bound, self._safety.scratch_id_min - 1)
        hi_bound = default_hi if end_id is None else self._safety.validate_object_id(end_id)
        if hi_bound < lo_bound:
            raise ValueError(f"end_id ({hi_bound}) must be >= start_id ({lo_bound})")

        if self.is_slot_empty(object_type, lo_bound, timeout_s=timeout_s):
            return lo_bound

        # Exponentially probe forward to bracket an empty slot
        step = 1
        last_occupied = lo_bound
        first_empty: int | None = None
        while last_occupied < hi_bound:
            probe = min(hi_bound, last_occupied + step)
            if self.is_slot_empty(object_type, probe, timeout_s=timeout_s):
                first_empty = probe
                break
            last_occupied = probe
            step *= 2

        if first_empty is None:
            raise SafetyViolationError(
                f"No empty User {object_type} slot found in {lo_bound}..{hi_bound}."
            )

        # Binary search [last_occupied + 1 .. first_empty] for the lowest empty slot in the bracket
        lo = last_occupied + 1
        hi = first_empty
        while lo < hi:
            mid = (lo + hi) // 2
            if self.is_slot_empty(object_type, mid, timeout_s=timeout_s):
                hi = mid
            else:
                lo = mid + 1

        # Final fail-closed verification
        if not self.is_slot_empty(object_type, hi, timeout_s=timeout_s):
            raise SafetyViolationError(
                f"Slot {hi} became occupied during empty-slot search for {object_type}."
            )
        return hi

    def verify_saved_object(
        self,
        object_type: ObjectType,
        slot_id: int,
        *,
        settle_s: float = 0.35,
        timeout_s: float | None = None,
    ) -> str:
        """Verify that a saved Flash object actually exists on the synth (not status=0x24)."""
        if object_type not in _OBJECT_TYPE_TO_SECTION_CMD:
            raise ValueError(f"Unsupported object_type for save verification: {object_type!r}")
        if settle_s > 0:
            time.sleep(settle_s)
        cmd, section = _OBJECT_TYPE_TO_SECTION_CMD[object_type]
        resp = self.read_object_section(cmd, slot_id, section, timeout_s=timeout_s)
        if resp.is_not_found or (resp.is_ok and resp.object_id != slot_id):
            raise SysExError(
                f"Save verification failed: PC4 {object_type} ID {slot_id} does not exist "
                "(status=0x24) after commit."
            )
        if not resp.is_ok:
            raise SysExError(
                f"Save verification failed for PC4 {object_type} ID {slot_id} "
                f"(status=0x{resp.status:02X})."
            )
        return resp.name or ""

    def save_program_to_user_slot(
        self,
        slot_id: int | None,
        name: str,
        *,
        channel: int | None = None,
        allow_overwrite_id: int | None = None,
        select_after_save: bool = True,
        verify: bool = True,
        settle_s: float = 0.35,
    ) -> tuple[int, str, int]:
        """Commit the active Edit Buffer Program to a safe User slot, verify readback, and select it.

        Uses `commit_edit_buffer_program` (cmd=0x02, flag=0x11 — verified on PC4 OS 4.46).
        Returns `(saved_slot_id, verified_name, active_channel)`.
        """
        eff_ch = self.resolve_active_channel(channel)
        target_slot = (
            self.find_first_empty_user_slot("program")
            if slot_id is None
            else self._safety.validate_object_id(slot_id)
        )
        self.commit_edit_buffer_program(
            target_slot,
            name,
            channel=eff_ch,
            allow_overwrite_id=allow_overwrite_id,
        )
        verified_name = name
        if verify:
            verified_name = self.verify_saved_object(
                "program", target_slot, settle_s=settle_s
            )
        if select_after_save:
            self.select_program(target_slot, channel=eff_ch, use_native_sysex=True)
        return target_slot, verified_name, eff_ch

    def snapshot_occupied_user_slots(
        self,
        object_type: ObjectType = "program",
        *,
        id_start: int | None = None,
        id_end: int | None = None,
        timeout_s: float = 0.5,
        max_scan: int = 1024,
    ) -> set[int]:
        """Scan User IDs, feed discovered occupied IDs into SafetyGuard, and return them."""
        start = self._safety.factory_id_limit if id_start is None else id_start
        end = self._safety.scratch_id_max if id_end is None else id_end
        entries = self.list_objects(
            object_type=object_type,
            user_only=True,
            id_start=start,
            id_end=end,
            timeout_s=timeout_s,
            max_scan=max_scan,
        )
        occupied = {entry.object_id for entry in entries if not entry.is_factory}
        self._safety.record_occupied(occupied, object_type=object_type)
        return occupied

    # ------------------------------------------------------------------
    # Live Edit Buffer Parameter Control (Volatile — Zero Flash Wear)
    # ------------------------------------------------------------------

    def get_edit_param(
        self,
        param_path: str,
        *,
        layer: int = 1,
        channel: int = 0,
    ) -> Any:
        """Read a live Edit Buffer parameter (session cache or live Edit Buffer metadata)."""
        ch = self._safety.validate_channel(channel)
        key = param_path.strip().lower()
        if key == "system.mode":
            return self._current_mode
        if key == "system.channel":
            return self.get_active_channel()
        if key == "program.name":
            return self.read_edit_buffer(channel=ch).name
        if key == "program.id":
            return self.read_edit_buffer(channel=ch).program_id
        cache_key = (ch, key, layer)
        if cache_key in self._edit_param_cache:
            return self._edit_param_cache[cache_key]
        raise KeyError(
            f"Edit Buffer parameter {param_path!r} (ch={ch}, layer={layer}) has not been set "
            "or read in this session."
        )

    def set_edit_param(
        self,
        param_path: str,
        value: Any,
        *,
        layer: int = 1,
        channel: int = 0,
    ) -> None:
        """Modify a live Edit Buffer parameter via Kurzweil CC 110-119 NRPN (zero flash wear)."""
        ch = self._safety.validate_channel(channel)
        addr: PC4NrpnAddress = parse_nrpn_path(param_path, layer=layer)
        int_val = int(value)
        for msg in build_nrpn_messages(
            ch,
            addr.space,
            addr.sub_block,
            addr.page,
            addr.param_hi,
            addr.param_lo,
            int_val,
        ):
            self._transport.send(msg)
        self._edit_param_cache[(ch, param_path.strip().lower(), layer)] = int_val

    def set_edit_param_nrpn(
        self,
        space: int,
        sub_block: int,
        page: int,
        param_hi: int,
        param_lo: int,
        value: int,
        *,
        channel: int = 0,
    ) -> None:
        """Transmit raw Kurzweil CC 110-119 live Edit Buffer NRPN parameter change."""
        ch = self._safety.validate_channel(channel)
        for msg in build_nrpn_messages(
            ch, space, sub_block, page, param_hi, param_lo, value
        ):
            self._transport.send(msg)

    def set_edit_param_ksa(
        self,
        prefix: int,
        sub_block: int,
        page: int,
        param_hi: int,
        param_lo: int,
        value: int,
        *,
        channel: int = 0,
    ) -> None:
        """Transmit extended Kurzweil KSA CC 115 + CC 111-114 + CC 116-119 parameter change."""
        ch = self._safety.validate_channel(channel)
        for msg in build_ksa_messages(
            ch, prefix, sub_block, page, param_hi, param_lo, value
        ):
            self._transport.send(msg)

    def send_cc(self, channel: int, cc: int, value: int) -> None:
        """Send a real-time MIDI Control Change message on channel (0..15)."""
        self.send_controller(cc, value, channel=channel)

    def send_fxbox_control(
        self,
        cmd: PC4ControlCommand,
        channel: int,
        box_idx: int,
        *extra: int,
    ) -> None:
        """Send a verified live Edit Buffer FX Box control command (enter/leave/bypass/etc.)."""
        if (
            isinstance(cmd, bool)
            or not isinstance(cmd, int)
            or int(cmd) not in {int(c) for c in VERIFIED_FXBOX_COMMANDS}
        ):
            raise OutOfBoundsError(
                f"Unverified FX box control opcode {cmd!r}; must be one of "
                f"{sorted(c.name for c in VERIFIED_FXBOX_COMMANDS)}"
            )
        ch = self._safety.validate_channel(channel)
        self._transport.send_sysex(
            build_fxbox_command(cmd, ch, box_idx, *extra, device_id=self._device_id)
        )

    # ------------------------------------------------------------------
    # Safety-Guarded Flash Write / Save / Delete Operations
    # ------------------------------------------------------------------

    def _ensure_flash_write_allowed(
        self,
        object_type: str,
        slot_id: int,
        *,
        allow_overwrite_id: int | None = None,
    ) -> int:
        """Fail-closed flash write gate: reject Factory IDs, auto-probe unverified probeable slots."""
        self._safety.validate_object_id(slot_id)
        if slot_id < self._safety.factory_id_limit:
            raise FactoryOverwriteError(
                f"Refusing to write to Factory ID {slot_id} (< {self._safety.factory_id_limit}). "
                f"User IDs start at {self._safety.factory_id_limit}."
            )
        if allow_overwrite_id != slot_id:
            if self._safety.is_occupied(slot_id, object_type=object_type):
                return self._safety.check_write_allowed(
                    slot_id,
                    object_type=object_type,
                    allow_overwrite_id=allow_overwrite_id,
                    require_verified_empty=True,
                )
            if (
                object_type in _OBJECT_TYPE_TO_SECTION_CMD
                and not self._safety.is_verified_empty(slot_id, object_type=object_type)
            ):
                self.is_slot_empty(object_type, slot_id)  # type: ignore[arg-type]
        return self._safety.check_write_allowed(
            slot_id,
            object_type=object_type,
            allow_overwrite_id=allow_overwrite_id,
            require_verified_empty=True,
        )

    def _ensure_flash_delete_allowed(
        self,
        object_type: ObjectType,
        slot_id: int,
        *,
        allow_delete_id: int | None = None,
    ) -> int:
        """Fail-closed flash delete gate: reject Factory IDs, auto-probe unverified probeable slots."""
        self._safety.validate_object_id(slot_id)
        if slot_id < self._safety.factory_id_limit:
            raise FactoryOverwriteError(
                f"Refusing to delete Factory ID {slot_id} (< {self._safety.factory_id_limit})."
            )
        if self._safety.is_active_scratch(slot_id, object_type=object_type):
            return self._safety.check_delete_allowed(
                slot_id,
                object_type=object_type,
                allow_delete_id=allow_delete_id,
                require_verified_empty=True,
            )
        if allow_delete_id != slot_id:
            if self._safety.is_occupied(slot_id, object_type=object_type):
                return self._safety.check_delete_allowed(
                    slot_id,
                    object_type=object_type,
                    allow_delete_id=allow_delete_id,
                    require_verified_empty=True,
                )
            if (
                object_type in _OBJECT_TYPE_TO_SECTION_CMD
                and not self._safety.is_verified_empty(slot_id, object_type=object_type)
            ):
                self.is_slot_empty(object_type, slot_id)
        return self._safety.check_delete_allowed(
            slot_id,
            object_type=object_type,
            allow_delete_id=allow_delete_id,
            require_verified_empty=True,
        )

    def write_object_section(
        self,
        cmd: int | PC4SectionCommand,
        obj_id: int,
        section: int,
        payload_8bit: bytes | bytearray,
        *,
        sub_idx: int = 0,
        mode_or_ch: int = PC4_MODE_ROM_USER,
        flag: int = 0,
        name: str | None = None,
        allow_overwrite_id: int | None = None,
    ) -> None:
        """Write a section payload via Dump_Send.

        Enforces verified PC4SectionCommand/section/flag allowlists and rejects MASTER (0x04)
        global writes. Flash writes (mode_or_ch == 0x20, section == 0x11, or flag == 0x11
        WRITE_COMMIT) are strictly fail-closed via SafetyGuard. Volatile Edit Buffer section writes
        (mode_or_ch in 0..15 with section != 0x11 and flag != 0x11) validate channel & object_id.
        """
        cmd_int = self._safety.validate_u7(cmd, name="cmd")
        if cmd_int not in VERIFIED_SECTION_COMMANDS:
            raise OutOfBoundsError(
                f"Unverified PC4 section command 0x{cmd_int:02X}; must be a verified PC4SectionCommand"
            )
        if cmd_int == int(PC4SectionCommand.MASTER):
            raise SafetyViolationError(
                "Refusing to write to read-only Master/Global settings (cmd 0x04)"
            )
        sec_int = self._safety.validate_u7(section, name="section")
        if sec_int not in VERIFIED_SECTIONS_BY_CMD[cmd_int]:
            raise OutOfBoundsError(
                f"Unverified section 0x{sec_int:02X} for PC4 cmd 0x{cmd_int:02X}"
            )
        sub_int = self._safety.validate_u7(sub_idx, name="sub_idx")
        flag_int = self._safety.validate_u7(flag, name="flag")
        if flag_int not in VERIFIED_DUMP_SEND_FLAGS:
            raise OutOfBoundsError(
                f"Unverified Dump_Send flag 0x{flag_int:02X}; must be one of "
                f"{sorted(hex(x) for x in VERIFIED_DUMP_SEND_FLAGS)}"
            )
        self._safety.validate_object_id(obj_id)

        if isinstance(mode_or_ch, bool) or not isinstance(mode_or_ch, int):
            raise OutOfBoundsError(f"mode_or_ch must be 0..15 or 0x20, got {mode_or_ch!r}")
        if mode_or_ch != PC4_MODE_ROM_USER:
            self._safety.validate_channel(mode_or_ch)

        write_commit_byte = int(PC4ProgramSection.WRITE_COMMIT)
        is_flash_write = (
            mode_or_ch == PC4_MODE_ROM_USER
            or sec_int == write_commit_byte
            or flag_int == write_commit_byte
        )
        otype = _SECTION_CMD_TO_OBJECT_TYPE[cmd_int]
        if is_flash_write:
            self._ensure_flash_write_allowed(
                otype, obj_id, allow_overwrite_id=allow_overwrite_id
            )

        frame = build_dump_send(
            cmd_int,
            obj_id,
            payload_8bit,
            mode_or_ch=mode_or_ch,
            section=sec_int,
            sub_idx=sub_int,
            flag=flag_int,
            name=name,
            device_id=self._device_id,
        )
        self._transport.send_sysex(frame)
        if is_flash_write:
            self._safety.mark_slot_occupied(obj_id, object_type=otype)

    def commit_edit_buffer_program(
        self,
        slot_id: int,
        name: str,
        channel: int = 0,
        *,
        allow_overwrite_id: int | None = None,
    ) -> None:
        """Commit the active Edit Buffer Program on channel (0..15) to a safe User slot.

        Matches PC4 SoundEditor `_Write_Module.Write_Prog_Obj`: sends Dump_Send with
        cmd=0x02, mode_or_ch=channel, section=0x00, sub_idx=0x00, flag=0x11, and 20-byte
        null-padded ASCII name. Strictly fail-closed via SafetyGuard.
        """
        ch = self._safety.validate_channel(channel)
        self._ensure_flash_write_allowed(
            "program", slot_id, allow_overwrite_id=allow_overwrite_id
        )
        self.write_object_section(
            PC4SectionCommand.PROGRAM,
            slot_id,
            PC4ProgramSection.COMMON,
            b"",
            sub_idx=0,
            mode_or_ch=ch,
            flag=int(PC4ProgramSection.WRITE_COMMIT),
            name=name,
            allow_overwrite_id=allow_overwrite_id,
        )

    def write_object(
        self,
        object_type: ObjectType,
        object_id: int,
        data: bytes,
        *,
        allow_overwrite_id: int | None = None,
        name: str | None = None,
    ) -> None:
        """Write an object payload to a verified-safe User ID (>= 4096)."""
        if object_type not in _OBJECT_TYPE_TO_WRITE_SECTION:
            raise ValueError(f"Unsupported object_type for write_object: {object_type!r}")
        self._ensure_flash_write_allowed(
            object_type, object_id, allow_overwrite_id=allow_overwrite_id
        )
        cmd, section = _OBJECT_TYPE_TO_WRITE_SECTION[object_type]
        self.write_object_section(
            cmd,
            object_id,
            section,
            data,
            mode_or_ch=PC4_MODE_ROM_USER,
            name=name,
            allow_overwrite_id=allow_overwrite_id,
        )

    def open_object(self, object_type: ObjectType, object_id: int) -> None:
        """Send 0x5A 0x20 OPEN_OBJECT for a PC4 object type and ID."""
        if object_type not in _OBJECT_TYPE_TO_PC4_ID:
            raise ValueError(f"Unsupported object_type for 0x5A open: {object_type!r}")
        oid = self._safety.validate_object_id(object_id)
        frame = build_open_object(
            _OBJECT_TYPE_TO_PC4_ID[object_type], oid, device_id=self._device_id
        )
        self._transport.send_sysex(frame)

    def save_object(
        self,
        object_type: ObjectType,
        slot_id: int,
        *,
        allow_overwrite_id: int | None = None,
    ) -> None:
        """Commit the active object to a verified-safe User slot via 0x5A 0x21 SAVE_OBJECT."""
        if object_type not in _OBJECT_TYPE_TO_PC4_ID:
            raise ValueError(f"Unsupported object_type for save_object: {object_type!r}")
        self._ensure_flash_write_allowed(
            object_type, slot_id, allow_overwrite_id=allow_overwrite_id
        )
        frame = build_save_object(
            _OBJECT_TYPE_TO_PC4_ID[object_type], slot_id, device_id=self._device_id
        )
        self._transport.send_sysex(frame)
        self._safety.mark_slot_occupied(slot_id, object_type=object_type)

    def save_object_as(
        self,
        object_type: ObjectType,
        slot_id: int,
        name: str,
        *,
        allow_overwrite_id: int | None = None,
    ) -> None:
        """Commit the active object with a new name to a verified-safe User slot via 0x5A 0x22."""
        if object_type not in _OBJECT_TYPE_TO_PC4_ID:
            raise ValueError(f"Unsupported object_type for save_object_as: {object_type!r}")
        self._ensure_flash_write_allowed(
            object_type, slot_id, allow_overwrite_id=allow_overwrite_id
        )
        frame = build_save_object_as(
            _OBJECT_TYPE_TO_PC4_ID[object_type], slot_id, name, device_id=self._device_id
        )
        self._transport.send_sysex(frame)
        self._safety.mark_slot_occupied(slot_id, object_type=object_type)

    def delete_object(
        self,
        object_type: ObjectType,
        object_id: int,
        *,
        allow_delete_id: int | None = None,
    ) -> None:
        """Delete a verified-safe User object via 0x5A 0x07 DELETE_OBJECT."""
        if object_type not in _OBJECT_TYPE_TO_PC4_ID:
            raise ValueError(f"Unsupported object_type for delete_object: {object_type!r}")
        self._ensure_flash_delete_allowed(
            object_type, object_id, allow_delete_id=allow_delete_id
        )
        frame = build_delete_object(
            _OBJECT_TYPE_TO_PC4_ID[object_type], object_id, device_id=self._device_id
        )
        self._transport.send_sysex(frame)
        self._safety.mark_slot_free(object_id, object_type=object_type)

    # ------------------------------------------------------------------
    # Yamaha DX7 6-Op FM SysEx Importer
    # ------------------------------------------------------------------

    def send_dx7_sysex(
        self,
        syx_bytes: bytes | bytearray,
        *,
        verify_checksum: bool = True,
        allow_bulk_vmem: bool = False,
    ) -> str:
        """Validate and transmit a Yamaha DX7 VCED (163B) or VMEM (4104B) .syx patch to the PC4.

        32-voice VMEM bulk banks (4104B) can overwrite multiple User memory slots and are
        refused with SafetyViolationError unless allow_bulk_vmem=True is explicitly passed.
        Returns 'vced' or 'vmem'.
        """
        validated = validate_sysex_frame(syx_bytes)
        if len(validated) not in (VCED_TOTAL_SIZE, VMEM_TOTAL_SIZE):
            raise ValueError(
                f"DX7 SysEx must be {VCED_TOTAL_SIZE}B (VCED) or {VMEM_TOTAL_SIZE}B (VMEM), "
                f"got {len(validated)}B"
            )
        if validated[1] != DX7_MANUFACTURER_ID:
            raise ValueError(
                f"Expected Yamaha manufacturer ID 0x{DX7_MANUFACTURER_ID:02X} in DX7 SysEx, "
                f"got 0x{validated[1]:02X}"
            )
        if len(validated) == VMEM_TOTAL_SIZE and not allow_bulk_vmem:
            raise SafetyViolationError(
                "Refusing to transmit 32-voice DX7 VMEM bulk bank (4104B) without "
                "explicit allow_bulk_vmem=True (bulk banks can overwrite User memory slots)."
            )
        decode_dx7_syx(validated, verify_checksum=verify_checksum)
        self._transport.send_sysex(validated)
        return "vmem" if len(validated) == VMEM_TOTAL_SIZE else "vced"


# Convenience re-exports for callers importing PC4 types from protocol.pc4
__all__ = [
    "PC4Adapter",
    "PC4EditBufferDump",
    "PC4FXChainDump",
    "PC4MultiDump",
    "PC4ProgramDump",
    "PC4Status",
]
