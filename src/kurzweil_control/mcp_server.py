"""MCP Server (`kurzweil-mcp`) exposing safety-guarded Kurzweil PC4 tools to AI assistants."""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[attr-defined,no-redef]

from kurzweil_control.audio.capture import AudioCaptureEngine, PersistentCaptureSession
from kurzweil_control.audio.devices import (
    AudioDeviceInfo,
    InputProbeResult,
    list_audio_devices,
    parse_input_channels,
    probe_inputs,
)
from kurzweil_control.cli import (
    FRIENDLY_CC_MAP,
    _load_cloning_session,
    _open_capture_session,
    apply_params_to_adapter,
    normalize_edit_path,
    parse_time_seconds,
)
from kurzweil_control.cloning.fm_ep import (
    FM_EP_PARAM_SPECS,
    build_fm_ep_vced,
    is_fm_ep_param,
)
from kurzweil_control.cloning.isolate import MidiProbeStimulus, load_audio
from kurzweil_control.cloning.loop import CloningSession
from kurzweil_control.cloning.metrics import compute_fast_loss
from kurzweil_control.cloning.optimizer import ParameterSpec
from kurzweil_control.config import AppConfig, load_config
from kurzweil_control.midi.player import MidiEvent, MidiPlayer, parse_note
from kurzweil_control.midi.transport import RtMidiTransport
from kurzweil_control.protocol.base import ObjectType, SynthMode
from kurzweil_control.protocol.dx7_fm import VMEM_TOTAL_SIZE, decode_dx7_syx
from kurzweil_control.protocol.pc4 import PC4Adapter
from kurzweil_control.protocol.pc4_opcodes import PC4NrpnAddress, PC4NrpnSpace, parse_nrpn_path
from kurzweil_control.protocol.safety import (
    OccupiedSlotError,
    SafetyGuard,
    SafetyViolationError,
)

_VALID_OBJECT_TYPES: frozenset[str] = frozenset({"program", "multi", "fx_chain", "keymap", "song"})
_PROBEABLE_OBJECT_TYPES: frozenset[str] = frozenset({"program", "multi", "fx_chain"})
_ALLOWED_SEQUENCE_KINDS: frozenset[str] = frozenset(
    {"note_on", "note_off", "cc", "program_change", "pitch_bend"}
)
_VERIFIED_VOLATILE_NRPN_SPACES: frozenset[int] = frozenset(
    {
        int(PC4NrpnSpace.VAST_ALG),
        int(PC4NrpnSpace.SYSTEM_MODE),
    }
)
_FLASH_COMMIT_NRPN_ADDRESSES: frozenset[tuple[int, int, int, int, int]] = frozenset(
    {
        (int(PC4NrpnSpace.VAST_ALG), 0, 0, 0, 0x07),  # vast.alg.save
    }
)

MAX_MCP_DURATION_S = 60.0
MAX_MCP_STRUM_MS = 5000.0
MAX_MCP_NOTES = 32
MAX_MCP_SEQUENCE_EVENTS = 2048
MAX_MCP_SEQUENCE_TIME_S = 120.0
MIN_MCP_SAMPLE_RATE_HZ = 8000
MAX_MCP_SAMPLE_RATE_HZ = 192000
MAX_MCP_TRIALS = 200
MAX_MCP_PARAM_SPECS = 32
MAX_MCP_LIST_SPAN = 512


def _get_mcp_root() -> Path:
    """Return the resolved root directory confining all MCP filesystem operations."""
    env_root = os.environ.get("KURZWEIL_MCP_ROOT")
    if env_root and env_root.strip():
        return Path(env_root).expanduser().resolve()
    return Path.cwd().resolve()


def _is_valid_wav_file(path: Path) -> bool:
    """Check whether an existing file begins with a standard RIFF/RF64/RIFX WAVE header."""
    try:
        with path.open("rb") as fh:
            hdr = fh.read(12)
    except OSError:
        return False
    return len(hdr) >= 12 and hdr[:4] in (b"RIFF", b"RF64", b"RIFX") and hdr[8:12] == b"WAVE"


def _resolve_mcp_path(
    raw_path: str | Path,
    *,
    must_exist: bool = False,
    allowed_suffixes: Collection[str] | None = None,
    is_dir: bool = False,
) -> Path:
    """Resolve and confine a file/directory path strictly within KURZWEIL_MCP_ROOT (or cwd).

    - Rejects NUL bytes, path traversal (`..`), and symlinks escaping the allowed root.
    - Refuses symlink targets and existing non-WAV files on output paths.
    - Checks containment before existence to avoid probing outside the workspace root.
    """
    text = str(raw_path).strip()
    if not text or "\x00" in text:
        raise ValueError(f"Invalid path: {raw_path!r}")

    allowed_root = _get_mcp_root()
    candidate = Path(text).expanduser()
    raw_target = candidate if candidate.is_absolute() else (allowed_root / candidate)

    resolved = raw_target.resolve()
    if not resolved.is_relative_to(allowed_root):
        raise ValueError(
            f"Path {raw_path!r} resolves outside allowed MCP workspace root {allowed_root}"
        )

    if not must_exist and raw_target.is_symlink():
        raise ValueError(f"Refusing to write to symlink target: {raw_target}")

    norm_suffixes: frozenset[str] | None = (
        frozenset(s.lower() for s in allowed_suffixes) if allowed_suffixes is not None else None
    )
    if (
        norm_suffixes is not None
        and not is_dir
        and (
            resolved.suffix.lower() not in norm_suffixes
            or raw_target.suffix.lower() not in norm_suffixes
        )
    ):
        raise ValueError(
            f"Path {raw_path!r} must have suffix in {sorted(norm_suffixes)}, got {raw_target.suffix!r}"
        )

    if must_exist:
        if not resolved.exists():
            raise FileNotFoundError(f"Path not found: {resolved}")
        if is_dir:
            if not resolved.is_dir():
                raise ValueError(f"Expected directory path, got non-directory: {resolved}")
        elif not resolved.is_file():
            raise ValueError(f"Expected regular file path, got non-file: {resolved}")
    elif resolved.exists():
        if is_dir:
            if not resolved.is_dir():
                raise ValueError(f"Expected directory path, got existing file: {resolved}")
        else:
            if resolved.is_dir():
                raise ValueError(f"Expected file path, got existing directory: {resolved}")
            if norm_suffixes is not None and ".wav" in norm_suffixes and not _is_valid_wav_file(resolved):
                raise ValueError(f"Refusing to overwrite existing non-WAV file: {resolved}")

    return resolved


def _check_finite_range(
    value: float,
    name: str,
    lo: float,
    hi: float,
    *,
    strict_lo: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strict_lo:
        if val <= lo or val > hi:
            raise ValueError(f"{name} must be in ({lo}, {hi}], got {val}")
    elif val < lo or val > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val}")
    return val


def _check_int_range(value: int, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in {lo}..{hi}, got {value!r}")
    return value


def _validate_volatile_nrpn(
    param_path: str,
    *,
    layer: int = 1,
    use_ksa: bool = False,
    allow_raw: bool = False,
) -> tuple[str, PC4NrpnAddress]:
    """Resolve and enforce volatile-only edit policy unless allow_raw=True."""
    resolved = normalize_edit_path(param_path, layer=layer)
    if not allow_raw and param_path.strip().lower() == "vast.alg.save":
        raise SafetyViolationError(
            "Refusing flash-committing parameter 'vast.alg.save' (11.0.0.7) in volatile edit tool "
            "unless allow_raw=True is explicitly provided."
        )
    addr = parse_nrpn_path(resolved, layer=layer, allow_flash_commit=allow_raw)
    if not allow_raw:
        if use_ksa:
            raise SafetyViolationError(
                "Raw KSA edits are disabled in volatile edit mode; pass allow_raw=True explicitly."
            )
        addr_tuple = (addr.space, addr.sub_block, addr.page, addr.param_hi, addr.param_lo)
        if addr_tuple in _FLASH_COMMIT_NRPN_ADDRESSES:
            raise SafetyViolationError(
                "Refusing flash-committing parameter 'vast.alg.save' (11.0.0.7) in volatile edit tool "
                "unless allow_raw=True is explicitly provided."
            )
        if addr.space not in _VERIFIED_VOLATILE_NRPN_SPACES:
            raise SafetyViolationError(
                f"NRPN space 0x{addr.space:02X} is not in verified volatile spaces "
                f"{sorted(_VERIFIED_VOLATILE_NRPN_SPACES)}. Pass allow_raw=True for raw NRPN edits."
            )
    return resolved, addr


def _validate_clone_param_key(key: str, *, layer: int = 1) -> None:
    """Validate parameter keys accepted by MCP tone-cloning tools (CC/fm_*/program_id/volatile NRPN only)."""
    clean = key.strip()
    lower = clean.lower()
    if lower == "program_id" or lower in FRIENDLY_CC_MAP or is_fm_ep_param(lower):
        return
    if lower.startswith("cc:"):
        cc_num = int(lower.split(":", 1)[1], 0)
        _check_int_range(cc_num, "cc", 0, 127)
        return
    _validate_volatile_nrpn(clean, layer=layer, use_ksa=False, allow_raw=False)

mcp = _MCPServer(
    "kurzweil-control",
    instructions=(
        "Safety-guarded USB-MIDI/SysEx control, V.A.S.T./FM/FX/Multi synthesis, "
        "CoreAudio L/R loopback feedback, and closed-loop tone cloning for Kurzweil PC4. "
        "Factory IDs (< 4096) are strictly read-only; occupied User IDs are never overwritten "
        "unless allow_overwrite_id explicitly matches."
    ),
)


# ---------------------------------------------------------------------------
# Hardware & Capture Factory Hooks (cleanly overridable in unit tests)
# ---------------------------------------------------------------------------


@contextmanager
def _open_adapter(
    midi_port: str | None = None,
    *,
    sysex_id: int | None = None,
    config: AppConfig | None = None,
) -> Iterator[PC4Adapter]:
    cfg = config or load_config()
    port = midi_port or cfg.midi.port
    dev_id = cfg.midi.sysex_device_id if sysex_id is None else sysex_id
    transport = RtMidiTransport(port)
    safety = SafetyGuard(config=cfg.safety)
    with transport:
        yield PC4Adapter(transport, device_id=dev_id, safety=safety)


def _create_capture_engine(
    device: str | int | None,
    input_channels: str | Sequence[int],
    sample_rate: int | Literal["auto"] = "auto",
) -> AudioCaptureEngine:
    return AudioCaptureEngine(
        device=device,
        input_channels=input_channels,
        sample_rate=sample_rate,
    )


def _list_audio_devices(input_only: bool = False) -> list[AudioDeviceInfo]:
    return list_audio_devices(input_only=input_only)


def _probe_inputs(
    device: str | int | None = None,
    midi_player: MidiPlayer | None = None,
    *,
    note: int = 60,
    velocity: int = 72,
    duration_s: float = 0.4,
    midi_channel: int = 0,
) -> InputProbeResult:
    return probe_inputs(
        device=device,
        midi_player=midi_player,
        note=note,
        velocity=velocity,
        duration_s=duration_s,
        midi_channel=midi_channel,
    )


def _validate_object_type(obj_type: str) -> ObjectType:
    norm = obj_type.strip().lower().replace("-", "_")
    if norm not in _VALID_OBJECT_TYPES:
        raise ValueError(
            f"Unsupported object_type {obj_type!r}. Choose from: {sorted(_VALID_OBJECT_TYPES)}"
        )
    return cast(ObjectType, norm)


def _resolve_audio_settings(
    cfg: AppConfig,
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
) -> tuple[str, tuple[int, ...]]:
    dev = audio_device or cfg.audio.device
    chans = (
        parse_input_channels(input_channels)
        if input_channels is not None
        else cfg.audio.input_channels
    )
    return dev, chans


def _play_stimulus_and_record(
    adapter: PC4Adapter,
    engine: AudioCaptureEngine,
    stimulus: MidiProbeStimulus,
    *,
    channel: int = 0,
    capture_session: PersistentCaptureSession | None = None,
    max_tail_s: float | None = None,
) -> np.ndarray:
    player = MidiPlayer(adapter.transport)

    def _trigger() -> None:
        if len(stimulus.midi_notes) > 1:
            player.play_chord(
                stimulus.midi_notes,
                velocity=stimulus.velocity,
                duration_s=stimulus.duration_s,
                channel=channel,
                panic_on_exit=True,
            )
        else:
            player.play_note(
                stimulus.primary_note,
                velocity=stimulus.velocity,
                duration_s=stimulus.duration_s,
                channel=channel,
                panic_on_exit=True,
            )

    if capture_session is not None:
        adapter.send_cc(channel, 120, 0)
        captured = capture_session.record_event(
            _trigger,
            hold_s=stimulus.duration_s,
            max_tail_s=1.4 if max_tail_s is None else max_tail_s,
        )
    elif max_tail_s is not None:
        captured = engine.record_with_midi(_trigger, hold_s=stimulus.duration_s, max_tail_s=max_tail_s)
    else:
        captured = engine.record_with_midi(_trigger, hold_s=stimulus.duration_s)
    return captured.to_stereo()


# ---------------------------------------------------------------------------
# Status & Audio Discovery Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def kurzweil_status(
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Query connected Kurzweil UDI identity, active channel, 16-channel program table, and config defaults."""
    cfg = load_config()
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        udi = adapter.identify()
        active_channel: int | None
        try:
            active_channel = adapter.get_active_channel()
        except Exception:
            active_channel = None
        channels = adapter.read_channel_program_table()

    return {
        "identity": {
            "model": udi.model_name,
            "firmware": udi.firmware_version,
            "is_kurzweil": udi.is_kurzweil,
            "family_code": udi.family_code,
            "member_code": udi.member_code,
            "manufacturer_id": udi.manufacturer_id.hex(),
        },
        "active_channel": active_channel,
        "channels": [
            {
                "channel": ch.channel,
                "program_id": ch.program_id,
                "pan": ch.pan,
                "volume": ch.volume,
                "muted": ch.muted,
                "is_user": ch.program_id >= cfg.safety.factory_id_limit,
            }
            for ch in channels
        ],
        "config": cfg.model_dump(mode="json"),
    }


@mcp.tool()
def kurzweil_list_audio_devices(input_only: bool = True) -> dict[str, Any]:
    """List CoreAudio devices with exact 1-indexed input channel labels."""
    devices = _list_audio_devices(input_only=input_only)
    return {
        "count": len(devices),
        "devices": [d.model_dump(mode="json") for d in devices],
    }


@mcp.tool()
def kurzweil_probe_audio_inputs(
    audio_device: str | None = None,
    note: str = "C4",
    velocity: int = 72,
    duration_s: float = 0.4,
    midi_channel: int = 0,
    send_midi: bool = True,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Probe all inputs on an audio interface while playing a gentle note to detect active Kurzweil L/R channels."""
    _check_finite_range(duration_s, "duration_s", 0.0, MAX_MCP_DURATION_S, strict_lo=True)
    _check_int_range(velocity, "velocity", 1, 127)
    _check_int_range(midi_channel, "midi_channel", 0, 15)
    cfg = load_config()
    dev = audio_device or cfg.audio.device
    midi_note = parse_note(note)

    if send_midi:
        with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
            player = MidiPlayer(adapter.transport)
            result = _probe_inputs(
                device=dev,
                midi_player=player,
                note=midi_note,
                velocity=velocity,
                duration_s=duration_s,
                midi_channel=midi_channel,
            )
    else:
        result = _probe_inputs(
            device=dev,
            midi_player=None,
            note=midi_note,
            velocity=velocity,
            duration_s=duration_s,
            midi_channel=midi_channel,
        )
    return result.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Mode, Selection & Read-Only Inspection Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def kurzweil_set_mode(
    mode: Literal["program", "multi"],
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Switch the Kurzweil PC4 between 'program' mode (0x30) and 'multi' mode (0x31)."""
    cfg = load_config()
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        adapter.set_mode(cast(SynthMode, mode))
    return {"mode": mode, "midi_port": midi_port or cfg.midi.port}


@mcp.tool()
def kurzweil_select_program(
    program_id: int,
    channel: int = 0,
    use_native_sysex: bool = False,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Select a Kurzweil Program by ID (0..16383; User IDs >= 4096) on MIDI channel 0..15."""
    cfg = load_config()
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        adapter.select_program(program_id, channel=channel, use_native_sysex=use_native_sysex)
    return {
        "program_id": program_id,
        "channel": channel,
        "is_factory": program_id < cfg.safety.factory_id_limit,
        "use_native_sysex": use_native_sysex,
    }


@mcp.tool()
def kurzweil_select_multi(
    multi_id: int,
    channel: int | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Select a Kurzweil Multi by ID (0..16383; User IDs >= 4096)."""
    cfg = load_config()
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        adapter.select_multi(multi_id, channel=channel)
    return {
        "multi_id": multi_id,
        "channel": channel,
        "is_factory": multi_id < cfg.safety.factory_id_limit,
    }


@mcp.tool()
def kurzweil_read_object(
    object_type: Literal["program", "multi", "fx_chain"],
    object_id: int,
    include_details: bool = True,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Read a Factory or User Program, Multi, or FX Chain by ID (read-only)."""
    cfg = load_config()
    otype = _validate_object_type(object_type)
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        if otype == "program":
            prog = adapter.read_program(object_id, include_summary=include_details, include_info=include_details)
            return {
                "object_type": "program",
                "object_id": prog.program_id,
                "name": prog.name,
                "is_factory": prog.program_id < cfg.safety.factory_id_limit,
                "common_bytes": len(prog.common),
                "summary_bytes": len(prog.summary),
                "info_bytes": len(prog.info),
            }
        if otype == "multi":
            multi = adapter.read_multi(object_id, include_fx=include_details, include_summary=include_details)
            return {
                "object_type": "multi",
                "object_id": multi.multi_id,
                "name": multi.name,
                "is_factory": multi.multi_id < cfg.safety.factory_id_limit,
                "base_bytes": len(multi.base),
                "fx_bytes": len(multi.fx),
                "summary_bytes": len(multi.summary),
            }
        fx = adapter.read_fx_chain(object_id, include_vp=include_details)
        return {
            "object_type": "fx_chain",
            "object_id": fx.chain_id,
            "name": fx.name,
            "is_factory": fx.chain_id < cfg.safety.factory_id_limit,
            "base_and_boxes_bytes": len(fx.base_and_boxes),
            "virtual_params_bytes": len(fx.virtual_params),
        }


@mcp.tool()
def kurzweil_list_objects(
    object_type: Literal["program", "multi", "fx_chain"] = "program",
    id_start: int | None = None,
    id_end: int | None = None,
    user_only: bool = False,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Scan and list Factory or User objects in the specified ID range (max 512 IDs per call)."""
    cfg = load_config()
    otype = _validate_object_type(object_type)
    if id_start is not None:
        _check_int_range(id_start, "id_start", 0, 16383)
    if id_end is not None:
        _check_int_range(id_end, "id_end", 0, 16383)

    eff_start = (
        cfg.safety.factory_id_limit
        if (id_start is None and user_only)
        else (1 if id_start is None else id_start)
    )
    if user_only and eff_start < cfg.safety.factory_id_limit:
        eff_start = cfg.safety.factory_id_limit
    if id_end is None:
        eff_end = (
            min(eff_start + MAX_MCP_LIST_SPAN - 1, cfg.safety.scratch_id_max)
            if user_only
            else min(eff_start + 127, cfg.safety.factory_id_limit - 1)
        )
    else:
        eff_end = id_end

    if eff_end < eff_start:
        raise ValueError(f"id_end ({eff_end}) must be >= id_start ({eff_start})")
    if (eff_end - eff_start + 1) > MAX_MCP_LIST_SPAN:
        raise ValueError(
            f"Requested object scan range ({eff_start}..{eff_end}, {eff_end - eff_start + 1} IDs) "
            f"exceeds maximum allowed MCP span of {MAX_MCP_LIST_SPAN} IDs."
        )

    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        items = adapter.list_objects(otype, user_only=user_only, id_start=eff_start, id_end=eff_end)
    return {
        "object_type": otype,
        "count": len(items),
        "objects": [
            {
                "object_id": item.object_id,
                "name": item.name,
                "is_factory": item.is_factory,
                "size_bytes": item.size_bytes,
            }
            for item in items
        ],
    }


# ---------------------------------------------------------------------------
# Volatile Edit Buffer & DX7 FM Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def kurzweil_edit_param(
    param_path: str,
    value: int,
    channel: int = 0,
    layer: int = 1,
    use_ksa: bool = False,
    ksa_prefix: int = 0,
    allow_raw: bool = False,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Modify a live Edit Buffer parameter via Kurzweil CC 110-119 NRPN or KSA (volatile, zero flash wear).

    By default restricts edits to verified volatile parameter spaces and refuses flash-committing
    addresses (such as `vast.alg.save`) and raw KSA unless `allow_raw=True` is explicitly passed.
    """
    _check_int_range(channel, "channel", 0, 15)
    _check_int_range(layer, "layer", 1, 32)
    _check_int_range(ksa_prefix, "ksa_prefix", 0, 127)
    cfg = load_config()
    resolved, addr = _validate_volatile_nrpn(
        param_path, layer=layer, use_ksa=use_ksa, allow_raw=allow_raw
    )
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        if use_ksa:
            adapter.set_edit_param_ksa(
                ksa_prefix,
                addr.sub_block,
                addr.page,
                addr.param_hi,
                addr.param_lo,
                value,
                channel=channel,
            )
        elif allow_raw:
            adapter.set_edit_param_nrpn(
                addr.space,
                addr.sub_block,
                addr.page,
                addr.param_hi,
                addr.param_lo,
                value,
                channel=channel,
            )
        else:
            adapter.set_edit_param(resolved, value, layer=layer, channel=channel)
    return {
        "param_path": param_path,
        "resolved_path": resolved,
        "value": value,
        "channel": channel,
        "layer": layer,
        "mode": "ksa" if use_ksa else "nrpn",
    }


@mcp.tool()
def kurzweil_send_cc(
    cc: int,
    value: int,
    channel: int = 0,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Send a real-time MIDI Control Change (CC 0..127, value 0..127) on channel 0..15."""
    cfg = load_config()
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        adapter.send_cc(channel, cc, value)
    return {"cc": cc, "value": value, "channel": channel}


@mcp.tool()
def kurzweil_import_dx7(
    syx_path: str,
    verify_checksum: bool = True,
    allow_bulk_vmem: bool = False,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Validate and transmit a Yamaha DX7 VCED (163B) or VMEM (4104B) .syx file to the PC4."""
    if not verify_checksum:
        raise ValueError(
            "verify_checksum=False is not permitted via MCP; DX7 checksum verification is enforced."
        )
    cfg = load_config()
    path = _resolve_mcp_path(syx_path, must_exist=True, allowed_suffixes=(".syx",))
    file_size = path.stat().st_size
    if file_size > VMEM_TOTAL_SIZE:
        raise ValueError(
            f"DX7 SysEx file too large ({file_size} bytes; max {VMEM_TOTAL_SIZE} bytes): {path.name}"
        )
    raw = path.read_bytes()
    patches = decode_dx7_syx(raw, verify_checksum=True)
    if len(raw) == VMEM_TOTAL_SIZE and not allow_bulk_vmem:
        raise SafetyViolationError(
            "Refusing to transmit 32-voice DX7 VMEM bulk bank (4104 bytes) unless allow_bulk_vmem=True."
        )
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        adapter.send_dx7_sysex(raw, verify_checksum=True, allow_bulk_vmem=allow_bulk_vmem)
    return {
        "syx_path": str(path),
        "bytes": len(raw),
        "format": "VCED" if len(patches) == 1 else "VMEM",
        "voice_count": len(patches),
        "voices": [{"name": p.name, "algorithm": p.algorithm} for p in patches],
    }


# ---------------------------------------------------------------------------
# Safety-Guarded Scratch / User Flash Operations
# ---------------------------------------------------------------------------


def _ensure_slot_checked(
    adapter: PC4Adapter,
    otype: ObjectType,
    slot: int,
    *,
    allow_overwrite_id: int | None = None,
) -> None:
    if slot < adapter.safety.factory_id_limit:
        return
    if otype in _PROBEABLE_OBJECT_TYPES:
        adapter.is_slot_empty(otype, slot)
    elif allow_overwrite_id != slot:
        raise OccupiedSlotError(
            f"Cannot verify slot occupancy for {otype!r} User ID {slot} (live directory probing "
            f"is only supported for {sorted(_PROBEABLE_OBJECT_TYPES)}). Refusing to touch slot "
            f"{slot} unless allow_overwrite_id={slot} is explicitly provided."
        )


@mcp.tool()
def kurzweil_scratch_save_as(
    object_type: Literal["program", "multi", "fx_chain", "keymap", "song"],
    name: str,
    slot: int | None = None,
    first_empty_user: bool = False,
    channel: int | None = None,
    verify: bool = True,
    select_after_save: bool = True,
    allow_overwrite_id: int | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Save active Edit Buffer object to a verified-empty scratch/User slot (>= 4096).

    For Programs, uses verified `commit_edit_buffer_program` (cmd=0x02, flag=0x11 on PC4 OS 4.46),
    auto-detects the keyboard's active channel when omitted, verifies Flash persistence via
    readback, and selects the newly saved Program so it appears directly on the keyboard screen.
    """
    if channel is not None:
        _check_int_range(channel, "channel", 0, 15)
    cfg = load_config()
    otype = _validate_object_type(object_type)
    verified_name = name
    eff_ch: int | None = None
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        if otype == "program":
            eff_ch = adapter.resolve_active_channel(channel)
        if slot is None:
            if otype not in _PROBEABLE_OBJECT_TYPES:
                raise SafetyViolationError(
                    f"Cannot auto-allocate a verified-empty scratch slot for {otype!r} "
                    f"(occupancy probing is only supported for {sorted(_PROBEABLE_OBJECT_TYPES)}). "
                    "Pass an explicit slot >= 4096 with allow_overwrite_id=<slot>."
                )
            if first_empty_user:
                target_slot = adapter.find_first_empty_user_slot(otype)
                if otype == "program":
                    assert eff_ch is not None
                    adapter.commit_edit_buffer_program(
                        target_slot, name, channel=eff_ch, allow_overwrite_id=allow_overwrite_id
                    )
                else:
                    adapter.save_object_as(otype, target_slot, name, allow_overwrite_id=allow_overwrite_id)
            else:
                occupied: set[int] = set()
                for candidate in range(adapter.safety.scratch_id_min, adapter.safety.scratch_id_max + 1):
                    if adapter.is_slot_empty(otype, candidate):
                        break
                    occupied.add(candidate)
                target_slot = adapter.safety.allocate_scratch_slot(
                    occupied_ids=occupied, object_type=otype
                )
                try:
                    if otype == "program":
                        assert eff_ch is not None
                        adapter.commit_edit_buffer_program(
                            target_slot, name, channel=eff_ch, allow_overwrite_id=allow_overwrite_id
                        )
                    else:
                        adapter.save_object_as(otype, target_slot, name, allow_overwrite_id=allow_overwrite_id)
                finally:
                    adapter.safety.release_scratch_slot(target_slot, object_type=otype)
        else:
            _ensure_slot_checked(adapter, otype, slot, allow_overwrite_id=allow_overwrite_id)
            target_slot = slot
            if otype == "program":
                assert eff_ch is not None
                adapter.commit_edit_buffer_program(
                    target_slot, name, channel=eff_ch, allow_overwrite_id=allow_overwrite_id
                )
            else:
                adapter.save_object_as(otype, target_slot, name, allow_overwrite_id=allow_overwrite_id)

        if verify and otype in _PROBEABLE_OBJECT_TYPES:
            verified_name = adapter.verify_saved_object(otype, target_slot, settle_s=0.35)
        if select_after_save and otype == "program" and eff_ch is not None:
            adapter.select_program(target_slot, channel=eff_ch, use_native_sysex=True)

    return {
        "saved": True,
        "verified": bool(verify and otype in _PROBEABLE_OBJECT_TYPES),
        "selected": bool(select_after_save and otype == "program"),
        "channel": eff_ch,
        "object_type": otype,
        "slot": target_slot,
        "name": verified_name or name,
    }


@mcp.tool()
def kurzweil_scratch_delete(
    object_type: Literal["program", "multi", "fx_chain", "keymap", "song"],
    slot: int,
    allow_overwrite_id: int | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Delete a verified-safe User/scratch object (>= 4096).

    Strictly enforced by SafetyGuard: refuses Factory IDs (< 4096) unconditionally and refuses
    occupied User slots (or unprobeable types like keymap/song) unless allow_overwrite_id
    explicitly matches slot.
    """
    cfg = load_config()
    otype = _validate_object_type(object_type)
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        _ensure_slot_checked(adapter, otype, slot, allow_overwrite_id=allow_overwrite_id)
        adapter.delete_object(otype, slot, allow_delete_id=allow_overwrite_id)

    return {
        "deleted": True,
        "object_type": otype,
        "slot": slot,
    }


# ---------------------------------------------------------------------------
# Synchronized MIDI Playback + CoreAudio L/R Loopback Recording
# ---------------------------------------------------------------------------


@mcp.tool()
def kurzweil_play_and_record(
    notes: list[str] | None = None,
    note: str | None = None,
    sequence: list[dict[str, Any]] | None = None,
    velocity: int = 90,
    duration_s: float = 1.2,
    strum_ms: float = 0.0,
    channel: int = 0,
    output_wav: str | None = None,
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Play a MIDI note, chord, or timed sequence via USB MIDI and record synchronized stereo L/R audio back.

    Returns the saved WAV path plus peak_dbfs, rms_dbfs, snr_db, clipping, low_snr, and warnings.
    """
    _check_finite_range(duration_s, "duration_s", 0.0, MAX_MCP_DURATION_S, strict_lo=True)
    _check_finite_range(strum_ms, "strum_ms", 0.0, MAX_MCP_STRUM_MS)
    _check_int_range(velocity, "velocity", 1, 127)
    _check_int_range(channel, "channel", 0, 15)
    if notes is not None and len(notes) > MAX_MCP_NOTES:
        raise ValueError(f"Too many notes ({len(notes)}; max {MAX_MCP_NOTES}).")
    if sequence is not None and len(sequence) > MAX_MCP_SEQUENCE_EVENTS:
        raise ValueError(
            f"Sequence too long ({len(sequence)} events; max {MAX_MCP_SEQUENCE_EVENTS})."
        )

    cfg = load_config()
    dev, chans = _resolve_audio_settings(cfg, audio_device=audio_device, input_channels=input_channels)
    out_path = _resolve_mcp_path(
        output_wav if output_wav else Path("captures") / f"pc4_play_{int(time.time() * 1000)}.wav",
        must_exist=False,
        allowed_suffixes=(".wav",),
    )

    events: list[MidiEvent] = []
    if sequence:
        for idx, ev in enumerate(sequence):
            kind = str(ev.get("kind", "note_on"))
            if kind not in _ALLOWED_SEQUENCE_KINDS:
                raise ValueError(
                    f"Unsupported sequence event kind {kind!r} at index {idx}. "
                    f"Allowed: {sorted(_ALLOWED_SEQUENCE_KINDS)}"
                )
            ev_time = _check_finite_range(
                float(ev.get("time_s", 0.0)),
                f"sequence[{idx}].time_s",
                0.0,
                MAX_MCP_SEQUENCE_TIME_S,
            )
            d1 = ev.get("data1", 60)
            if kind in ("note_on", "note_off") and isinstance(d1, str):
                d1 = parse_note(d1)
            events.append(
                MidiEvent(
                    time_s=ev_time,
                    kind=cast(Any, kind),
                    channel=_check_int_range(int(ev.get("channel", channel)), f"sequence[{idx}].channel", 0, 15),
                    data1=int(d1),
                    data2=int(ev.get("data2", velocity if kind == "note_on" else 0)),
                )
            )

    engine = _create_capture_engine(dev, chans, cfg.audio.sample_rate)

    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        player = MidiPlayer(adapter.transport)

        if events:
            hold = max((e.time_s for e in events), default=duration_s)
            extra_kw: dict[str, Any] = (
                {"max_duration_s": MAX_MCP_SEQUENCE_TIME_S} if hold > MAX_MCP_DURATION_S else {}
            )
            captured = engine.record_with_midi(
                lambda: player.play_sequence(events, panic_on_exit=True),
                hold_s=hold,
                metadata={"mode": "sequence", "event_count": len(events)},
                **extra_kw,
            )
            stimulus_info: dict[str, Any] = {"mode": "sequence", "event_count": len(events)}
        elif notes and len(notes) > 1:
            parsed = [parse_note(n) for n in notes]
            hold = duration_s + (strum_ms / 1000.0) * max(0, len(parsed) - 1)
            if hold > MAX_MCP_SEQUENCE_TIME_S:
                raise ValueError(
                    f"Total chord hold duration ({hold:.2f}s) exceeds max {MAX_MCP_SEQUENCE_TIME_S}s."
                )
            extra_kw = (
                {"max_duration_s": MAX_MCP_SEQUENCE_TIME_S} if hold > MAX_MCP_DURATION_S else {}
            )
            captured = engine.record_with_midi(
                lambda: player.play_chord(
                    parsed,
                    velocity=velocity,
                    duration_s=duration_s,
                    strum_ms=strum_ms,
                    channel=channel,
                    panic_on_exit=True,
                ),
                hold_s=hold,
                metadata={"mode": "chord", "notes": notes, "midi_notes": parsed},
                **extra_kw,
            )
            stimulus_info = {"mode": "chord", "notes": notes, "midi_notes": parsed}
        else:
            single = note or (notes[0] if notes else "C4")
            midi_note = parse_note(single)
            captured = engine.record_with_midi(
                lambda: player.play_note(
                    midi_note,
                    velocity=velocity,
                    duration_s=duration_s,
                    channel=channel,
                    panic_on_exit=True,
                ),
                hold_s=duration_s,
                metadata={"mode": "note", "note": single, "midi_note": midi_note},
            )
            stimulus_info = {"mode": "note", "note": single, "midi_note": midi_note}

    saved = captured.save_wav(out_path)
    return {
        "audio_path": str(saved.resolve()),
        "stimulus": stimulus_info,
        **captured.summary_dict(),
    }


# ---------------------------------------------------------------------------
# Closed-Loop Song Tone Cloning Tools
# ---------------------------------------------------------------------------


@mcp.tool()
def kurzweil_clone_start(
    audio_file: str,
    session_dir: str | None = None,
    start: str | float | None = None,
    end: str | float | None = None,
    instrument: str = "synth",
    separate_backend: Literal["none", "auto", "roformer", "htdemucs_6s"] = "none",
    auto_slice_event: bool = True,
    max_probe_s: float = 1.8,
    sample_rate: int = 48000,
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
) -> dict[str, Any]:
    """Initialize a closed-loop tone cloning session from a song excerpt or isolated sample.

    Automatically slices the cleanest single chord/note event when `auto_slice_event=True`.
    Returns session_dir, target_wav_path, extracted MIDI stimulus, and full TimbreProfile JSON.
    """
    _check_int_range(sample_rate, "sample_rate", MIN_MCP_SAMPLE_RATE_HZ, MAX_MCP_SAMPLE_RATE_HZ)
    _check_finite_range(max_probe_s, "max_probe_s", 0.1, 10.0)
    cfg = load_config()
    dev, chans = _resolve_audio_settings(cfg, audio_device=audio_device, input_channels=input_channels)
    src = _resolve_mcp_path(audio_file, must_exist=True)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", src.stem) or "session"
    sdir = _resolve_mcp_path(
        session_dir if session_dir else Path("sessions") / f"{safe_stem}_{int(time.time())}",
        must_exist=False,
        is_dir=True,
    )
    start_s = parse_time_seconds(start)
    end_s = parse_time_seconds(end)

    session = CloningSession.create(
        sdir,
        src,
        start_s=start_s,
        end_s=end_s,
        separate_backend=separate_backend,
        target_instrument=instrument,
        sample_rate=sample_rate,
        audio_device=dev,
        input_channels=chans,
        auto_slice_event=auto_slice_event,
        max_probe_s=max_probe_s,
    )
    return {
        "session_dir": str(session.root.resolve()),
        "target_wav_path": session.config.target_wav_path,
        "audio_device": session.config.audio_device,
        "input_channels": list(session.config.input_channels),
        "stimulus": session.config.stimulus.model_dump(mode="json"),
        "target_profile": session.target_profile.model_dump(mode="json"),
    }


@mcp.tool()
def kurzweil_clone_iterate(
    session_dir: str,
    params: dict[str, float | int] | None = None,
    channel: int | None = None,
    layer: int = 1,
    label: str = "",
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Apply live Edit Buffer parameter updates on PC4, capture audio, and generate multimodal artifacts.

    Auto-detects the keyboard's active channel when `channel` is omitted.
    Returns exact file paths to iter_k_ab.wav, iter_k_compare.png, iter_k_metrics.json, and iter_k_pc4.wav
    so the AI assistant can inspect them directly via read_file.
    """
    if channel is not None:
        _check_int_range(channel, "channel", 0, 15)
    _check_int_range(layer, "layer", 1, 32)
    cfg = load_config()
    sdir = _resolve_mcp_path(session_dir, must_exist=False, is_dir=True)
    edits: dict[str, Any] = dict(params or {})
    if len(edits) > MAX_MCP_PARAM_SPECS:
        raise ValueError(f"Too many params ({len(edits)}; max {MAX_MCP_PARAM_SPECS}).")
    for k, v in edits.items():
        _validate_clone_param_key(k, layer=layer)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"Parameter {k!r} value must be finite, got {v!r}")
    session = _load_cloning_session(sdir)
    dev = audio_device or session.config.audio_device
    chans = (
        parse_input_channels(input_channels)
        if input_channels is not None
        else session.config.input_channels
    )
    engine = _create_capture_engine(dev, chans, session.config.sample_rate)

    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        eff_ch = adapter.resolve_active_channel(channel)

        def _apply_and_record(pdict: dict[str, Any], stim: MidiProbeStimulus) -> np.ndarray:
            apply_params_to_adapter(adapter, pdict, channel=eff_ch, layer=layer)
            return _play_stimulus_and_record(adapter, engine, stim, channel=eff_ch)

        record, report = session.run_single_iteration(edits, _apply_and_record, label=label)

    return {
        "session_dir": str(session.root.resolve()),
        "iteration": record.iteration,
        "similarity_score": record.similarity_score,
        "composite_loss": record.composite_loss,
        "params": record.params,
        "diagnostics": report.diagnostics,
        "feature_deltas": report.feature_deltas,
        "pc4_wav": record.artifacts.pc4_wav,
        "ab_wav": record.artifacts.ab_wav,
        "compare_png": record.artifacts.compare_png,
        "metrics_json": record.artifacts.metrics_json,
    }


@mcp.tool()
def kurzweil_clone_compare(
    session_dir: str,
    candidate_wav: str,
    label: str = "compare",
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare an existing candidate WAV against a cloning session's target and emit multimodal artifacts.

    Returns exact file paths to iter_k_ab.wav, iter_k_compare.png, iter_k_metrics.json, and iter_k_pc4.wav.
    """
    sdir = _resolve_mcp_path(session_dir, must_exist=False, is_dir=True)
    cand = _resolve_mcp_path(candidate_wav, must_exist=True)
    session = _load_cloning_session(sdir)
    audio, sr = load_audio(cand, target_sr=session.config.sample_rate)
    record, report = session.evaluate_candidate(
        audio,
        sample_rate=sr,
        params=params,
        phase="manual",
        label=label,
    )
    return {
        "session_dir": str(session.root.resolve()),
        "iteration": record.iteration,
        "similarity_score": record.similarity_score,
        "composite_loss": record.composite_loss,
        "diagnostics": report.diagnostics,
        "feature_deltas": report.feature_deltas,
        "losses": report.losses.model_dump(mode="json"),
        "pc4_wav": record.artifacts.pc4_wav,
        "ab_wav": record.artifacts.ab_wav,
        "compare_png": record.artifacts.compare_png,
        "metrics_json": record.artifacts.metrics_json,
    }


@mcp.tool()
def kurzweil_clone_optimize(
    session_dir: str,
    param_specs: list[dict[str, Any]],
    method: Literal["auto", "powell", "nelder_mead", "coordinate", "adaptive_coordinate", "optuna"] = "auto",
    max_trials: int = 20,
    fast_tail_s: float = 1.2,
    prune_dead_knobs: bool = True,
    patience: int = 6,
    channel: int | None = None,
    layer: int = 1,
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Run fast derivative-free optimization with persistent CoreAudio capture and cached fast loss.

    Each item in param_specs should have: {name, min_val, max_val, initial, integer (optional)}.
    Auto-detects the keyboard's active channel when `channel` is omitted.
    Returns best parameters, similarity score, pruned knobs, and exact paths to winning artifacts.
    """
    _check_int_range(max_trials, "max_trials", 1, MAX_MCP_TRIALS)
    _check_finite_range(fast_tail_s, "fast_tail_s", 0.2, 6.0)
    if channel is not None:
        _check_int_range(channel, "channel", 0, 15)
    _check_int_range(layer, "layer", 1, 32)
    if not param_specs or len(param_specs) > MAX_MCP_PARAM_SPECS:
        raise ValueError(
            f"param_specs must contain 1..{MAX_MCP_PARAM_SPECS} entries, got {len(param_specs)}."
        )
    cfg = load_config()
    sdir = _resolve_mcp_path(session_dir, must_exist=False, is_dir=True)
    specs = [ParameterSpec.model_validate(s) for s in param_specs]
    for spec in specs:
        _validate_clone_param_key(spec.name, layer=layer)
    session = _load_cloning_session(sdir)
    dev = audio_device or session.config.audio_device
    chans = (
        parse_input_channels(input_channels)
        if input_channels is not None
        else session.config.input_channels
    )
    engine = _create_capture_engine(dev, chans, session.config.sample_rate)

    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        eff_ch = adapter.resolve_active_channel(channel)
        with _open_capture_session(engine) as cap_sess:
            def _apply_and_record(pdict: dict[str, float], stim: MidiProbeStimulus) -> np.ndarray:
                apply_params_to_adapter(adapter, pdict, channel=eff_ch, layer=layer)
                return _play_stimulus_and_record(
                    adapter,
                    engine,
                    stim,
                    channel=eff_ch,
                    capture_session=cap_sess,
                    max_tail_s=fast_tail_s,
                )

            opt_res = session.optimize_parameters(
                specs,
                _apply_and_record,
                method=method,
                max_trials=max_trials,
                prune_dead_knobs=prune_dead_knobs,
                patience=patience,
            )
        apply_params_to_adapter(adapter, opt_res.best_params, channel=eff_ch, layer=layer)

    best_iter = session.best_iteration()
    return {
        "session_dir": str(session.root.resolve()),
        "method": opt_res.method,
        "num_trials": opt_res.num_trials,
        "best_params": opt_res.best_params,
        "best_loss": opt_res.best_loss,
        "best_similarity_score": opt_res.best_similarity_score,
        "pruned_params": opt_res.pruned_params,
        "stopped_early": opt_res.stopped_early,
        "pc4_wav": best_iter.artifacts.pc4_wav if best_iter else None,
        "ab_wav": best_iter.artifacts.ab_wav if best_iter else None,
        "compare_png": best_iter.artifacts.compare_png if best_iter else None,
        "metrics_json": best_iter.artifacts.metrics_json if best_iter else None,
    }


@mcp.tool()
def kurzweil_clone_auto(
    audio_file: str,
    session_dir: str | None = None,
    start: str | float | None = None,
    end: str | float | None = None,
    instrument: str = "ep",
    separate_backend: Literal["none", "auto", "roformer", "htdemucs_6s"] = "none",
    programs: list[int] | None = None,
    include_dx7_ep: bool = False,
    method: Literal["auto", "powell", "nelder_mead", "coordinate", "adaptive_coordinate", "optuna"] = "auto",
    max_trials: int = 15,
    fast_tail_s: float = 1.2,
    max_probe_s: float = 1.6,
    verify: bool = True,
    save_name: str | None = None,
    save_slot: int | None = None,
    allow_overwrite_id: int | None = None,
    channel: int | None = None,
    layer: int = 1,
    sample_rate: int = 48000,
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """One-shot fast closed-loop cloning pipeline (single process, persistent audio stream, verified save).

    Runs Stage 0 single-event auto-slice -> Phase A fast audition (PC4 programs + optional DX7 6-op FM EP
    template) -> Phase C sensitivity-screened optimization -> Phase D register/velocity verify ->
    optional verified Flash save + auto-select on the keyboard.
    """
    _check_int_range(max_trials, "max_trials", 1, MAX_MCP_TRIALS)
    _check_int_range(sample_rate, "sample_rate", MIN_MCP_SAMPLE_RATE_HZ, MAX_MCP_SAMPLE_RATE_HZ)
    _check_finite_range(fast_tail_s, "fast_tail_s", 0.2, 6.0)
    _check_finite_range(max_probe_s, "max_probe_s", 0.2, 6.0)
    if channel is not None:
        _check_int_range(channel, "channel", 0, 15)
    _check_int_range(layer, "layer", 1, 32)

    cfg = load_config()
    dev, chans = _resolve_audio_settings(cfg, audio_device=audio_device, input_channels=input_channels)
    src = _resolve_mcp_path(audio_file, must_exist=True)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]", "_", src.stem) or "session"
    sdir = _resolve_mcp_path(
        session_dir if session_dir else Path("sessions") / f"{safe_stem}_auto_{int(time.time())}",
        must_exist=False,
        is_dir=True,
    )
    t_start = time.perf_counter()
    session = CloningSession.create(
        sdir,
        src,
        start_s=parse_time_seconds(start),
        end_s=parse_time_seconds(end),
        separate_backend=separate_backend,
        target_instrument=instrument,
        sample_rate=sample_rate,
        audio_device=dev,
        input_channels=chans,
        auto_slice_event=True,
        max_probe_s=max_probe_s,
    )
    engine = _create_capture_engine(dev, chans, session.config.sample_rate)
    saved_info: dict[str, Any] | None = None

    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        eff_ch = adapter.resolve_active_channel(channel)
        player = MidiPlayer(adapter.transport)

        with _open_capture_session(engine) as cap_sess:
            audition_res = None
            best_source: Literal["program", "dx7_fm_ep"] = "program"
            best_prog_id: int | None = None
            best_seed_sim = -1.0

            if programs:
                candidates = [(int(pid), f"Program_{int(pid)}") for pid in programs]

                def _sel_rec(pid: int, stim: MidiProbeStimulus) -> np.ndarray:
                    adapter.select_program(pid, channel=eff_ch, use_native_sysex=True)
                    return _play_stimulus_and_record(
                        adapter, engine, stim, channel=eff_ch, capture_session=cap_sess, max_tail_s=fast_tail_s
                    )

                audition_res = session.audition_factory_programs(
                    candidates, _sel_rec, generate_all_artifacts=False
                )
                if audition_res.best_program_id is not None:
                    best_prog_id = audition_res.best_program_id
                    best_seed_sim = audition_res.best_similarity_score

            if include_dx7_ep:
                pre_eb_name: str | None = None
                try:
                    pre_eb_name = adapter.read_edit_buffer(channel=eff_ch).name
                except Exception:
                    pre_eb_name = None

                dx7_name = (save_name or "CLONE FMEP")[:10]
                vced = build_fm_ep_vced(name=dx7_name, channel=eff_ch)
                adapter.send_dx7_sysex(vced)
                time.sleep(0.05)

                dx7_accepted = True
                try:
                    post_eb = adapter.read_edit_buffer(channel=eff_ch)
                    if pre_eb_name is not None and post_eb.name == pre_eb_name and post_eb.name != dx7_name.strip():
                        dx7_accepted = False
                except Exception:
                    pass

                if dx7_accepted:
                    dx7_audio = _play_stimulus_and_record(
                        adapter, engine, session.config.stimulus, channel=eff_ch, capture_session=cap_sess, max_tail_s=fast_tail_s
                    )
                    _, dx7_sim, _ = compute_fast_loss(
                        session.precomputed_target, dx7_audio, session.config.sample_rate
                    )
                    if dx7_sim > best_seed_sim:
                        best_source = "dx7_fm_ep"
                        best_seed_sim = dx7_sim
                        best_prog_id = None
                    elif best_prog_id is not None:
                        adapter.select_program(best_prog_id, channel=eff_ch, use_native_sysex=True)
                elif best_prog_id is not None:
                    adapter.select_program(best_prog_id, channel=eff_ch, use_native_sysex=True)

            if best_source == "dx7_fm_ep":
                specs = list(FM_EP_PARAM_SPECS)
            else:
                specs = [
                    ParameterSpec(name="cutoff", min_val=20.0, max_val=120.0, initial=76.0, integer=True),
                    ParameterSpec(name="resonance", min_val=10.0, max_val=100.0, initial=55.0, integer=True),
                    ParameterSpec(name="release", min_val=20.0, max_val=120.0, initial=80.0, integer=True),
                    ParameterSpec(name="reverb_mix", min_val=15.0, max_val=125.0, initial=85.0, integer=True),
                    ParameterSpec(name="chorus_mix", min_val=10.0, max_val=115.0, initial=70.0, integer=True),
                ]

            if best_source == "program" and best_prog_id is not None:
                adapter.select_program(best_prog_id, channel=eff_ch, use_native_sysex=True)

            def _opt_rec(pdict: dict[str, float], stim: MidiProbeStimulus) -> np.ndarray:
                apply_params_to_adapter(
                    adapter, pdict, channel=eff_ch, layer=layer, fm_patch_name=(save_name or "CLONE FMEP")
                )
                return _play_stimulus_and_record(
                    adapter, engine, stim, channel=eff_ch, capture_session=cap_sess, max_tail_s=fast_tail_s
                )

            opt_res = session.optimize_parameters(
                specs, _opt_rec, method=method, max_trials=max_trials, prune_dead_knobs=True, patience=6
            )
            apply_params_to_adapter(
                adapter, opt_res.best_params, channel=eff_ch, layer=layer, fm_patch_name=(save_name or "CLONE FMEP")
            )

            verify_res = None
            if verify:
                def _play_cell(midi_note: int, vel: int, dur: float) -> np.ndarray:
                    def _trig() -> None:
                        player.play_note(midi_note, velocity=vel, duration_s=dur, channel=eff_ch)

                    if cap_sess is not None:
                        adapter.send_cc(eff_ch, 120, 0)
                        cap = cap_sess.record_event(_trig, hold_s=dur, max_tail_s=0.9)
                    else:
                        cap = engine.record_with_midi(_trig, hold_s=dur)
                    return cap.to_stereo()

                verify_res = session.verify_register_velocity(
                    _play_cell, notes=(48, 60, 72), velocities=(55, 110), duration_s=0.55
                )

        if save_name:
            saved_slot, verified_name, used_ch = adapter.save_program_to_user_slot(
                save_slot,
                save_name,
                channel=eff_ch,
                allow_overwrite_id=allow_overwrite_id,
                select_after_save=True,
                verify=True,
            )
            saved_info = {
                "slot": saved_slot,
                "name": verified_name,
                "channel": used_ch,
                "verified": True,
                "selected": True,
            }

    best_iter = session.best_iteration()
    return {
        "session_dir": str(session.root.resolve()),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "best_source": best_source,
        "best_program_id": best_prog_id,
        "method": opt_res.method,
        "num_trials": opt_res.num_trials,
        "pruned_params": opt_res.pruned_params,
        "stopped_early": opt_res.stopped_early,
        "best_params": opt_res.best_params,
        "best_loss": opt_res.best_loss,
        "best_similarity_score": opt_res.best_similarity_score,
        "pc4_wav": best_iter.artifacts.pc4_wav if best_iter else None,
        "ab_wav": best_iter.artifacts.ab_wav if best_iter else None,
        "compare_png": best_iter.artifacts.compare_png if best_iter else None,
        "metrics_json": best_iter.artifacts.metrics_json if best_iter else None,
        "verification": verify_res.model_dump(mode="json") if verify_res else None,
        "saved_program": saved_info,
    }


def main() -> None:
    """Entry point for the `kurzweil-mcp` stdio MCP server."""
    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    main()
