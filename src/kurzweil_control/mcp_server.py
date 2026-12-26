"""MCP Server (`kurzweil-mcp`) exposing safety-guarded Kurzweil PC4 tools to AI assistants."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # pragma: no cover - mcp 1.x compatibility
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[attr-defined,no-redef]

from kurzweil_control.audio.capture import AudioCaptureEngine
from kurzweil_control.audio.devices import (
    AudioDeviceInfo,
    InputProbeResult,
    list_audio_devices,
    parse_input_channels,
    probe_inputs,
)
from kurzweil_control.cli import (
    _load_cloning_session,
    apply_param_to_adapter,
    normalize_edit_path,
    parse_time_seconds,
)
from kurzweil_control.cloning.isolate import MidiProbeStimulus, load_audio
from kurzweil_control.cloning.loop import CloningSession
from kurzweil_control.cloning.optimizer import ParameterSpec
from kurzweil_control.config import AppConfig, load_config
from kurzweil_control.midi.player import MidiEvent, MidiPlayer, parse_note
from kurzweil_control.midi.transport import RtMidiTransport
from kurzweil_control.protocol.base import ObjectType, SynthMode
from kurzweil_control.protocol.dx7_fm import decode_dx7_syx
from kurzweil_control.protocol.pc4 import PC4Adapter
from kurzweil_control.protocol.safety import (
    OccupiedSlotError,
    SafetyGuard,
    SafetyViolationError,
)

_VALID_OBJECT_TYPES: frozenset[str] = frozenset({"program", "multi", "fx_chain", "keymap", "song"})
_PROBEABLE_OBJECT_TYPES: frozenset[str] = frozenset({"program", "multi", "fx_chain"})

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
    """Scan and list Factory or User objects in the specified ID range."""
    cfg = load_config()
    otype = _validate_object_type(object_type)
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        items = adapter.list_objects(otype, user_only=user_only, id_start=id_start, id_end=id_end)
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
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Modify a live Edit Buffer parameter via Kurzweil CC 110-119 NRPN or KSA (volatile, zero flash wear)."""
    cfg = load_config()
    resolved = normalize_edit_path(param_path, layer=layer)
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        if use_ksa:
            from kurzweil_control.protocol.pc4_opcodes import parse_nrpn_path

            addr = parse_nrpn_path(resolved, layer=layer)
            adapter.set_edit_param_ksa(
                ksa_prefix,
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
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Validate and transmit a Yamaha DX7 VCED (163B) or VMEM (4104B) .syx file to the PC4."""
    cfg = load_config()
    path = Path(syx_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"DX7 SysEx file not found: {path}")
    raw = path.read_bytes()
    patches = decode_dx7_syx(raw, verify_checksum=verify_checksum)
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        adapter.send_dx7_sysex(raw, verify_checksum=verify_checksum)
    return {
        "syx_path": str(path.resolve()),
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
    allow_overwrite_id: int | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Save active Edit Buffer object to a verified-empty scratch/User slot (>= 4096).

    Strictly enforced by SafetyGuard: refuses Factory IDs (< 4096) unconditionally and refuses
    occupied User slots (or unprobeable types like keymap/song) unless allow_overwrite_id
    explicitly matches slot.
    """
    cfg = load_config()
    otype = _validate_object_type(object_type)
    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        if slot is None:
            if otype not in _PROBEABLE_OBJECT_TYPES:
                raise SafetyViolationError(
                    f"Cannot auto-allocate a verified-empty scratch slot for {otype!r} "
                    f"(occupancy probing is only supported for {sorted(_PROBEABLE_OBJECT_TYPES)}). "
                    "Pass an explicit slot >= 4096 with allow_overwrite_id=<slot>."
                )
            occupied: set[int] = set()
            for candidate in range(adapter.safety.scratch_id_min, adapter.safety.scratch_id_max + 1):
                if adapter.is_slot_empty(otype, candidate):
                    break
                occupied.add(candidate)
            target_slot = adapter.safety.allocate_scratch_slot(occupied_ids=occupied)
            try:
                adapter.save_object_as(otype, target_slot, name, allow_overwrite_id=allow_overwrite_id)
            finally:
                adapter.safety.release_scratch_slot(target_slot)
        else:
            _ensure_slot_checked(adapter, otype, slot, allow_overwrite_id=allow_overwrite_id)
            target_slot = slot
            adapter.save_object_as(otype, target_slot, name, allow_overwrite_id=allow_overwrite_id)

    return {
        "saved": True,
        "object_type": otype,
        "slot": target_slot,
        "name": name,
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
    cfg = load_config()
    dev, chans = _resolve_audio_settings(cfg, audio_device=audio_device, input_channels=input_channels)
    engine = _create_capture_engine(dev, chans, cfg.audio.sample_rate)

    out_path = (
        Path(output_wav).expanduser()
        if output_wav
        else Path("captures") / f"pc4_play_{int(time.time() * 1000)}.wav"
    )

    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        player = MidiPlayer(adapter.transport)

        if sequence:
            events: list[MidiEvent] = []
            for ev in sequence:
                kind = ev.get("kind", "note_on")
                d1 = ev.get("data1", 60)
                if kind in ("note_on", "note_off") and isinstance(d1, str):
                    d1 = parse_note(d1)
                events.append(
                    MidiEvent(
                        time_s=float(ev.get("time_s", 0.0)),
                        kind=kind,
                        channel=int(ev.get("channel", channel)),
                        data1=int(d1),
                        data2=int(ev.get("data2", velocity if kind == "note_on" else 0)),
                    )
                )
            hold = max((e.time_s for e in events), default=duration_s)
            captured = engine.record_with_midi(
                lambda: player.play_sequence(events, panic_on_exit=True),
                hold_s=hold,
                metadata={"mode": "sequence", "event_count": len(events)},
            )
            stimulus_info: dict[str, Any] = {"mode": "sequence", "event_count": len(events)}
        elif notes and len(notes) > 1:
            parsed = [parse_note(n) for n in notes]
            hold = duration_s + (strum_ms / 1000.0) * max(0, len(parsed) - 1)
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
    sample_rate: int = 48000,
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
) -> dict[str, Any]:
    """Initialize a closed-loop tone cloning session from a song excerpt or isolated sample.

    Returns session_dir, target_wav_path, extracted MIDI stimulus, and full TimbreProfile JSON.
    """
    cfg = load_config()
    dev, chans = _resolve_audio_settings(cfg, audio_device=audio_device, input_channels=input_channels)
    src = Path(audio_file).expanduser()
    sdir = Path(session_dir).expanduser() if session_dir else Path("sessions") / f"{src.stem}_{int(time.time())}"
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
    channel: int = 0,
    layer: int = 1,
    label: str = "",
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Apply live Edit Buffer parameter updates on PC4, capture audio, and generate multimodal artifacts.

    Returns exact file paths to iter_k_ab.wav, iter_k_compare.png, iter_k_metrics.json, and iter_k_pc4.wav
    so the AI assistant can inspect them directly via read_file.
    """
    cfg = load_config()
    session = _load_cloning_session(session_dir)
    dev = audio_device or session.config.audio_device
    chans = (
        parse_input_channels(input_channels)
        if input_channels is not None
        else session.config.input_channels
    )
    engine = _create_capture_engine(dev, chans, session.config.sample_rate)
    edits: dict[str, Any] = dict(params or {})

    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        def _apply_and_record(pdict: dict[str, Any], stim: MidiProbeStimulus) -> np.ndarray:
            for k, v in pdict.items():
                apply_param_to_adapter(adapter, k, v, channel=channel, layer=layer)
            return _play_stimulus_and_record(adapter, engine, stim, channel=channel)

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
    session = _load_cloning_session(session_dir)
    audio, sr = load_audio(Path(candidate_wav).expanduser(), target_sr=session.config.sample_rate)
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
    method: Literal["powell", "nelder_mead", "coordinate", "optuna"] = "powell",
    max_trials: int = 20,
    channel: int = 0,
    layer: int = 1,
    audio_device: str | None = None,
    input_channels: str | list[int] | None = None,
    midi_port: str | None = None,
    sysex_id: int | None = None,
) -> dict[str, Any]:
    """Run automated derivative-free optimization (Powell/Nelder-Mead/Coordinate/Optuna) on live PC4 audio.

    Each item in param_specs should have: {name, min_val, max_val, initial, integer (optional)}.
    Returns best parameters, similarity score, and exact paths to the winning iteration's multimodal artifacts.
    """
    cfg = load_config()
    session = _load_cloning_session(session_dir)
    specs = [ParameterSpec.model_validate(s) for s in param_specs]
    dev = audio_device or session.config.audio_device
    chans = (
        parse_input_channels(input_channels)
        if input_channels is not None
        else session.config.input_channels
    )
    engine = _create_capture_engine(dev, chans, session.config.sample_rate)

    with _open_adapter(midi_port, sysex_id=sysex_id, config=cfg) as adapter:
        def _apply_and_record(pdict: dict[str, float], stim: MidiProbeStimulus) -> np.ndarray:
            for k, v in pdict.items():
                apply_param_to_adapter(adapter, k, v, channel=channel, layer=layer)
            return _play_stimulus_and_record(adapter, engine, stim, channel=channel)

        opt_res = session.optimize_parameters(
            specs, _apply_and_record, method=method, max_trials=max_trials
        )

    best_iter = session.best_iteration()
    return {
        "session_dir": str(session.root.resolve()),
        "method": opt_res.method,
        "num_trials": opt_res.num_trials,
        "best_params": opt_res.best_params,
        "best_loss": opt_res.best_loss,
        "best_similarity_score": opt_res.best_similarity_score,
        "pc4_wav": best_iter.artifacts.pc4_wav if best_iter else None,
        "ab_wav": best_iter.artifacts.ab_wav if best_iter else None,
        "compare_png": best_iter.artifacts.compare_png if best_iter else None,
        "metrics_json": best_iter.artifacts.metrics_json if best_iter else None,
    }


def main() -> None:
    """Entry point for the `kurzweil-mcp` stdio MCP server."""
    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    main()
