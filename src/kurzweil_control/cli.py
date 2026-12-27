"""Typer + Rich CLI (`kurzweil`) for Kurzweil PC4 control, audio feedback, and tone cloning."""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import numpy as np
import soundfile as sf
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from kurzweil_control.audio.capture import (
    AudioCaptureEngine,
    CapturedAudio,
    PersistentCaptureSession,
)
from kurzweil_control.audio.devices import (
    AudioDeviceInfo,
    InputProbeResult,
    list_audio_devices,
    parse_input_channels,
    probe_inputs,
)
from kurzweil_control.cloning.fm_ep import (
    FM_EP_PARAM_SPECS,
    build_fm_ep_vced,
    is_fm_ep_param,
)
from kurzweil_control.cloning.isolate import MidiProbeStimulus, load_audio
from kurzweil_control.cloning.loop import AutoCloneResult, CloningSession
from kurzweil_control.cloning.optimizer import ParameterSpec
from kurzweil_control.config import (
    AppConfig,
    default_config_path,
    load_config,
    parse_channel_spec,
    save_config,
)
from kurzweil_control.midi.player import MidiPlayer, parse_note
from kurzweil_control.midi.transport import RtMidiTransport
from kurzweil_control.protocol.base import ObjectType, SynthMode
from kurzweil_control.protocol.dx7_fm import VMEM_TOTAL_SIZE, decode_dx7_syx
from kurzweil_control.protocol.pc4 import PC4Adapter
from kurzweil_control.protocol.safety import (
    OccupiedSlotError,
    SafetyGuard,
    SafetyViolationError,
)
from kurzweil_control.protocol.sniffer import MidiSnifferBridge

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="kurzweil",
    help=(
        "Programmatic USB-MIDI/SysEx control, V.A.S.T./FM/FX/Multi synthesis, "
        "CoreAudio feedback, and closed-loop tone cloning for Kurzweil synthesizers."
    ),
    no_args_is_help=True,
)
config_app = typer.Typer(help="View and update persistent kurzweil-control configuration.", no_args_is_help=True)
mode_app = typer.Typer(help="Switch Kurzweil synthesizer operating mode.", no_args_is_help=True)
program_app = typer.Typer(help="Select, inspect, and list Programs.", no_args_is_help=True)
multi_app = typer.Typer(help="Select, inspect, and list Multis.", no_args_is_help=True)
fx_app = typer.Typer(help="Inspect and list FX Chains.", no_args_is_help=True)
edit_app = typer.Typer(help="Real-time volatile Edit Buffer parameter & MIDI CC editing.", no_args_is_help=True)
scratch_app = typer.Typer(help="Safety-guarded User/scratch slot save & delete operations.", no_args_is_help=True)
fm_app = typer.Typer(help="6-op FM synthesis & Yamaha DX7 .syx import tools.", no_args_is_help=True)
play_app = typer.Typer(help="MIDI validation playback with optional synchronized audio recording.", no_args_is_help=True)
audio_app = typer.Typer(help="CoreAudio interface discovery, input probing, and direct recording.", no_args_is_help=True)
clone_app = typer.Typer(help="Closed-loop hardware-in-the-loop (HIL) song tone cloning.", no_args_is_help=True)
protocol_app = typer.Typer(help="Passive MIDI/SysEx protocol inspection utilities.", no_args_is_help=True)

app.add_typer(config_app, name="config")
app.add_typer(mode_app, name="mode")
app.add_typer(program_app, name="program")
app.add_typer(multi_app, name="multi")
app.add_typer(fx_app, name="fx")
app.add_typer(edit_app, name="edit")
app.add_typer(scratch_app, name="scratch")
app.add_typer(fm_app, name="fm")
app.add_typer(play_app, name="play")
app.add_typer(audio_app, name="audio")
app.add_typer(clone_app, name="clone")
app.add_typer(protocol_app, name="protocol")

# Common MIDI CC shorthands for tone cloning continuous knobs
FRIENDLY_CC_MAP: dict[str, int] = {
    "mod_wheel": 1,
    "volume": 7,
    "pan": 10,
    "expression": 11,
    "resonance": 71,
    "timbre": 71,
    "release": 72,
    "attack": 73,
    "cutoff": 74,
    "brightness": 74,
    "decay": 75,
    "env_decay": 75,
    "vibrato_rate": 76,
    "vibrato_depth": 77,
    "reverb_mix": 91,
    "chorus_mix": 93,
}

_VALID_OBJECT_TYPES: frozenset[str] = frozenset({"program", "multi", "fx_chain", "keymap", "song"})
_PROBEABLE_OBJECT_TYPES: frozenset[str] = frozenset({"program", "multi", "fx_chain"})
_DEFAULT_SNIFF_LOG = Path("captures/pc4_sniff.jsonl")

MAX_DURATION_S = 60.0
MAX_STRUM_MS = 5000.0
MAX_NOTES_COUNT = 32
MAX_PARAM_SPECS = 32
MAX_LIST_SPAN = 512
MIN_SAMPLE_RATE_HZ = 8000
MAX_SAMPLE_RATE_HZ = 192000


def _validate_finite_float(
    value: float,
    name: str,
    *,
    min_val: float = 0.0,
    max_val: float = MAX_DURATION_S,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strict_min:
        if val <= min_val or val > max_val:
            raise ValueError(f"{name} must be in ({min_val}, {max_val}], got {val}")
    elif val < min_val or val > max_val:
        raise ValueError(f"{name} must be in [{min_val}, {max_val}], got {val}")
    return val


def _resolve_list_bounds(
    cfg: AppConfig,
    id_start: int | None,
    id_end: int | None,
    *,
    user_only: bool,
    max_span: int = MAX_LIST_SPAN,
    allow_large_scan: bool = False,
) -> tuple[int, int]:
    if id_start is not None and (isinstance(id_start, bool) or not 0 <= id_start <= 16383):
        raise ValueError(f"id_start must be in 0..16383, got {id_start!r}")
    if id_end is not None and (isinstance(id_end, bool) or not 0 <= id_end <= 16383):
        raise ValueError(f"id_end must be in 0..16383, got {id_end!r}")

    start = cfg.safety.factory_id_limit if (id_start is None and user_only) else (1 if id_start is None else id_start)
    if user_only and start < cfg.safety.factory_id_limit:
        start = cfg.safety.factory_id_limit

    if id_end is None:
        if user_only:
            end = (
                cfg.safety.scratch_id_max
                if allow_large_scan
                else min(start + max_span - 1, cfg.safety.scratch_id_max)
            )
        else:
            end = min(start + 127, cfg.safety.factory_id_limit - 1)
    else:
        end = id_end

    if end < start:
        raise ValueError(f"id_end ({end}) must be >= id_start ({start})")
    if not allow_large_scan and (end - start + 1) > max_span:
        raise ValueError(
            f"Scan range {start}..{end} ({end - start + 1} IDs) exceeds max {max_span}. "
            "Narrow --start/--end or pass --allow-large-scan."
        )
    return start, end


@dataclass
class CliRuntime:
    """Resolved global CLI options merged over persisted AppConfig."""

    config: AppConfig
    midi_port: str
    sysex_id: int
    audio_device: str
    input_channels: tuple[int, ...]
    as_json: bool = False
    audio_device_explicit: bool = False
    input_channels_explicit: bool = False


def _emit_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


def _fail(message: str, code: int = 1) -> None:
    err_console.print(f"[bold red]Error:[/bold red] {message}")
    raise typer.Exit(code=code)


def parse_time_seconds(spec: str | float | int | None) -> float | None:
    """Parse seconds ('42.5') or timestamp ('0:42', '1:05.5', '0:01:05') into float seconds."""
    if spec is None:
        return None
    if isinstance(spec, bool):
        raise ValueError(f"Timestamp cannot be a boolean: {spec!r}")
    if isinstance(spec, (int, float)):
        val = float(spec)
        if not math.isfinite(val) or val < 0:
            raise ValueError(f"Timestamp must be finite and >= 0, got {val}")
        return val
    text = spec.strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        if len(parts) == 1:
            val = float(parts[0])
        elif len(parts) == 2:
            val = int(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            val = int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        else:
            raise ValueError(f"Invalid timestamp: {spec!r}")
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp {spec!r} (expected seconds or MM:SS)") from exc
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"Timestamp must be finite and >= 0, got {spec!r}")
    return val


def normalize_edit_path(path: str, *, layer: int = 1) -> str:
    """Normalize dotted `<space>.<sub>.<page>.<param>` paths to `nrpn:...` format."""
    text = path.strip()
    lower = text.lower()
    if lower.startswith("nrpn:") or lower in {"system.mode", "vast.alg.enter", "vast.alg.save"}:
        return text
    parts = text.split(".")
    if len(parts) == 4:
        try:
            space, sub, page, param = (int(p, 0) for p in parts)
        except ValueError:
            return text
        if not 0 <= param <= 16383:
            raise ValueError(f"NRPN param index must be 0..16383, got {param}")
        param_hi = (param >> 7) & 0x7F
        param_lo = param & 0x7F
        return f"nrpn:{space}:{sub}:{page}:{param_hi}:{param_lo}"
    if len(parts) == 5:
        try:
            space, sub, page, hi, lo = (int(p, 0) for p in parts)
        except ValueError:
            return text
        return f"nrpn:{space}:{sub}:{page}:{hi}:{lo}"
    return text


def apply_param_to_adapter(
    adapter: PC4Adapter,
    key: str,
    value: float | int,
    *,
    channel: int = 0,
    layer: int = 1,
) -> None:
    """Apply a parameter update (friendly knob name, 'cc:<num>', 'program_id', 'fm_*', or NRPN path)."""
    clean = key.strip()
    lower = clean.lower()
    int_val = int(round(float(value)))

    if lower == "program_id":
        adapter.select_program(int_val, channel=channel, use_native_sysex=True)
        return
    if is_fm_ep_param(lower):
        vced = build_fm_ep_vced({lower: float(value)}, channel=channel)
        adapter.send_dx7_sysex(vced)
        return
    if lower.startswith("cc:"):
        cc_num = int(lower.split(":", 1)[1], 0)
        adapter.send_cc(channel, cc_num, max(0, min(127, int_val)))
        return
    if lower in FRIENDLY_CC_MAP:
        adapter.send_cc(channel, FRIENDLY_CC_MAP[lower], max(0, min(127, int_val)))
        return
    resolved = normalize_edit_path(clean, layer=layer)
    adapter.set_edit_param(resolved, int_val, layer=layer, channel=channel)


def apply_params_to_adapter(
    adapter: PC4Adapter,
    params: dict[str, Any],
    *,
    channel: int = 0,
    layer: int = 1,
    fm_patch_name: str = "CLONE FMEP",
) -> None:
    """Apply a dict of parameter updates, batching all `fm_*` knobs into one 163B DX7 VCED SysEx."""
    fm_knobs: dict[str, float] = {}
    other_knobs: dict[str, Any] = {}
    for k, v in params.items():
        if is_fm_ep_param(k):
            fm_knobs[k.strip().lower()] = float(v)
        else:
            other_knobs[k] = v

    if fm_knobs:
        vced = build_fm_ep_vced(fm_knobs, name=fm_patch_name, channel=channel)
        adapter.send_dx7_sysex(vced)
    for k, v in other_knobs.items():
        apply_param_to_adapter(adapter, k, v, channel=channel, layer=layer)


@contextmanager
def _open_capture_session(
    engine: AudioCaptureEngine,
    *,
    pre_roll_s: float = 0.15,
) -> Iterator[PersistentCaptureSession | None]:
    """Open a PersistentCaptureSession when supported by the capture engine (else yield None)."""
    session_fn = getattr(engine, "session", None)
    if callable(session_fn):
        with session_fn(pre_roll_s=pre_roll_s) as cap_sess:
            yield cap_sess
    else:
        yield None


def _validate_object_type(obj_type: str) -> ObjectType:
    norm = obj_type.strip().lower().replace("-", "_")
    if norm not in _VALID_OBJECT_TYPES:
        raise ValueError(
            f"Unsupported object type {obj_type!r}. Choose from: {sorted(_VALID_OBJECT_TYPES)}"
        )
    return cast(ObjectType, norm)


# ---------------------------------------------------------------------------
# Hardware Factory Hooks (cleanly overridable in unit tests)
# ---------------------------------------------------------------------------


@contextmanager
def open_adapter(
    midi_port: str,
    *,
    sysex_id: int = 0,
    config: AppConfig | None = None,
) -> Iterator[PC4Adapter]:
    """Open a USB MIDI transport and yield a safety-guarded PC4Adapter."""
    cfg = config or load_config()
    transport = RtMidiTransport(midi_port)
    safety = SafetyGuard(config=cfg.safety)
    with transport:
        yield PC4Adapter(transport, device_id=sysex_id, safety=safety)


def create_capture_engine(
    device: str | int | None,
    input_channels: str | Sequence[int],
    sample_rate: int | Literal["auto"] = "auto",
) -> AudioCaptureEngine:
    """Instantiate an AudioCaptureEngine for synchronized CoreAudio L/R loopback."""
    return AudioCaptureEngine(
        device=device,
        input_channels=input_channels,
        sample_rate=sample_rate,
    )


def _list_audio_devices_hook(input_only: bool = False) -> list[AudioDeviceInfo]:
    return list_audio_devices(input_only=input_only)


def _probe_inputs_hook(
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


def _load_cloning_session(session_dir: Path | str) -> CloningSession:
    """Load an existing CloningSession or raise a clear FileNotFoundError."""
    root = Path(session_dir).expanduser()
    if not (root / "session.json").is_file():
        raise FileNotFoundError(
            f"Cloning session not found at {root} (missing session.json). "
            "Run 'kurzweil clone start' first."
        )
    return CloningSession(root)


def _get_runtime(
    ctx: typer.Context,
    *,
    midi_port: str | None = None,
    sysex_id: int | None = None,
    audio_device: str | None = None,
    input_channels: str | None = None,
    as_json: bool = False,
) -> CliRuntime:
    base = ctx.obj if isinstance(ctx.obj, CliRuntime) else None
    cfg = base.config if base is not None else load_config()
    eff_midi = midi_port or (base.midi_port if base else cfg.midi.port)
    eff_sysex = sysex_id if sysex_id is not None else (base.sysex_id if base else cfg.midi.sysex_device_id)
    eff_audio = audio_device or (base.audio_device if base else cfg.audio.device)
    if input_channels is not None:
        try:
            eff_channels = parse_input_channels(input_channels)
        except ValueError as exc:
            _fail(str(exc), code=2)
            raise AssertionError("unreachable") from exc
    elif base is not None:
        eff_channels = base.input_channels
    else:
        eff_channels = cfg.audio.input_channels
    eff_json = bool(as_json or (base.as_json if base else False))
    return CliRuntime(
        config=cfg,
        midi_port=eff_midi,
        sysex_id=eff_sysex,
        audio_device=eff_audio,
        input_channels=eff_channels,
        as_json=eff_json,
        audio_device_explicit=bool(
            audio_device is not None or (base.audio_device_explicit if base else False)
        ),
        input_channels_explicit=bool(
            input_channels is not None or (base.input_channels_explicit if base else False)
        ),
    )


def _parse_int_list(spec: str | None) -> list[int]:
    if not spec:
        return []
    return [int(p.strip()) for p in spec.split(",") if p.strip()]


def _play_stimulus_and_record(
    adapter: PC4Adapter,
    engine: AudioCaptureEngine,
    stimulus: MidiProbeStimulus,
    *,
    channel: int = 0,
    capture_session: PersistentCaptureSession | None = None,
    max_tail_s: float | None = None,
) -> np.ndarray:
    """Trigger a MidiProbeStimulus on the PC4 and capture aligned stereo L/R audio back."""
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
        # Clear any lingering reverb/release tail before back-to-back persistent capture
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


def _parse_param_spec(spec: str) -> ParameterSpec:
    """Parse 'name' or 'name:min:max:initial' into a ParameterSpec."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) == 1:
        name = parts[0]
        return ParameterSpec(name=name, min_val=0.0, max_val=127.0, initial=64.0, integer=True)
    if len(parts) == 3:
        name = parts[0]
        lo, hi = float(parts[1]), float(parts[2])
        return ParameterSpec(name=name, min_val=lo, max_val=hi, initial=round(0.5 * (lo + hi)), integer=True)
    if len(parts) == 4:
        name = parts[0]
        lo, hi, init = float(parts[1]), float(parts[2]), float(parts[3])
        return ParameterSpec(name=name, min_val=lo, max_val=hi, initial=init, integer=True)
    raise ValueError(
        f"Invalid parameter spec {spec!r}. Expected 'name' or 'name:min:max:initial'."
    )


# ---------------------------------------------------------------------------
# Root Callback & Status Command
# ---------------------------------------------------------------------------


@app.callback()
def main_callback(
    ctx: typer.Context,
    midi_port: str | None = typer.Option(None, "--midi-port", help="USB MIDI port name or index (default from config)."),
    audio_device: str | None = typer.Option(None, "--audio-device", help="CoreAudio input device name or index."),
    input_channels: str | None = typer.Option(None, "--input-channels", help="1-indexed L,R input channels (e.g. '3,4' or '3')."),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127, help="Kurzweil SysEx Device ID (0..127)."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output."),
) -> None:
    """Global options shared across all kurzweil subcommands."""
    try:
        cfg = load_config()
        channels = parse_input_channels(input_channels) if input_channels else cfg.audio.input_channels
    except Exception as exc:
        _fail(str(exc), code=2)
        return
    ctx.obj = CliRuntime(
        config=cfg,
        midi_port=midi_port or cfg.midi.port,
        sysex_id=sysex_id if sysex_id is not None else cfg.midi.sysex_device_id,
        audio_device=audio_device or cfg.audio.device,
        input_channels=channels,
        as_json=as_json,
        audio_device_explicit=audio_device is not None,
        input_channels_explicit=input_channels is not None,
    )


@app.command("status")
def cmd_status(
    ctx: typer.Context,
    midi_port: str | None = typer.Option(None, "--midi-port", help="Override MIDI port."),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127, help="Override SysEx Device ID."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Query MIDI UDI identity, active channel, live 16-channel program table, and config defaults."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            udi = adapter.identify()
            active_ch: int | None
            try:
                active_ch = adapter.get_active_channel()
            except Exception:
                active_ch = None
            channels = adapter.read_channel_program_table()
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "identity": {
            "model": udi.model_name,
            "firmware": udi.firmware_version,
            "is_kurzweil": udi.is_kurzweil,
            "family_code": udi.family_code,
            "member_code": udi.member_code,
            "manufacturer_id": udi.manufacturer_id.hex(),
        },
        "active_channel": active_ch,
        "channels": [
            {
                "channel": ch.channel,
                "program_id": ch.program_id,
                "pan": ch.pan,
                "volume": ch.volume,
                "muted": ch.muted,
                "is_user": ch.program_id >= rt.config.safety.factory_id_limit,
            }
            for ch in channels
        ],
        "config": rt.config.model_dump(mode="json"),
    }

    if rt.as_json:
        _emit_json(payload)
        return

    ch_str = str(active_ch) if active_ch is not None else "unknown"
    console.print(
        Panel.fit(
            f"[bold cyan]{udi.model_name}[/bold cyan]  |  Firmware: [bold]{udi.firmware_version}[/bold]\n"
            f"MIDI Port: [green]{rt.midi_port}[/green] (SysEx ID {rt.sysex_id})  |  Active Channel: [yellow]{ch_str}[/yellow]\n"
            f"Audio Device: [green]{rt.audio_device}[/green]  |  Inputs (1-indexed): [green]{','.join(map(str, rt.input_channels))}[/green]\n"
            f"Scratch Range: [magenta]{rt.config.safety.scratch_id_min}–{rt.config.safety.scratch_id_max}[/magenta]",
            title="Kurzweil Status",
        )
    )
    table = Table(title="Live 16-Channel Program Table")
    table.add_column("Ch", justify="right", style="cyan")
    table.add_column("Program ID", justify="right")
    table.add_column("Bank", style="magenta")
    table.add_column("Pan", justify="right")
    table.add_column("Volume", justify="right")
    for ch in channels:
        is_user = ch.program_id >= rt.config.safety.factory_id_limit
        marker = " *" if active_ch == ch.channel else ""
        table.add_row(
            f"{ch.channel}{marker}",
            str(ch.program_id),
            "[yellow]User[/yellow]" if is_user else "Factory",
            str(ch.pan),
            str(ch.volume),
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Config Commands
# ---------------------------------------------------------------------------


@config_app.command("show")
def cmd_config_show(
    ctx: typer.Context,
    config_path: Annotated[Path | None, typer.Option("--config-path", help="Custom config TOML path.")] = None,
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Display active configuration and config file path."""
    rt = _get_runtime(ctx, as_json=as_json)
    path = config_path or default_config_path()
    cfg = load_config(path)
    if rt.as_json:
        _emit_json({"path": str(path), "config": cfg.model_dump(mode="json")})
        return
    console.print(Panel(cfg.to_toml().rstrip(), title=f"Config ({path})"))


@config_app.command("set")
def cmd_config_set(
    ctx: typer.Context,
    audio_device: str | None = typer.Option(None, "--audio-device", help="Default CoreAudio input device."),
    input_channels: str | None = typer.Option(None, "--input-channels", help="Default 1-indexed L,R channels (e.g. '3,4')."),
    midi_port: str | None = typer.Option(None, "--midi-port", help="Default USB MIDI port name."),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127, help="Default SysEx Device ID."),
    sample_rate: str | None = typer.Option(None, "--sample-rate", help="Default sample rate or 'auto'."),
    model: str | None = typer.Option(None, "--model", help="Synthesizer model adapter ('pc4')."),
    scratch_min: int | None = typer.Option(None, "--scratch-min", help="Minimum scratch User ID (>= 4096)."),
    scratch_max: int | None = typer.Option(None, "--scratch-max", help="Maximum scratch User ID (<= 16383)."),
    config_path: Annotated[Path | None, typer.Option("--config-path", help="Custom config TOML path.")] = None,
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Persist default MIDI, audio device/channels, and safety scratch-range settings."""
    rt = _get_runtime(ctx, as_json=as_json)
    path = config_path or default_config_path()
    try:
        cfg = load_config(path)
        data = cfg.model_dump()
        if midi_port is not None:
            data["midi"]["port"] = midi_port
        if sysex_id is not None:
            data["midi"]["sysex_device_id"] = sysex_id
        if model is not None:
            data["midi"]["model"] = model
        if audio_device is not None:
            data["audio"]["device"] = audio_device
        if input_channels is not None:
            data["audio"]["input_channels"] = parse_channel_spec(input_channels)
        if sample_rate is not None:
            data["audio"]["sample_rate"] = sample_rate
        if scratch_min is not None:
            data["safety"]["scratch_id_min"] = scratch_min
        if scratch_max is not None:
            data["safety"]["scratch_id_max"] = scratch_max

        updated = AppConfig.model_validate(data)
        saved = save_config(updated, path)
    except Exception as exc:
        _fail(str(exc), code=2)
        return

    if rt.as_json:
        _emit_json({"saved_path": str(saved), "config": updated.model_dump(mode="json")})
        return
    console.print(f"[green]Saved configuration to[/green] {saved}")
    console.print(Panel(updated.to_toml().rstrip(), title="Updated Config"))


# ---------------------------------------------------------------------------
# Mode Commands
# ---------------------------------------------------------------------------


def _set_mode(ctx: typer.Context, mode: SynthMode, midi_port: str | None, sysex_id: int | None, as_json: bool) -> None:
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            adapter.set_mode(mode)
    except Exception as exc:
        _fail(str(exc))
        return
    if rt.as_json:
        _emit_json({"mode": mode, "midi_port": rt.midi_port})
    else:
        console.print(f"[green]Switched {rt.midi_port} to [bold]{mode.upper()}[/bold] mode.[/green]")


@mode_app.command("program")
def cmd_mode_program(
    ctx: typer.Context,
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Switch synthesizer into Program Mode (SysEx cmd 0x30)."""
    _set_mode(ctx, "program", midi_port, sysex_id, as_json)


@mode_app.command("multi")
def cmd_mode_multi(
    ctx: typer.Context,
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Switch synthesizer into Multi Mode (SysEx cmd 0x31)."""
    _set_mode(ctx, "multi", midi_port, sysex_id, as_json)


# ---------------------------------------------------------------------------
# Program Commands
# ---------------------------------------------------------------------------


@program_app.command("select")
def cmd_program_select(
    ctx: typer.Context,
    program_id: int = typer.Argument(..., help="Program ID (0..16383; User IDs start at 4096)."),
    channel: int = typer.Option(0, "--channel", "-c", min=0, max=15, help="MIDI channel (0..15)."),
    native_sysex: bool = typer.Option(False, "--native-sysex", help="Use PC4 native cmd 0x20 SysEx instead of Bank/PC."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Select a Program by ID on a MIDI channel."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            adapter.select_program(program_id, channel=channel, use_native_sysex=native_sysex)
    except Exception as exc:
        _fail(str(exc))
        return
    if rt.as_json:
        _emit_json({"program_id": program_id, "channel": channel, "native_sysex": native_sysex})
    else:
        console.print(f"[green]Selected Program [bold]{program_id}[/bold] on channel {channel}.[/green]")


@program_app.command("read")
def cmd_program_read(
    ctx: typer.Context,
    program_id: int = typer.Argument(..., help="Program ID to read."),
    summary: bool = typer.Option(True, "--summary/--no-summary", help="Include Program Summary section."),
    info: bool = typer.Option(False, "--info", help="Include Program Info section."),
    layers: str | None = typer.Option(None, "--layers", help="Comma-separated 0-indexed V.A.S.T. layers to read (e.g. '0,1')."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Read a Factory or User Program by ID."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        layer_indices = tuple(_parse_int_list(layers))
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            dump = adapter.read_program(
                program_id,
                include_summary=summary,
                include_info=info,
                layer_indices=layer_indices,
            )
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "program_id": dump.program_id,
        "name": dump.name,
        "is_factory": dump.program_id < rt.config.safety.factory_id_limit,
        "common_bytes": len(dump.common),
        "summary_bytes": len(dump.summary),
        "info_bytes": len(dump.info),
        "vast_layers": {str(k): len(v) for k, v in dump.vast_layers.items()},
        "fm_layers": {str(k): len(v) for k, v in dump.fm_layers.items()},
    }
    if rt.as_json:
        _emit_json(payload)
        return
    console.print(
        Panel.fit(
            f"[bold cyan]Program {dump.program_id}[/bold cyan]: [bold]{dump.name}[/bold]\n"
            f"Common: {len(dump.common)}B  |  Summary: {len(dump.summary)}B  |  Info: {len(dump.info)}B\n"
            f"V.A.S.T. Layers Read: {list(dump.vast_layers.keys())}",
            title="Program Dump",
        )
    )


@program_app.command("list")
def cmd_program_list(
    ctx: typer.Context,
    start: int | None = typer.Option(None, "--start", help="Starting Program ID."),
    end: int | None = typer.Option(None, "--end", help="Ending Program ID (inclusive)."),
    user_only: bool = typer.Option(False, "--user-only", help="Scan User IDs (>= 4096) only."),
    allow_large_scan: bool = typer.Option(False, "--allow-large-scan", help="Allow scanning more than 512 IDs."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List existing Factory or User Programs in an ID range."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        eff_start, eff_end = _resolve_list_bounds(
            rt.config, start, end, user_only=user_only, allow_large_scan=allow_large_scan
        )
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            items = adapter.list_objects(
                "program",
                user_only=user_only,
                id_start=eff_start,
                id_end=eff_end,
                max_scan=max(MAX_LIST_SPAN, eff_end - eff_start + 1) if allow_large_scan else MAX_LIST_SPAN,
            )
    except Exception as exc:
        _fail(str(exc))
        return

    payload = [
        {
            "id": item.object_id,
            "type": item.object_type,
            "name": item.name,
            "is_factory": item.is_factory,
            "size_bytes": item.size_bytes,
        }
        for item in items
    ]
    if rt.as_json:
        _emit_json(payload)
        return
    table = Table(title=f"Programs ({len(items)} found)")
    table.add_column("ID", justify="right", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("Bank", style="magenta")
    table.add_column("Size", justify="right")
    for item in items:
        table.add_row(
            str(item.object_id),
            item.name,
            "Factory" if item.is_factory else "[yellow]User[/yellow]",
            f"{item.size_bytes or 0}B",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Multi Commands
# ---------------------------------------------------------------------------


@multi_app.command("select")
def cmd_multi_select(
    ctx: typer.Context,
    multi_id: int = typer.Argument(..., help="Multi ID (0..16383; User IDs start at 4096)."),
    channel: int | None = typer.Option(None, "--channel", "-c", min=0, max=15, help="Optional MIDI channel for Bank/PC."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Select a Multi by ID."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            adapter.select_multi(multi_id, channel=channel)
    except Exception as exc:
        _fail(str(exc))
        return
    if rt.as_json:
        _emit_json({"multi_id": multi_id, "channel": channel})
    else:
        console.print(f"[green]Selected Multi [bold]{multi_id}[/bold].[/green]")


@multi_app.command("read")
def cmd_multi_read(
    ctx: typer.Context,
    multi_id: int = typer.Argument(..., help="Multi ID to read."),
    fx: bool = typer.Option(True, "--fx/--no-fx", help="Include Multi FX section."),
    summary: bool = typer.Option(False, "--summary", help="Include Multi Summary section."),
    zones: str | None = typer.Option(None, "--zones", help="Comma-separated 0-indexed zones to read (e.g. '0,1')."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Read a Factory or User Multi by ID."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        zone_indices = tuple(_parse_int_list(zones))
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            dump = adapter.read_multi(
                multi_id,
                include_fx=fx,
                include_summary=summary,
                zone_indices=zone_indices,
            )
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "multi_id": dump.multi_id,
        "name": dump.name,
        "is_factory": dump.multi_id < rt.config.safety.factory_id_limit,
        "base_bytes": len(dump.base),
        "fx_bytes": len(dump.fx),
        "summary_bytes": len(dump.summary),
        "zones": {str(k): len(v) for k, v in dump.zones.items()},
    }
    if rt.as_json:
        _emit_json(payload)
        return
    console.print(
        Panel.fit(
            f"[bold cyan]Multi {dump.multi_id}[/bold cyan]: [bold]{dump.name}[/bold]\n"
            f"Base: {len(dump.base)}B  |  FX: {len(dump.fx)}B  |  Summary: {len(dump.summary)}B\n"
            f"Zones Read: {list(dump.zones.keys())}",
            title="Multi Dump",
        )
    )


@multi_app.command("list")
def cmd_multi_list(
    ctx: typer.Context,
    start: int | None = typer.Option(None, "--start", help="Starting Multi ID."),
    end: int | None = typer.Option(None, "--end", help="Ending Multi ID (inclusive)."),
    user_only: bool = typer.Option(False, "--user-only", help="Scan User IDs (>= 4096) only."),
    allow_large_scan: bool = typer.Option(False, "--allow-large-scan", help="Allow scanning more than 512 IDs."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List existing Factory or User Multis in an ID range."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        eff_start, eff_end = _resolve_list_bounds(
            rt.config, start, end, user_only=user_only, allow_large_scan=allow_large_scan
        )
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            items = adapter.list_objects(
                "multi",
                user_only=user_only,
                id_start=eff_start,
                id_end=eff_end,
                max_scan=max(MAX_LIST_SPAN, eff_end - eff_start + 1) if allow_large_scan else MAX_LIST_SPAN,
            )
    except Exception as exc:
        _fail(str(exc))
        return

    payload = [
        {
            "id": item.object_id,
            "type": item.object_type,
            "name": item.name,
            "is_factory": item.is_factory,
            "size_bytes": item.size_bytes,
        }
        for item in items
    ]
    if rt.as_json:
        _emit_json(payload)
        return
    table = Table(title=f"Multis ({len(items)} found)")
    table.add_column("ID", justify="right", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("Bank", style="magenta")
    table.add_column("Size", justify="right")
    for item in items:
        table.add_row(
            str(item.object_id),
            item.name,
            "Factory" if item.is_factory else "[yellow]User[/yellow]",
            f"{item.size_bytes or 0}B",
        )
    console.print(table)


# ---------------------------------------------------------------------------
# FX Chain Commands
# ---------------------------------------------------------------------------


@fx_app.command("read")
def cmd_fx_read(
    ctx: typer.Context,
    chain_id: int = typer.Argument(..., help="FX Chain ID to read."),
    vp: bool = typer.Option(True, "--vp/--no-vp", help="Include Virtual Parameters section."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Read a Factory or User FX Chain by ID."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            dump = adapter.read_fx_chain(chain_id, include_vp=vp)
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "chain_id": dump.chain_id,
        "name": dump.name,
        "is_factory": dump.chain_id < rt.config.safety.factory_id_limit,
        "base_and_boxes_bytes": len(dump.base_and_boxes),
        "virtual_params_bytes": len(dump.virtual_params),
    }
    if rt.as_json:
        _emit_json(payload)
        return
    console.print(
        Panel.fit(
            f"[bold cyan]FX Chain {dump.chain_id}[/bold cyan]: [bold]{dump.name}[/bold]\n"
            f"Base+Boxes: {len(dump.base_and_boxes)}B  |  Virtual Params: {len(dump.virtual_params)}B",
            title="FX Chain Dump",
        )
    )


# ---------------------------------------------------------------------------
# Live Edit Buffer Commands (Volatile — Zero Flash Wear)
# ---------------------------------------------------------------------------


@edit_app.command("set")
def cmd_edit_set(
    ctx: typer.Context,
    path: str = typer.Option(..., "--path", "-p", help="NRPN path ('space.sub.page.param', 'nrpn:s:sub:p:hi:lo', or alias)."),
    value: int = typer.Option(..., "--value", "-v", help="Signed 14-bit parameter value (-8192..8191)."),
    channel: int = typer.Option(0, "--channel", "-c", min=0, max=15, help="MIDI channel (0..15)."),
    layer: int = typer.Option(1, "--layer", "-l", min=1, max=32, help="1-indexed V.A.S.T. layer (for shorthand paths)."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Set a live Edit Buffer parameter via Kurzweil CC 110-119 NRPN (volatile, zero flash wear)."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        resolved = normalize_edit_path(path, layer=layer)
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            adapter.set_edit_param(resolved, value, layer=layer, channel=channel)
    except Exception as exc:
        _fail(str(exc))
        return
    if rt.as_json:
        _emit_json({"path": path, "resolved_path": resolved, "value": value, "channel": channel, "layer": layer})
    else:
        console.print(f"[green]Set Edit Buffer [bold]{path}[/bold] = {value} on channel {channel}.[/green]")


@edit_app.command("cc")
def cmd_edit_cc(
    ctx: typer.Context,
    cc: int = typer.Argument(..., min=0, max=127, help="MIDI CC number (0..127)."),
    value: int = typer.Argument(..., min=0, max=127, help="MIDI CC value (0..127)."),
    channel: int = typer.Option(0, "--channel", "-c", min=0, max=15, help="MIDI channel (0..15)."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Send a real-time MIDI Control Change message on a channel."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            adapter.send_cc(channel, cc, value)
    except Exception as exc:
        _fail(str(exc))
        return
    if rt.as_json:
        _emit_json({"cc": cc, "value": value, "channel": channel})
    else:
        console.print(f"[green]Sent CC {cc} = {value} on channel {channel}.[/green]")


@edit_app.command("read")
def cmd_edit_read(
    ctx: typer.Context,
    channel: int = typer.Option(0, "--channel", "-c", min=0, max=15, help="MIDI channel (0..15)."),
    summary: bool = typer.Option(False, "--summary", help="Include Edit Buffer Summary section."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Read the volatile active Edit Buffer on a MIDI channel."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            dump = adapter.read_edit_buffer(channel=channel, include_summary=summary)
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "channel": dump.channel,
        "program_id": dump.program_id,
        "name": dump.name,
        "common_bytes": len(dump.common),
        "summary_bytes": len(dump.summary),
    }
    if rt.as_json:
        _emit_json(payload)
        return
    console.print(
        Panel.fit(
            f"Channel [cyan]{dump.channel}[/cyan]  |  Program ID: [bold]{dump.program_id}[/bold]  |  Name: [bold]{dump.name}[/bold]\n"
            f"Common: {len(dump.common)}B  |  Summary: {len(dump.summary)}B",
            title="Live Edit Buffer",
        )
    )


# ---------------------------------------------------------------------------
# Safety-Guarded Scratch / User Save & Delete Commands
# ---------------------------------------------------------------------------


def _ensure_slot_checked(
    adapter: PC4Adapter,
    obj_type: ObjectType,
    slot: int,
    *,
    allow_overwrite_id: int | None = None,
) -> None:
    """Verify slot occupancy against the synth directory before any User-slot write/delete.

    For object types that cannot be probed via Dump_Request (e.g. keymap, song), refuses
    User-slot modification unless allow_overwrite_id explicitly matches slot.
    """
    if slot < adapter.safety.factory_id_limit:
        return
    if obj_type in _PROBEABLE_OBJECT_TYPES:
        adapter.is_slot_empty(obj_type, slot)
    elif allow_overwrite_id != slot:
        raise OccupiedSlotError(
            f"Cannot verify slot occupancy for {obj_type!r} User ID {slot} (live directory probing "
            f"is only supported for {sorted(_PROBEABLE_OBJECT_TYPES)}). Refusing to touch slot "
            f"{slot} unless --allow-overwrite-id {slot} is explicitly provided."
        )


@scratch_app.command("save-as")
def cmd_scratch_save_as(
    ctx: typer.Context,
    obj_type: str = typer.Argument(..., help="Object type: program, multi, fx_chain, keymap, song."),
    name: str = typer.Argument(..., help="Object name (up to 20 ASCII chars)."),
    slot: int | None = typer.Option(None, "--slot", help="Target User ID (>= 4096). Auto-allocates empty slot if omitted."),
    first_empty_user: bool = typer.Option(
        False,
        "--first-empty-user",
        help="When --slot is omitted, allocate the first empty general User slot (>= 4096) instead of scratch (4900-4999).",
    ),
    channel: int | None = typer.Option(None, "--channel", "-c", min=0, max=15, help="Active Edit Buffer channel (auto-detected if omitted)."),
    verify: bool = typer.Option(True, "--verify/--no-verify", help="Read back saved slot to verify Flash persistence."),
    select: bool = typer.Option(True, "--select/--no-select", help="Select the newly saved Program on the active channel."),
    allow_overwrite_id: int | None = typer.Option(
        None,
        "--allow-overwrite-id",
        help="Explicitly allow overwriting this exact occupied User ID (Factory IDs < 4096 are NEVER writable).",
    ),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Save active Edit Buffer object to a verified-empty scratch/User slot via SafetyGuard."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        otype = _validate_object_type(obj_type)
        verified_name = name
        eff_ch: int | None = None
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            if otype == "program":
                eff_ch = adapter.resolve_active_channel(channel)
            if slot is None:
                if otype not in _PROBEABLE_OBJECT_TYPES:
                    raise SafetyViolationError(
                        f"Cannot auto-allocate a verified-empty scratch slot for {otype!r} "
                        f"(occupancy probing is only supported for {sorted(_PROBEABLE_OBJECT_TYPES)}). "
                        "Specify an explicit --slot >= 4096 with --allow-overwrite-id <slot>."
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
                # Factory IDs fail immediately before probing; User IDs verify occupancy first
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
            if select and otype == "program" and eff_ch is not None:
                adapter.select_program(target_slot, channel=eff_ch, use_native_sysex=True)
    except SafetyViolationError as exc:
        _fail(f"SAFETY REFUSED: {exc}", code=1)
        return
    except Exception as exc:
        _fail(str(exc))
        return

    if rt.as_json:
        _emit_json(
            {
                "object_type": otype,
                "slot": target_slot,
                "name": verified_name or name,
                "verified": verify and otype in _PROBEABLE_OBJECT_TYPES,
                "selected": bool(select and otype == "program"),
                "channel": eff_ch,
            }
        )
    else:
        console.print(
            f"[green]Saved {otype} [bold]{(verified_name or name)!r}[/bold] to User slot [bold]{target_slot}[/bold]"
            + (" (verified & selected on PC4)" if (verify and select and otype == "program") else "")
            + ".[/green]"
        )


@scratch_app.command("delete")
def cmd_scratch_delete(
    ctx: typer.Context,
    obj_type: str = typer.Argument(..., help="Object type: program, multi, fx_chain, keymap, song."),
    slot: int = typer.Argument(..., help="User slot ID to delete (>= 4096)."),
    allow_overwrite_id: int | None = typer.Option(
        None,
        "--allow-overwrite-id",
        "--allow-delete-id",
        help="Explicitly allow deleting this exact occupied User ID (Factory IDs < 4096 are NEVER deletable).",
    ),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Delete a verified-safe User/scratch object via SafetyGuard."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        otype = _validate_object_type(obj_type)
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            _ensure_slot_checked(adapter, otype, slot, allow_overwrite_id=allow_overwrite_id)
            adapter.delete_object(otype, slot, allow_delete_id=allow_overwrite_id)
    except SafetyViolationError as exc:
        _fail(f"SAFETY REFUSED: {exc}", code=1)
        return
    except Exception as exc:
        _fail(str(exc))
        return

    if rt.as_json:
        _emit_json({"deleted": True, "object_type": otype, "slot": slot})
    else:
        console.print(f"[green]Deleted {otype} from User slot [bold]{slot}[/bold].[/green]")


# ---------------------------------------------------------------------------
# FM / DX7 Commands
# ---------------------------------------------------------------------------


@fm_app.command("import-dx7")
def cmd_fm_import_dx7(
    ctx: typer.Context,
    syx_file: Annotated[Path, typer.Argument(help="Path to a Yamaha DX7 VCED (163B) or VMEM (4104B) .syx file.")],
    no_verify_checksum: bool = typer.Option(False, "--no-verify-checksum", help="Skip DX7 checksum verification."),
    allow_bulk_vmem: bool = typer.Option(
        False,
        "--allow-bulk-vmem",
        help="Explicitly allow transmitting a 32-voice 4104-byte DX7 VMEM bulk bank (may write User memory).",
    ),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Validate and transmit a Yamaha DX7 .syx file to the PC4's native 6-op FM engine."""
    rt = _get_runtime(ctx, midi_port=midi_port, sysex_id=sysex_id, as_json=as_json)
    try:
        if not syx_file.is_file():
            raise FileNotFoundError(f"DX7 SysEx file not found: {syx_file}")
        file_size = syx_file.stat().st_size
        if file_size > VMEM_TOTAL_SIZE:
            raise ValueError(
                f"DX7 SysEx file too large ({file_size} bytes; max {VMEM_TOTAL_SIZE} bytes): {syx_file}"
            )
        raw = syx_file.read_bytes()
        patches = decode_dx7_syx(raw, verify_checksum=not no_verify_checksum)
        if len(raw) == VMEM_TOTAL_SIZE and not allow_bulk_vmem:
            raise SafetyViolationError(
                "Refusing to transmit 32-voice DX7 VMEM bulk bank (4104 bytes) without --allow-bulk-vmem."
            )
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            adapter.send_dx7_sysex(
                raw,
                verify_checksum=not no_verify_checksum,
                allow_bulk_vmem=allow_bulk_vmem,
            )
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "file": str(syx_file.resolve()),
        "bytes": len(raw),
        "format": "VCED" if len(patches) == 1 else "VMEM",
        "voice_count": len(patches),
        "voices": [{"name": p.name, "algorithm": p.algorithm} for p in patches],
    }
    if rt.as_json:
        _emit_json(payload)
        return
    names = ", ".join(p.name or "(unnamed)" for p in patches[:5])
    suffix = f" (+{len(patches) - 5} more)" if len(patches) > 5 else ""
    console.print(
        f"[green]Sent DX7 {payload['format']} ({len(patches)} voice(s): {names}{suffix}) to {rt.midi_port}.[/green]"
    )


# ---------------------------------------------------------------------------
# MIDI Validation Playback (+ Optional Synchronized Audio Recording)
# ---------------------------------------------------------------------------


def _finish_play_output(
    rt: CliRuntime,
    action: dict[str, Any],
    captured: CapturedAudio | None,
    record_path: Path | None,
) -> None:
    payload: dict[str, Any] = dict(action)
    if captured is not None and record_path is not None:
        saved = captured.save_wav(record_path)
        payload["recording"] = {
            "path": str(saved.resolve()),
            **captured.summary_dict(),
        }
    if rt.as_json:
        _emit_json(payload)
        return
    summary = action.get("summary", "Playback completed.")
    console.print(f"[green]{summary}[/green]")
    if captured is not None and record_path is not None:
        console.print(
            f"Recorded [bold]{record_path}[/bold] from [cyan]{captured.device_name}[/cyan] "
            f"ch={list(captured.input_channels)} ({captured.sample_rate} Hz, {captured.duration_s:.2f}s, "
            f"peak={captured.peak_dbfs:.1f} dBFS, SNR={captured.snr_db:.1f} dB)"
        )
        for w in captured.warnings:
            console.print(f"[yellow]Warning:[/yellow] {w}")


@play_app.command("note")
def cmd_play_note(
    ctx: typer.Context,
    note: str = typer.Argument(..., help="Pitch name (e.g. 'C4', 'F#3') or MIDI note number (0..127)."),
    velocity: int = typer.Option(90, "--velocity", "-v", min=1, max=127),
    duration: float = typer.Option(1.0, "--duration", "-d", min=0.01, help="Note hold duration in seconds."),
    release: float = typer.Option(0.0, "--release", min=0.0, help="Post-note-off wait seconds (without recording)."),
    channel: int = typer.Option(0, "--channel", "-c", min=0, max=15),
    audio_device: str | None = typer.Option(None, "--audio-device", help="CoreAudio interface for loopback recording."),
    input_channels: str | None = typer.Option(None, "--input-channels", help="1-indexed L,R channels (e.g. '3,4')."),
    record: Annotated[Path | None, typer.Option("--record", "-r", help="Record synchronized stereo WAV to this path.")] = None,
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Play a single MIDI note with guaranteed panic cleanup and optional L/R audio recording."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        input_channels=input_channels,
        as_json=as_json,
    )
    try:
        _validate_finite_float(duration, "duration", min_val=0.01, max_val=MAX_DURATION_S)
        _validate_finite_float(release, "release", min_val=0.0, max_val=MAX_DURATION_S)
        midi_note = parse_note(note)
        captured: CapturedAudio | None = None
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            player = MidiPlayer(adapter.transport)
            if record is not None:
                engine = create_capture_engine(
                    rt.audio_device, rt.input_channels, rt.config.audio.sample_rate
                )
                captured = engine.record_with_midi(
                    lambda: player.play_note(
                        midi_note, velocity=velocity, duration_s=duration, channel=channel
                    ),
                    hold_s=duration,
                    metadata={"note": note, "midi_note": midi_note, "velocity": velocity, "channel": channel},
                )
            else:
                player.play_note(
                    midi_note,
                    velocity=velocity,
                    duration_s=duration,
                    channel=channel,
                    release_s=release,
                )
    except Exception as exc:
        _fail(str(exc))
        return

    _finish_play_output(
        rt,
        {
            "action": "play_note",
            "note": note,
            "midi_note": midi_note,
            "velocity": velocity,
            "duration_s": duration,
            "channel": channel,
            "summary": f"Played note {note} (MIDI {midi_note}, vel={velocity}, {duration:.2f}s) on ch {channel}.",
        },
        captured,
        record,
    )


@play_app.command("chord")
def cmd_play_chord(
    ctx: typer.Context,
    notes: Annotated[list[str], typer.Argument(help="Chord notes (e.g. C4 E4 G4 B4).")],
    velocity: int = typer.Option(90, "--velocity", "-v", min=1, max=127),
    duration: float = typer.Option(1.5, "--duration", "-d", min=0.01),
    strum_ms: float = typer.Option(0.0, "--strum-ms", min=0.0, help="Strum delay between notes in milliseconds."),
    channel: int = typer.Option(0, "--channel", "-c", min=0, max=15),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    record: Annotated[Path | None, typer.Option("--record", "-r", help="Record synchronized stereo WAV to this path.")] = None,
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Play a MIDI chord with optional strum and synchronized L/R audio recording."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        input_channels=input_channels,
        as_json=as_json,
    )
    try:
        _validate_finite_float(duration, "duration", min_val=0.01, max_val=MAX_DURATION_S)
        _validate_finite_float(strum_ms, "strum_ms", min_val=0.0, max_val=MAX_STRUM_MS)
        if len(notes) > MAX_NOTES_COUNT:
            raise ValueError(f"Too many chord notes ({len(notes)}; max {MAX_NOTES_COUNT}).")
        parsed = [parse_note(n) for n in notes]
        captured: CapturedAudio | None = None
        total_hold = duration + (strum_ms / 1000.0) * max(0, len(parsed) - 1)
        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            player = MidiPlayer(adapter.transport)
            if record is not None:
                engine = create_capture_engine(
                    rt.audio_device, rt.input_channels, rt.config.audio.sample_rate
                )
                captured = engine.record_with_midi(
                    lambda: player.play_chord(
                        parsed,
                        velocity=velocity,
                        duration_s=duration,
                        strum_ms=strum_ms,
                        channel=channel,
                    ),
                    hold_s=total_hold,
                    metadata={"notes": notes, "midi_notes": parsed, "velocity": velocity, "channel": channel},
                )
            else:
                player.play_chord(
                    parsed,
                    velocity=velocity,
                    duration_s=duration,
                    strum_ms=strum_ms,
                    channel=channel,
                )
    except Exception as exc:
        _fail(str(exc))
        return

    _finish_play_output(
        rt,
        {
            "action": "play_chord",
            "notes": notes,
            "midi_notes": parsed,
            "velocity": velocity,
            "duration_s": duration,
            "channel": channel,
            "summary": f"Played chord {' '.join(notes)} (vel={velocity}, {duration:.2f}s) on ch {channel}.",
        },
        captured,
        record,
    )


@play_app.command("sweep")
def cmd_play_sweep(
    ctx: typer.Context,
    kind: Literal["velocity", "register", "cc"] = typer.Option("velocity", "--kind", help="Sweep type: velocity, register, or cc."),
    notes: str = typer.Option("C3,C4,C5", "--notes", help="Comma-separated notes for velocity/register sweeps."),
    velocities: str = typer.Option("50,90,120", "--velocities", help="Comma-separated velocities for velocity sweep."),
    cc: int = typer.Option(74, "--cc", min=0, max=127, help="MIDI CC number for --kind cc."),
    start: int = typer.Option(0, "--start", min=0, max=127, help="CC sweep start value."),
    end: int = typer.Option(127, "--end", min=0, max=127, help="CC sweep end value."),
    steps: int = typer.Option(16, "--steps", min=2, max=128, help="Number of steps for CC sweep."),
    hold_note: str = typer.Option("C4", "--hold-note", help="Held note for --kind cc."),
    duration: float = typer.Option(0.5, "--duration", "-d", min=0.05, help="Per-note or CC sweep duration (s)."),
    channel: int = typer.Option(0, "--channel", "-c", min=0, max=15),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    record: Annotated[Path | None, typer.Option("--record", "-r", help="Record synchronized stereo WAV to this path.")] = None,
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Run a velocity matrix, keyboard register sweep, or MIDI CC sweep with optional recording."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        input_channels=input_channels,
        as_json=as_json,
    )
    try:
        _validate_finite_float(duration, "duration", min_val=0.05, max_val=MAX_DURATION_S)
        note_list = [n.strip() for n in notes.split(",") if n.strip()]
        if len(note_list) > MAX_NOTES_COUNT:
            raise ValueError(f"Too many sweep notes ({len(note_list)}; max {MAX_NOTES_COUNT}).")
        vel_list = _parse_int_list(velocities)
        captured: CapturedAudio | None = None
        if kind == "velocity":
            est_hold = len(note_list) * len(vel_list) * (duration + 0.15)
        elif kind == "register":
            est_hold = len(note_list) * (duration + 0.15)
        else:
            est_hold = duration

        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            player = MidiPlayer(adapter.transport)

            def _run() -> None:
                if kind == "velocity":
                    player.play_velocity_sweep(
                        notes=note_list, velocities=vel_list, duration_s=duration, channel=channel
                    )
                elif kind == "register":
                    player.play_register_sweep(
                        notes=note_list, velocity=vel_list[0] if vel_list else 90, duration_s=duration, channel=channel
                    )
                else:
                    player.play_cc_sweep(
                        cc, start=start, end=end, steps=steps, duration_s=duration, channel=channel, hold_note=hold_note
                    )

            if record is not None:
                engine = create_capture_engine(
                    rt.audio_device, rt.input_channels, rt.config.audio.sample_rate
                )
                captured = engine.record_with_midi(_run, hold_s=est_hold, metadata={"sweep_kind": kind})
            else:
                _run()
    except Exception as exc:
        _fail(str(exc))
        return

    _finish_play_output(
        rt,
        {
            "action": "play_sweep",
            "kind": kind,
            "channel": channel,
            "summary": f"Completed {kind} sweep on channel {channel}.",
        },
        captured,
        record,
    )


# ---------------------------------------------------------------------------
# Audio Interface Discovery, Input Probing & Direct Recording
# ---------------------------------------------------------------------------


@audio_app.command("devices")
def cmd_audio_devices(
    ctx: typer.Context,
    input_only: bool = typer.Option(False, "--input-only", help="Show only devices with input channels."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """List CoreAudio devices with exact 1-indexed input channel labels."""
    rt = _get_runtime(ctx, as_json=as_json)
    try:
        devices = _list_audio_devices_hook(input_only=input_only)
    except Exception as exc:
        _fail(str(exc))
        return

    if rt.as_json:
        _emit_json([d.model_dump(mode="json") for d in devices])
        return

    table = Table(title="Audio Devices")
    table.add_column("Idx", justify="right", style="cyan")
    table.add_column("Name", style="bold")
    table.add_column("In/Out", justify="center")
    table.add_column("Rate", justify="right")
    table.add_column("1-Indexed Input Channel Labels")
    for dev in devices:
        labels = ", ".join(f"[{k}] {v}" for k, v in sorted(dev.input_channel_labels.items()))
        table.add_row(
            str(dev.index),
            dev.name,
            f"{dev.max_input_channels}/{dev.max_output_channels}",
            f"{int(round(dev.default_samplerate))} Hz",
            labels or "-",
        )
    console.print(table)


@audio_app.command("probe-inputs")
def cmd_audio_probe_inputs(
    ctx: typer.Context,
    audio_device: str | None = typer.Option(None, "--audio-device", help="CoreAudio input device to probe."),
    note: str = typer.Option("C4", "--note", help="Test MIDI note to trigger."),
    velocity: int = typer.Option(72, "--velocity", min=1, max=127),
    duration: float = typer.Option(0.4, "--duration", min=0.1),
    channel: int = typer.Option(0, "--channel", "-c", min=0, max=15),
    no_midi: bool = typer.Option(False, "--no-midi", help="Measure ambient/manual signal without sending MIDI."),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Probe all input channels to automatically identify which L/R jacks carry the Kurzweil."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        as_json=as_json,
    )
    try:
        _validate_finite_float(duration, "duration", min_val=0.1, max_val=MAX_DURATION_S)
        midi_note = parse_note(note)
        if no_midi:
            res = _probe_inputs_hook(
                device=rt.audio_device,
                midi_player=None,
                note=midi_note,
                velocity=velocity,
                duration_s=duration,
                midi_channel=channel,
            )
        else:
            with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
                player = MidiPlayer(adapter.transport)
                res = _probe_inputs_hook(
                    device=rt.audio_device,
                    midi_player=player,
                    note=midi_note,
                    velocity=velocity,
                    duration_s=duration,
                    midi_channel=channel,
                )
    except Exception as exc:
        _fail(str(exc))
        return

    if rt.as_json:
        _emit_json(res.model_dump(mode="json"))
        return

    table = Table(title=f"Input Probe: {res.device_name} ({res.sample_rate} Hz)")
    table.add_column("Ch", justify="right", style="cyan")
    table.add_column("Label")
    table.add_column("Noise (dBFS)", justify="right")
    table.add_column("RMS (dBFS)", justify="right")
    table.add_column("Peak (dBFS)", justify="right")
    table.add_column("SNR (dB)", justify="right")
    table.add_column("Active", justify="center")
    for ch in res.channels:
        table.add_row(
            str(ch.channel),
            ch.label,
            f"{ch.noise_floor_dbfs:.1f}",
            f"{ch.rms_dbfs:.1f}",
            f"{ch.peak_dbfs:.1f}",
            f"{ch.snr_db:.1f}",
            "[bold green]YES[/bold green]" if ch.active else "no",
        )
    console.print(table)
    if res.recommended_channels:
        rec = ",".join(str(c) for c in res.recommended_channels)
        console.print(
            f"[bold green]Recommended:[/bold green] --audio-device {res.device_name!r} --input-channels {rec}"
        )
    for w in res.warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")


@audio_app.command("record")
def cmd_audio_record(
    ctx: typer.Context,
    out_wav: Annotated[Path, typer.Argument(help="Output WAV file path.")],
    duration: float = typer.Option(2.0, "--duration", "-d", min=0.05, help="Recording duration in seconds."),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    sample_rate: str | None = typer.Option(None, "--sample-rate", help="Sample rate or 'auto'."),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Record directly from the configured audio interface and 1-indexed L/R channels."""
    rt = _get_runtime(ctx, audio_device=audio_device, input_channels=input_channels, as_json=as_json)
    try:
        _validate_finite_float(duration, "duration", min_val=0.05, max_val=MAX_DURATION_S)
        sr_spec: int | Literal["auto"]
        if sample_rate is None:
            sr_spec = rt.config.audio.sample_rate
        elif sample_rate.strip().lower() == "auto":
            sr_spec = "auto"
        else:
            sr_spec = int(sample_rate)
            if not MIN_SAMPLE_RATE_HZ <= sr_spec <= MAX_SAMPLE_RATE_HZ:
                raise ValueError(
                    f"sample_rate must be in {MIN_SAMPLE_RATE_HZ}..{MAX_SAMPLE_RATE_HZ}, got {sr_spec}"
                )
        engine = create_capture_engine(rt.audio_device, rt.input_channels, sr_spec)
        captured = engine.record_duration(duration)
        saved = captured.save_wav(out_wav)
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {"path": str(saved.resolve()), **captured.summary_dict()}
    if rt.as_json:
        _emit_json(payload)
        return
    console.print(
        f"[green]Recorded[/green] {saved} ({captured.duration_s:.2f}s, {captured.sample_rate} Hz, "
        f"ch={list(captured.input_channels)}, peak={captured.peak_dbfs:.1f} dBFS, SNR={captured.snr_db:.1f} dB)"
    )


# ---------------------------------------------------------------------------
# Closed-Loop Tone Cloning Commands
# ---------------------------------------------------------------------------


@clone_app.command("start")
def cmd_clone_start(
    ctx: typer.Context,
    audio_file: Annotated[Path, typer.Argument(help="Target song or isolated sample (.wav/.flac/.mp3/.m4a).")],
    start: str | None = typer.Option(None, "--start", help="Excerpt start time (seconds or MM:SS)."),
    end: str | None = typer.Option(None, "--end", help="Excerpt end time (seconds or MM:SS)."),
    instrument: str = typer.Option("synth", "--instrument", help="Target instrument hint (synth, piano, ep, bass, guitar, etc.)."),
    separate: Literal["none", "auto", "roformer", "htdemucs_6s"] = typer.Option("none", "--separate", help="Stem separation backend."),
    session_dir: Annotated[Path | None, typer.Option("--session-dir", help="Output session directory.")] = None,
    auto_slice: bool = typer.Option(True, "--auto-slice/--no-auto-slice", help="Auto-slice cleanest single event (1.2-2.8s) from long excerpts."),
    max_probe: float = typer.Option(1.8, "--max-probe", min=0.2, max=6.0, help="Max MIDI probe hold duration in seconds."),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    sample_rate: int = typer.Option(48000, "--sample-rate", min=8000, max=192000),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Stage 0: Prepare target audio, extract MIDI probe stimulus & acoustic timbre profile."""
    rt = _get_runtime(ctx, audio_device=audio_device, input_channels=input_channels, as_json=as_json)
    try:
        start_s = parse_time_seconds(start)
        end_s = parse_time_seconds(end)
        sdir = session_dir or (Path("sessions") / f"{audio_file.stem}_{int(time.time())}")
        session = CloningSession.create(
            sdir,
            audio_file,
            start_s=start_s,
            end_s=end_s,
            separate_backend=separate,
            target_instrument=instrument,
            sample_rate=sample_rate,
            audio_device=rt.audio_device,
            input_channels=rt.input_channels,
            auto_slice_event=auto_slice,
            max_probe_s=max_probe,
        )
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "session_dir": str(session.root.resolve()),
        "config": session.config.model_dump(mode="json"),
        "target_profile": session.target_profile.model_dump(mode="json"),
    }
    if rt.as_json:
        _emit_json(payload)
        return
    stim = session.config.stimulus
    prof = session.target_profile
    console.print(
        Panel.fit(
            f"Session: [bold cyan]{session.root}[/bold cyan]\n"
            f"Target WAV: {session.config.target_wav_path}\n"
            f"Stimulus: notes={stim.note_names} (vel={stim.velocity}, dur={stim.duration_s:.2f}s)\n"
            f"Predicted Engine: [bold magenta]{prof.engine.predicted_engine}[/bold magenta] "
            f"({prof.engine.engine_confidence * 100:.0f}%) — {prof.engine.engine_rationale}\n"
            f"ADSR: Att={prof.adsr.attack_ms:.1f}ms, Dec={prof.adsr.decay_ms:.1f}ms, "
            f"Sus={prof.adsr.sustain_db:.1f}dB, Rel={prof.adsr.release_ms:.1f}ms\n"
            f"Spectral: Centroid={prof.spectral.centroid_hz_mean:.0f}Hz ({prof.spectral.estimated_filter_poles}), "
            f"Width={prof.stereo_fx.stereo_width:.2f}, RT60={prof.stereo_fx.reverb_rt60_s:.2f}s",
            title="Tone Cloning Session Initialized",
        )
    )


@clone_app.command("audition")
def cmd_clone_audition(
    ctx: typer.Context,
    session_dir: Annotated[Path, typer.Option("--session", "--session-dir", help="Cloning session directory.")],
    programs: str = typer.Option("1,43,128", "--programs", help="Comma-separated candidate Program IDs to audition."),
    channel: int | None = typer.Option(None, "--channel", "-c", min=0, max=15, help="MIDI channel (auto-detected if omitted)."),
    all_artifacts: bool = typer.Option(False, "--all-artifacts/--winner-only", help="Generate PNG/AB WAV for every candidate instead of only the #1 winner."),
    fast_tail: float = typer.Option(1.3, "--fast-tail", min=0.2, max=6.0, help="Max reverb tail seconds during fast audition."),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Phase A: Batch-audition candidate PC4 Programs using a persistent stream and cached fast loss."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        input_channels=input_channels,
        as_json=as_json,
    )
    try:
        session = _load_cloning_session(session_dir)
        prog_ids = _parse_int_list(programs)
        if not prog_ids:
            raise ValueError("Provide at least one Program ID in --programs.")
        dev = rt.audio_device if rt.audio_device_explicit else session.config.audio_device
        chans = rt.input_channels if rt.input_channels_explicit else session.config.input_channels
        engine = create_capture_engine(dev, chans, session.config.sample_rate)

        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            eff_ch = adapter.resolve_active_channel(channel)
            candidates = [(pid, f"Program_{pid}") for pid in prog_ids]

            with _open_capture_session(engine) as cap_sess:
                def _select_and_record(pid: int, stim: MidiProbeStimulus) -> np.ndarray:
                    adapter.select_program(pid, channel=eff_ch, use_native_sysex=True)
                    return _play_stimulus_and_record(
                        adapter,
                        engine,
                        stim,
                        channel=eff_ch,
                        capture_session=cap_sess,
                        max_tail_s=fast_tail,
                    )

                result = session.audition_factory_programs(
                    candidates,
                    _select_and_record,
                    generate_all_artifacts=all_artifacts,
                )
    except Exception as exc:
        _fail(str(exc))
        return

    if rt.as_json:
        _emit_json(result.model_dump(mode="json"))
        return
    table = Table(title="Factory Audition Ranking")
    table.add_column("Rank", justify="right", style="cyan")
    table.add_column("Program ID", justify="right")
    table.add_column("Similarity %", justify="right", style="bold green")
    table.add_column("Loss", justify="right")
    table.add_column("WAV")
    for rank, cand in enumerate(result.ranked, start=1):
        table.add_row(
            str(rank),
            str(cand.program_id),
            f"{cand.similarity_score:.1f}%",
            f"{cand.composite_loss:.4f}",
            cand.pc4_wav,
        )
    console.print(table)


@clone_app.command("iterate")
def cmd_clone_iterate(
    ctx: typer.Context,
    session_dir: Annotated[Path, typer.Option("--session", "--session-dir", help="Cloning session directory.")],
    param: Annotated[list[str] | None, typer.Option("--param", "-p", help="Repeatable key=value edit (e.g. cutoff=80, fm_tine_level=82, or cc:74=80).")] = None,
    channel: int | None = typer.Option(None, "--channel", "-c", min=0, max=15, help="MIDI channel (auto-detected if omitted)."),
    layer: int = typer.Option(1, "--layer", "-l", min=1, max=32),
    label: str = typer.Option("", "--label", help="Optional label for this iteration."),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Phase B: Apply live Edit Buffer tweaks, record PC4 audio, and emit A/B + spectrogram artifacts."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        input_channels=input_channels,
        as_json=as_json,
    )
    try:
        session = _load_cloning_session(session_dir)
        edits: dict[str, Any] = {}
        for item in param or []:
            if "=" not in item:
                raise ValueError(f"Invalid --param {item!r}: expected 'key=value'.")
            k, v = item.split("=", 1)
            edits[k.strip()] = float(v.strip())

        dev = rt.audio_device if rt.audio_device_explicit else session.config.audio_device
        chans = rt.input_channels if rt.input_channels_explicit else session.config.input_channels
        engine = create_capture_engine(dev, chans, session.config.sample_rate)

        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            eff_ch = adapter.resolve_active_channel(channel)

            def _apply_and_record(pdict: dict[str, Any], stim: MidiProbeStimulus) -> np.ndarray:
                apply_params_to_adapter(adapter, pdict, channel=eff_ch, layer=layer)
                return _play_stimulus_and_record(adapter, engine, stim, channel=eff_ch)

            record, report = session.run_single_iteration(edits, _apply_and_record, label=label)
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "iteration": record.iteration,
        "similarity_score": record.similarity_score,
        "composite_loss": record.composite_loss,
        "params": record.params,
        "diagnostics": report.diagnostics,
        "artifacts": record.artifacts.model_dump(mode="json"),
    }
    if rt.as_json:
        _emit_json(payload)
        return
    console.print(
        Panel.fit(
            f"Iteration [bold cyan]#{record.iteration}[/bold cyan]  |  "
            f"Similarity: [bold green]{record.similarity_score:.1f}%[/bold green]  |  "
            f"Loss: {record.composite_loss:.4f}\n"
            f"A/B WAV:  {record.artifacts.ab_wav}\n"
            f"Plot PNG: {record.artifacts.compare_png}\n"
            f"Metrics:  {record.artifacts.metrics_json}\n"
            f"Diagnostics:\n  - " + "\n  - ".join(report.diagnostics),
            title="Cloning Iteration Complete",
        )
    )


@clone_app.command("optimize")
def cmd_clone_optimize(
    ctx: typer.Context,
    session_dir: Annotated[Path, typer.Option("--session", "--session-dir", help="Cloning session directory.")],
    params: str = typer.Option("cutoff,resonance,attack,release", "--params", help="Comma-separated params ('cutoff', 'fm_tine_level', or 'cutoff:20:115:64')."),
    method: Literal["auto", "powell", "nelder_mead", "coordinate", "adaptive_coordinate", "optuna"] = typer.Option("auto", "--method"),
    trials: int = typer.Option(20, "--trials", min=1, max=200),
    fast_tail: float = typer.Option(1.2, "--fast-tail", min=0.2, max=6.0, help="Max reverb tail seconds during fast optimization trials."),
    prune: bool = typer.Option(True, "--prune/--no-prune", help="Automatically prune dead/unmapped knobs before main search."),
    patience: int = typer.Option(6, "--patience", min=0, max=50, help="Early-stopping patience (0 disables)."),
    channel: int | None = typer.Option(None, "--channel", "-c", min=0, max=15, help="MIDI channel (auto-detected if omitted)."),
    layer: int = typer.Option(1, "--layer", "-l", min=1, max=32),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Phase C: Fast derivative-free continuous parameter optimization directly against live PC4 audio."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        input_channels=input_channels,
        as_json=as_json,
    )
    try:
        session = _load_cloning_session(session_dir)
        specs = [_parse_param_spec(p) for p in params.split(",") if p.strip()]
        if not specs or len(specs) > MAX_PARAM_SPECS:
            raise ValueError(f"Expected 1..{MAX_PARAM_SPECS} parameter specs, got {len(specs)}.")
        dev = rt.audio_device if rt.audio_device_explicit else session.config.audio_device
        chans = rt.input_channels if rt.input_channels_explicit else session.config.input_channels
        engine = create_capture_engine(dev, chans, session.config.sample_rate)

        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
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
                        max_tail_s=fast_tail,
                    )

                opt_res = session.optimize_parameters(
                    specs,
                    _apply_and_record,
                    method=method,
                    max_trials=trials,
                    prune_dead_knobs=prune,
                    patience=patience,
                )
            # Re-apply winning parameters so Edit Buffer holds the exact best sound
            apply_params_to_adapter(adapter, opt_res.best_params, channel=eff_ch, layer=layer)
        best_iter = session.best_iteration()
    except Exception as exc:
        _fail(str(exc))
        return

    payload = {
        "optimization": opt_res.model_dump(mode="json"),
        "best_artifacts": best_iter.artifacts.model_dump(mode="json") if best_iter else None,
    }
    if rt.as_json:
        _emit_json(payload)
        return
    console.print(
        Panel.fit(
            f"Method: [cyan]{opt_res.method}[/cyan]  |  Trials: {opt_res.num_trials}\n"
            f"Best Similarity: [bold green]{opt_res.best_similarity_score:.1f}%[/bold green]  |  Loss: {opt_res.best_loss:.4f}\n"
            f"Best Params: {opt_res.best_params}\n"
            + (f"Best A/B WAV: {best_iter.artifacts.ab_wav}" if best_iter else ""),
            title="Optimization Complete",
        )
    )


@clone_app.command("verify")
def cmd_clone_verify(
    ctx: typer.Context,
    session_dir: Annotated[Path, typer.Option("--session", "--session-dir", help="Cloning session directory.")],
    notes: str = typer.Option("C3,C4,C5", "--notes", help="Comma-separated notes across registers."),
    velocities: str = typer.Option("55,110", "--velocities", help="Comma-separated MIDI velocities."),
    duration: float = typer.Option(0.6, "--duration", min=0.1),
    channel: int | None = typer.Option(None, "--channel", "-c", min=0, max=15, help="MIDI channel (auto-detected if omitted)."),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """Phase D: Multi-register & multi-velocity verification sweep before saving."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        input_channels=input_channels,
        as_json=as_json,
    )
    try:
        _validate_finite_float(duration, "duration", min_val=0.1, max_val=MAX_DURATION_S)
        session = _load_cloning_session(session_dir)
        midi_notes = [parse_note(n.strip()) for n in notes.split(",") if n.strip()]
        if len(midi_notes) > MAX_NOTES_COUNT:
            raise ValueError(f"Too many verification notes ({len(midi_notes)}; max {MAX_NOTES_COUNT}).")
        vel_list = _parse_int_list(velocities)
        dev = rt.audio_device if rt.audio_device_explicit else session.config.audio_device
        chans = rt.input_channels if rt.input_channels_explicit else session.config.input_channels
        engine = create_capture_engine(dev, chans, session.config.sample_rate)

        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            eff_ch = adapter.resolve_active_channel(channel)
            player = MidiPlayer(adapter.transport)

            with _open_capture_session(engine) as cap_sess:
                def _play_cell(midi_note: int, vel: int, dur: float) -> np.ndarray:
                    def _trig() -> None:
                        player.play_note(midi_note, velocity=vel, duration_s=dur, channel=eff_ch)

                    if cap_sess is not None:
                        adapter.send_cc(eff_ch, 120, 0)
                        cap = cap_sess.record_event(_trig, hold_s=dur, max_tail_s=1.0)
                    else:
                        cap = engine.record_with_midi(_trig, hold_s=dur)
                    return cap.to_stereo()

                sweep = session.verify_register_velocity(
                    _play_cell, notes=midi_notes, velocities=vel_list, duration_s=duration
                )
    except Exception as exc:
        _fail(str(exc))
        return

    if rt.as_json:
        _emit_json(sweep.model_dump(mode="json"))
        return
    table = Table(title="Multi-Register & Velocity Verification")
    table.add_column("Note", style="cyan")
    table.add_column("Vel", justify="right")
    table.add_column("Peak (dBFS)", justify="right")
    table.add_column("RMS (dBFS)", justify="right")
    table.add_column("Centroid (Hz)", justify="right")
    table.add_column("Attack (ms)", justify="right")
    for c in sweep.cells:
        table.add_row(
            c.note_name,
            str(c.velocity),
            f"{c.peak_dbfs:.1f}",
            f"{c.rms_dbfs:.1f}",
            f"{c.centroid_hz:.0f}",
            f"{c.attack_ms:.1f}",
        )
    console.print(table)
    for w in sweep.warnings:
        console.print(f"[yellow]Warning:[/yellow] {w}")


@clone_app.command("auto")
def cmd_clone_auto(
    ctx: typer.Context,
    audio_file: Annotated[Path, typer.Argument(help="Target song or isolated sample (.wav/.flac/.mp3/.m4a).")],
    start: str | None = typer.Option(None, "--start", help="Excerpt start time (seconds or MM:SS)."),
    end: str | None = typer.Option(None, "--end", help="Excerpt end time (seconds or MM:SS)."),
    instrument: str = typer.Option("ep", "--instrument", help="Target instrument hint (ep, piano, synth, etc.)."),
    separate: Literal["none", "auto", "roformer", "htdemucs_6s"] = typer.Option("none", "--separate", help="Stem separation backend."),
    session_dir: Annotated[Path | None, typer.Option("--session-dir", help="Output session directory.")] = None,
    programs: str = typer.Option("", "--programs", help="Comma-separated candidate Program IDs to audition (e.g. '4166,4189,4192')."),
    include_dx7_ep: bool = typer.Option(False, "--include-dx7-ep/--no-include-dx7-ep", help="Also audition & optimize parametric DX7 6-op FM EP VCED template (only if synth accepts live F0 43 VCED)."),
    params: str = typer.Option("", "--params", help="Optional override comma-separated optimization params."),
    method: Literal["auto", "powell", "nelder_mead", "coordinate", "adaptive_coordinate", "optuna"] = typer.Option("auto", "--method"),
    trials: int = typer.Option(15, "--trials", min=1, max=200, help="Optimization trial budget."),
    fast_tail: float = typer.Option(1.2, "--fast-tail", min=0.2, max=6.0, help="Max tail seconds during fast audition/optimization."),
    max_probe: float = typer.Option(1.6, "--max-probe", min=0.2, max=6.0, help="Max probe hold duration in seconds."),
    verify: bool = typer.Option(True, "--verify/--no-verify", help="Run fast multi-register & velocity verification sweep."),
    save_name: str | None = typer.Option(None, "--save-name", help="If set, save winning Program to PC4 User Flash and select it."),
    save_slot: int | None = typer.Option(None, "--save-slot", help="Explicit empty User slot (>= 4096); auto-finds first empty User slot if omitted."),
    allow_overwrite_id: int | None = typer.Option(None, "--allow-overwrite-id", help="Explicitly allow overwriting this exact User ID."),
    channel: int | None = typer.Option(None, "--channel", "-c", min=0, max=15, help="MIDI channel (auto-detected from PC4 if omitted)."),
    layer: int = typer.Option(1, "--layer", "-l", min=1, max=32),
    audio_device: str | None = typer.Option(None, "--audio-device"),
    input_channels: str | None = typer.Option(None, "--input-channels"),
    sample_rate: int = typer.Option(48000, "--sample-rate", min=8000, max=192000),
    midi_port: str | None = typer.Option(None, "--midi-port"),
    sysex_id: int | None = typer.Option(None, "--sysex-id", min=0, max=127),
    as_json: bool = typer.Option(False, "--json"),
) -> None:
    """One-shot fast closed-loop cloning: Stage 0 -> Phase A audition -> Phase C optimize -> Phase D verify -> optional Flash save."""
    rt = _get_runtime(
        ctx,
        midi_port=midi_port,
        sysex_id=sysex_id,
        audio_device=audio_device,
        input_channels=input_channels,
        as_json=as_json,
    )
    t_start = time.perf_counter()
    try:
        start_s = parse_time_seconds(start)
        end_s = parse_time_seconds(end)
        sdir = session_dir or (Path("sessions") / f"{audio_file.stem}_auto_{int(time.time())}")
        session = CloningSession.create(
            sdir,
            audio_file,
            start_s=start_s,
            end_s=end_s,
            separate_backend=separate,
            target_instrument=instrument,
            sample_rate=sample_rate,
            audio_device=rt.audio_device,
            input_channels=rt.input_channels,
            auto_slice_event=True,
            max_probe_s=max_probe,
        )
        engine = create_capture_engine(session.config.audio_device, session.config.input_channels, session.config.sample_rate)
        prog_ids = _parse_int_list(programs)
        saved_info: dict[str, Any] | None = None

        with open_adapter(rt.midi_port, sysex_id=rt.sysex_id, config=rt.config) as adapter:
            eff_ch = adapter.resolve_active_channel(channel)
            player = MidiPlayer(adapter.transport)

            with _open_capture_session(engine) as cap_sess:
                audition_res = None
                best_source: Literal["program", "dx7_fm_ep"] = "program"
                best_prog_id: int | None = None
                best_seed_sim = -1.0

                if prog_ids:
                    candidates = [(pid, f"Program_{pid}") for pid in prog_ids]

                    def _sel_rec(pid: int, stim: MidiProbeStimulus) -> np.ndarray:
                        adapter.select_program(pid, channel=eff_ch, use_native_sysex=True)
                        return _play_stimulus_and_record(
                            adapter, engine, stim, channel=eff_ch, capture_session=cap_sess, max_tail_s=fast_tail
                        )

                    audition_res = session.audition_factory_programs(
                        candidates, _sel_rec, generate_all_artifacts=False
                    )
                    if audition_res.best_program_id is not None:
                        best_prog_id = audition_res.best_program_id
                        best_seed_sim = audition_res.best_similarity_score

                # Audition built-in parametric DX7 6-op FM EP template alongside PC4 programs
                if include_dx7_ep:
                    from kurzweil_control.cloning.metrics import compute_fast_loss

                    pre_eb_name: str | None = None
                    try:
                        pre_eb_name = adapter.read_edit_buffer(channel=eff_ch).name
                    except Exception:
                        pre_eb_name = None

                    dx7_name = (save_name or "CLONE FMEP")[:10]
                    vced = build_fm_ep_vced(name=dx7_name, channel=eff_ch)
                    adapter.send_dx7_sysex(vced)
                    time.sleep(0.05)

                    # Verify whether synth actually loaded the DX7 VCED into the Edit Buffer
                    dx7_accepted = True
                    try:
                        post_eb = adapter.read_edit_buffer(channel=eff_ch)
                        if pre_eb_name is not None and post_eb.name == pre_eb_name and post_eb.name != dx7_name.strip():
                            dx7_accepted = False
                    except Exception:
                        pass

                    if dx7_accepted:
                        dx7_audio = _play_stimulus_and_record(
                            adapter, engine, session.config.stimulus, channel=eff_ch, capture_session=cap_sess, max_tail_s=fast_tail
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

                # Choose parameter specs: explicit override, DX7 FM EP knobs, or PC4 CC knobs
                if params.strip():
                    specs = [_parse_param_spec(p) for p in params.split(",") if p.strip()]
                elif best_source == "dx7_fm_ep":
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
                        adapter, engine, stim, channel=eff_ch, capture_session=cap_sess, max_tail_s=fast_tail
                    )

                opt_res = session.optimize_parameters(
                    specs,
                    _opt_rec,
                    method=method,
                    max_trials=trials,
                    prune_dead_knobs=True,
                    patience=6,
                )
                # Leave winning parameters loaded in the PC4 Edit Buffer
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
        auto_result = AutoCloneResult(
            session_dir=str(session.root.resolve()),
            audition=audition_res,
            optimization=opt_res,
            verification=verify_res,
            best_program_id=best_prog_id,
            best_source=best_source,
            best_params=dict(opt_res.best_params),
            best_similarity_score=opt_res.best_similarity_score,
            best_loss=opt_res.best_loss,
            best_artifacts=best_iter.artifacts if best_iter else None,
            elapsed_s=round(time.perf_counter() - t_start, 2),
        )
    except Exception as exc:
        _fail(str(exc))
        return

    payload = auto_result.model_dump(mode="json")
    if saved_info is not None:
        payload["saved_program"] = saved_info
    if rt.as_json:
        _emit_json(payload)
        return
    console.print(
        Panel.fit(
            f"Session: [bold cyan]{auto_result.session_dir}[/bold cyan]  |  Elapsed: [bold]{auto_result.elapsed_s:.1f}s[/bold]\n"
            f"Winner: [magenta]{auto_result.best_source}[/magenta]"
            + (f" (Program {auto_result.best_program_id})" if auto_result.best_program_id is not None else "")
            + f"  |  Similarity: [bold green]{auto_result.best_similarity_score:.1f}%[/bold green]  |  Loss: {auto_result.best_loss:.4f}\n"
            f"Method: {opt_res.method} ({opt_res.num_trials} trials, pruned={opt_res.pruned_params}, early_stop={opt_res.stopped_early})\n"
            f"Best Params: {auto_result.best_params}\n"
            + (f"Best A/B WAV: {auto_result.best_artifacts.ab_wav}\n" if auto_result.best_artifacts else "")
            + (
                f"[bold green]Saved & Selected Program {saved_info['slot']} ({saved_info['name']!r}) on PC4.[/bold green]"
                if saved_info
                else ""
            ),
            title="Auto Closed-Loop Clone Complete",
        )
    )


# ---------------------------------------------------------------------------
# Passive Protocol Sniffer Command
# ---------------------------------------------------------------------------


@protocol_app.command("sniff")
def cmd_protocol_sniff(
    ctx: typer.Context,
    editor_port: str = typer.Option("IAC Driver Bus 1", "--editor-port", help="Virtual/IAC MIDI port connected to PC4 SoundEditor."),
    synth_port: str | None = typer.Option(None, "--synth-port", help="Physical Kurzweil MIDI port (default from config)."),
    log: Annotated[Path, typer.Option("--log", help="JSONL log file path.")] = _DEFAULT_SNIFF_LOG,
    duration: float | None = typer.Option(None, "--duration", help="Optional capture duration in seconds (Ctrl+C if omitted)."),
) -> None:
    """Launch a passive bidirectional MIDI bridge logging F0 07 46 01 SysEx exchanges to JSONL."""
    rt = _get_runtime(ctx, midi_port=synth_port)
    try:
        editor_tx = RtMidiTransport(editor_port, client_name="kurzweil-sniff-editor")
        synth_tx = RtMidiTransport(rt.midi_port, client_name="kurzweil-sniff-synth")
        with editor_tx, synth_tx:
            bridge = MidiSnifferBridge(editor_tx, synth_tx, log_path=log)
            console.print(
                f"[green]Passive MIDI sniffer active:[/green] {editor_port!r} <-> {rt.midi_port!r} "
                f"(logging to {log}). Press Ctrl+C to stop."
            )
            with bridge:
                if duration is not None:
                    time.sleep(duration)
                else:
                    while True:
                        time.sleep(0.2)
    except KeyboardInterrupt:
        console.print("\n[yellow]Sniffer stopped.[/yellow]")
    except Exception as exc:
        _fail(str(exc))


# Re-export soundfile / load_audio indirectly for convenience in tooling
__all__ = [
    "app",
    "apply_param_to_adapter",
    "create_capture_engine",
    "load_audio",
    "normalize_edit_path",
    "open_adapter",
    "parse_time_seconds",
    "sf",
    "sys",
]
