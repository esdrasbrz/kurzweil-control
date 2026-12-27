"""Persistent configuration and environment overrides for kurzweil-control."""

from __future__ import annotations

import contextlib
import os
import tempfile
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DEFAULT_CONFIG_DIR = Path.home() / ".config" / "kurzweil-control"
DEFAULT_CONFIG_FILE = DEFAULT_CONFIG_DIR / "config.toml"
MAX_CONFIG_BYTES = 1024 * 1024  # 1 MiB

_TOML_ESCAPES: dict[str, str] = {
    "\\": "\\\\",
    '"': '\\"',
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
}


def _reject_control_chars(value: str, field_name: str) -> str:
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{field_name} cannot contain control characters")
    return value


def parse_channel_spec(spec: str | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Parse a 1-indexed channel specification like '3,4' or '3' into a tuple of ints."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if not parts:
            raise ValueError("input_channels specification cannot be empty")
        try:
            channels = tuple(int(p) for p in parts)
        except ValueError as exc:
            raise ValueError(f"Invalid channel specification: {spec!r}") from exc
    else:
        channels = tuple(int(c) for c in spec)

    if len(channels) not in (1, 2):
        raise ValueError(f"Expected 1 (mono) or 2 (L,R stereo) channels, got {len(channels)}")
    if any(ch < 1 for ch in channels):
        raise ValueError(f"Audio input channels are 1-indexed (>= 1), got {channels}")
    if len(channels) == 2 and channels[0] == channels[1]:
        raise ValueError(f"Stereo L/R channels must be distinct, got {channels}")
    return channels


class MidiConfig(BaseModel):
    """MIDI transport and synthesizer identity defaults."""

    port: str = "PC4"
    sysex_device_id: int = Field(default=0, ge=0, le=127)
    model: str = "pc4"

    @field_validator("port")
    @classmethod
    def _validate_port(cls, value: str) -> str:
        return _reject_control_chars(value, "midi.port")

    @field_validator("model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        return _reject_control_chars(value, "midi.model")


class AudioConfig(BaseModel):
    """CoreAudio loopback capture defaults."""

    device: str = "Studio 68c"
    input_channels: tuple[int, ...] = (3, 4)
    sample_rate: int | Literal["auto"] = "auto"

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        return _reject_control_chars(value, "audio.device")

    @field_validator("input_channels", mode="before")
    @classmethod
    def _validate_channels(cls, value: object) -> tuple[int, ...]:
        if isinstance(value, (str, list, tuple)):
            return parse_channel_spec(value)
        raise ValueError(f"Unsupported input_channels value: {value!r}")

    @field_validator("sample_rate", mode="before")
    @classmethod
    def _validate_sample_rate(cls, value: object) -> int | Literal["auto"]:
        if isinstance(value, str):
            stripped = value.strip().lower()
            if stripped == "auto":
                return "auto"
            try:
                rate = int(stripped)
            except ValueError as exc:
                raise ValueError(f"Invalid sample_rate: {value!r}") from exc
        elif isinstance(value, int) and not isinstance(value, bool):
            rate = value
        else:
            raise ValueError(f"Invalid sample_rate: {value!r}")
        if rate < 8000 or rate > 384000:
            raise ValueError(f"sample_rate out of valid range (8000..384000): {rate}")
        return rate


class SafetyConfig(BaseModel):
    """Hardware protection and scratch User ID slot bounds."""

    factory_id_limit: int = Field(default=4096, ge=4096, le=16383)
    scratch_id_min: int = Field(default=4900, ge=4096, le=16383)
    scratch_id_max: int = Field(default=4999, ge=4096, le=16383)
    allow_overwrite_occupied: Literal[False] = False

    @model_validator(mode="after")
    def _validate_scratch_bounds(self) -> SafetyConfig:
        if self.scratch_id_min < self.factory_id_limit:
            raise ValueError(
                f"scratch_id_min ({self.scratch_id_min}) must be >= factory_id_limit ({self.factory_id_limit})"
            )
        if self.scratch_id_min > self.scratch_id_max:
            raise ValueError(
                f"scratch_id_min ({self.scratch_id_min}) must be <= scratch_id_max ({self.scratch_id_max})"
            )
        return self


class AppConfig(BaseModel):
    """Root application configuration for kurzweil-control."""

    midi: MidiConfig = Field(default_factory=MidiConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)

    def to_toml(self) -> str:
        """Render configuration to a clean TOML string."""
        channels_literal = ", ".join(str(ch) for ch in self.audio.input_channels)
        sr_literal = (
            f'"{self.audio.sample_rate}"'
            if isinstance(self.audio.sample_rate, str)
            else str(self.audio.sample_rate)
        )
        allow_overwrite = "true" if self.safety.allow_overwrite_occupied else "false"
        return (
            "[midi]\n"
            f'port = "{_escape_toml_str(self.midi.port)}"\n'
            f"sysex_device_id = {self.midi.sysex_device_id}\n"
            f'model = "{_escape_toml_str(self.midi.model)}"\n'
            "\n"
            "[audio]\n"
            f'device = "{_escape_toml_str(self.audio.device)}"\n'
            f"input_channels = [{channels_literal}]\n"
            f"sample_rate = {sr_literal}\n"
            "\n"
            "[safety]\n"
            f"factory_id_limit = {self.safety.factory_id_limit}\n"
            f"scratch_id_min = {self.safety.scratch_id_min}\n"
            f"scratch_id_max = {self.safety.scratch_id_max}\n"
            f"allow_overwrite_occupied = {allow_overwrite}\n"
        )


def _escape_toml_str(value: str) -> str:
    out: list[str] = []
    for ch in value:
        if ch in _TOML_ESCAPES:
            out.append(_TOML_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return "".join(out)


def _parse_scratch_range(value: str) -> tuple[int, int]:
    sep = "-" if "-" in value else (":" if ":" in value else ",")
    parts = [p.strip() for p in value.split(sep)]
    if len(parts) != 2:
        raise ValueError(f"Invalid KURZWEIL_SCRATCH_RANGE: {value!r} (expected e.g. '4900-4999')")
    return int(parts[0]), int(parts[1])


def default_config_path(env: Mapping[str, str] | None = None) -> Path:
    """Return the active config file path, respecting KURZWEIL_CONFIG."""
    environ = os.environ if env is None else env
    override = environ.get("KURZWEIL_CONFIG")
    if override:
        return Path(override).expanduser()
    return DEFAULT_CONFIG_FILE


def load_config(
    path: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> AppConfig:
    """Load config from TOML (if present) and apply KURZWEIL_* env overrides."""
    environ = os.environ if env is None else env
    config_path = Path(path).expanduser() if path is not None else default_config_path(environ)

    raw_data: dict[str, dict[str, object]] = {}
    if config_path.is_file():
        file_size = config_path.stat().st_size
        if file_size > MAX_CONFIG_BYTES:
            raise ValueError(
                f"Config file {config_path} exceeds maximum allowed size "
                f"({file_size} > {MAX_CONFIG_BYTES} bytes)"
            )
        with config_path.open("rb") as fh:
            loaded = tomllib.load(fh)
        for section in ("midi", "audio", "safety"):
            if isinstance(loaded.get(section), dict):
                raw_data[section] = dict(loaded[section])

    midi = raw_data.setdefault("midi", {})
    audio = raw_data.setdefault("audio", {})
    safety = raw_data.setdefault("safety", {})

    if "KURZWEIL_MIDI_PORT" in environ:
        midi["port"] = environ["KURZWEIL_MIDI_PORT"]
    if "KURZWEIL_SYSEX_DEVICE_ID" in environ:
        midi["sysex_device_id"] = int(environ["KURZWEIL_SYSEX_DEVICE_ID"])
    if "KURZWEIL_MODEL" in environ:
        midi["model"] = environ["KURZWEIL_MODEL"]

    if "KURZWEIL_AUDIO_DEVICE" in environ:
        audio["device"] = environ["KURZWEIL_AUDIO_DEVICE"]
    if "KURZWEIL_INPUT_CHANNELS" in environ:
        audio["input_channels"] = parse_channel_spec(environ["KURZWEIL_INPUT_CHANNELS"])
    if "KURZWEIL_SAMPLE_RATE" in environ:
        audio["sample_rate"] = environ["KURZWEIL_SAMPLE_RATE"]

    if "KURZWEIL_SCRATCH_RANGE" in environ:
        lo, hi = _parse_scratch_range(environ["KURZWEIL_SCRATCH_RANGE"])
        safety["scratch_id_min"] = lo
        safety["scratch_id_max"] = hi
    if "KURZWEIL_SCRATCH_ID_MIN" in environ:
        safety["scratch_id_min"] = int(environ["KURZWEIL_SCRATCH_ID_MIN"])
    if "KURZWEIL_SCRATCH_ID_MAX" in environ:
        safety["scratch_id_max"] = int(environ["KURZWEIL_SCRATCH_ID_MAX"])

    return AppConfig.model_validate(raw_data)


def save_config(config: AppConfig, path: Path | str | None = None) -> Path:
    """Persist configuration atomically as TOML with restrictive file permissions."""
    config_path = Path(path).expanduser() if path is not None else default_config_path()
    parent = config_path.parent
    created_parent = not parent.exists()
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if created_parent:
        with contextlib.suppress(OSError):
            os.chmod(parent, 0o700)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{config_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = tmp_fh.name
            os.chmod(tmp_path, 0o600)
            tmp_fh.write(config.to_toml())
            tmp_fh.flush()
        os.replace(tmp_path, config_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
    return config_path
