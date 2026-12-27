"""macOS CoreAudio / PortAudio device discovery, channel parsing, and live input probing."""

from __future__ import annotations

import ctypes
import math
import platform
import struct
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
import sounddevice as sd
from pydantic import BaseModel, Field

_EPS = 1e-12
_COREAUDIO_FRAMEWORK = "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"
_COREFOUNDATION_FRAMEWORK = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
MAX_COREAUDIO_INPUT_CHANNELS = 256
MAX_PROBE_DURATION_S = 60.0
MIN_SAMPLE_RATE_HZ = 8000
MAX_SAMPLE_RATE_HZ = 192000


class AudioDeviceNotFoundError(LookupError):
    """Raised when a requested audio device cannot be resolved."""


class AudioDeviceInfo(BaseModel):
    """Structured audio device metadata enriched with macOS CoreAudio channel labels."""

    index: int
    name: str
    uid: str | None = None
    hostapi: str = ""
    max_input_channels: int = 0
    max_output_channels: int = 0
    default_samplerate: float = 48000.0
    supported_samplerates: list[int] = Field(default_factory=list)
    is_default_input: bool = False
    is_default_output: bool = False
    input_channel_labels: dict[int, str] = Field(default_factory=dict)
    input_latency_s: float = 0.0
    output_latency_s: float = 0.0

    def channel_label(self, ch_1based: int) -> str:
        """Return human-readable label for a 1-indexed input channel."""
        return self.input_channel_labels.get(ch_1based, f"Input {ch_1based}")


class ChannelMeterResult(BaseModel):
    """Signal metering metrics for one physical 1-indexed input channel."""

    channel: int
    label: str
    noise_floor_dbfs: float
    peak_dbfs: float
    rms_dbfs: float
    snr_db: float
    active: bool


class InputProbeResult(BaseModel):
    """Result of probing all input channels of an audio interface."""

    device_name: str
    sample_rate: int
    channels: list[ChannelMeterResult]
    recommended_channels: tuple[int, ...]
    warnings: list[str] = Field(default_factory=list)


def _fourcc(code: str) -> int:
    return int(struct.unpack(">I", code.encode("ascii"))[0])


def _query_coreaudio_metadata() -> dict[str, dict[str, Any]]:
    """Query CoreAudio HAL on macOS for UIDs, supported sample rates, and 1-indexed channel names.

    Returns a mapping keyed by CoreAudio device name. Gracefully returns an empty dict on
    non-macOS platforms or if CoreAudio HAL access is unavailable (e.g. sandboxed).
    """
    if platform.system() != "Darwin":
        return {}

    try:
        ca = ctypes.CDLL(_COREAUDIO_FRAMEWORK)
        cf = ctypes.CDLL(_COREFOUNDATION_FRAMEWORK)
    except OSError:
        return {}

    class AudioObjectPropertyAddress(ctypes.Structure):
        _fields_ = [
            ("mSelector", ctypes.c_uint32),
            ("mScope", ctypes.c_uint32),
            ("mElement", ctypes.c_uint32),
        ]

    class AudioValueRange(ctypes.Structure):
        _fields_ = [
            ("mMinimum", ctypes.c_double),
            ("mMaximum", ctypes.c_double),
        ]

    sys_obj = 1
    scope_global = _fourcc("glob")
    scope_input = _fourcc("inpt")
    prop_devices = _fourcc("dev#")
    prop_name = _fourcc("lnam")
    prop_uid = _fourcc("uid ")
    prop_stream_cfg = _fourcc("slay")
    prop_avail_sr = _fourcc("nsr#")
    prop_elem_name = _fourcc("lchn")

    ca.AudioObjectGetPropertyDataSize.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(AudioObjectPropertyAddress),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    ca.AudioObjectGetPropertyDataSize.restype = ctypes.c_int32

    ca.AudioObjectGetPropertyData.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(AudioObjectPropertyAddress),
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    ca.AudioObjectGetPropertyData.restype = ctypes.c_int32

    cf.CFStringGetCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_uint32,
    ]
    cf.CFStringGetCString.restype = ctypes.c_bool
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    cf.CFRelease.restype = None

    def cfstr_to_py(ptr: int | None) -> str | None:
        if not ptr:
            return None
        try:
            buf = ctypes.create_string_buffer(1024)
            ok = cf.CFStringGetCString(ptr, buf, 1024, 0x08000100)  # kCFStringEncodingUTF8
            return buf.value.decode("utf-8", errors="replace") if ok else None
        finally:
            cf.CFRelease(ptr)

    def get_prop_size(
        obj_id: int, selector: int, scope: int = scope_global, elem: int = 0
    ) -> int:
        addr = AudioObjectPropertyAddress(selector, scope, elem)
        size = ctypes.c_uint32(0)
        err = ca.AudioObjectGetPropertyDataSize(
            obj_id, ctypes.byref(addr), 0, None, ctypes.byref(size)
        )
        return int(size.value) if err == 0 else 0

    def get_cfstr(
        obj_id: int, selector: int, scope: int = scope_global, elem: int = 0
    ) -> str | None:
        addr = AudioObjectPropertyAddress(selector, scope, elem)
        val = ctypes.c_void_p(0)
        size = ctypes.c_uint32(ctypes.sizeof(val))
        err = ca.AudioObjectGetPropertyData(
            obj_id, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(val)
        )
        if err != 0 or not val.value:
            return None
        return cfstr_to_py(val.value)

    def get_input_channels(dev_id: int) -> int:
        sz = get_prop_size(dev_id, prop_stream_cfg, scope_input)
        if sz < 4:
            return 0
        buf = ctypes.create_string_buffer(sz)
        addr = AudioObjectPropertyAddress(prop_stream_cfg, scope_input, 0)
        size = ctypes.c_uint32(len(buf.raw))
        err = ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(addr), 0, None, ctypes.byref(size), buf
        )
        if err != 0 or size.value < 4:
            return 0
        actual_len = min(int(size.value), len(buf.raw))
        num_bufs = struct.unpack_from("<I", buf.raw, 0)[0]
        total = 0
        offset = 8  # 64-bit AudioBufferList alignment
        for _ in range(num_bufs):
            if offset + 4 > actual_len:
                break
            total += int(struct.unpack_from("<I", buf.raw, offset)[0])
            if total >= MAX_COREAUDIO_INPUT_CHANNELS:
                return MAX_COREAUDIO_INPUT_CHANNELS
            offset += 16
        return min(total, MAX_COREAUDIO_INPUT_CHANNELS)

    def get_supported_rates(dev_id: int) -> list[int]:
        sz = get_prop_size(dev_id, prop_avail_sr, scope_global)
        entry_sz = ctypes.sizeof(AudioValueRange)
        count = sz // entry_sz
        if count <= 0:
            return []
        arr = (AudioValueRange * count)()
        addr = AudioObjectPropertyAddress(prop_avail_sr, scope_global, 0)
        size = ctypes.c_uint32(ctypes.sizeof(arr))
        err = ca.AudioObjectGetPropertyData(
            dev_id, ctypes.byref(addr), 0, None, ctypes.byref(size), arr
        )
        if err != 0:
            return []
        actual_count = min(count, int(size.value) // entry_sz)
        rates: set[int] = set()
        for idx in range(actual_count):
            r = arr[idx]
            if r.mMinimum == r.mMaximum:
                rates.add(int(round(r.mMinimum)))
            else:
                for std in (44100, 48000, 88200, 96000, 176400, 192000):
                    if r.mMinimum <= std <= r.mMaximum:
                        rates.add(std)
        return sorted(rates)

    sz = get_prop_size(sys_obj, prop_devices)
    dev_entry_sz = ctypes.sizeof(ctypes.c_uint32)
    n = sz // dev_entry_sz
    if n <= 0:
        return {}

    dev_ids = (ctypes.c_uint32 * n)()
    addr = AudioObjectPropertyAddress(prop_devices, scope_global, 0)
    size = ctypes.c_uint32(ctypes.sizeof(dev_ids))
    if (
        ca.AudioObjectGetPropertyData(
            sys_obj, ctypes.byref(addr), 0, None, ctypes.byref(size), dev_ids
        )
        != 0
    ):
        return {}

    actual_n = min(n, int(size.value) // dev_entry_sz)
    result: dict[str, dict[str, Any]] = {}
    for idx in range(actual_n):
        did = int(dev_ids[idx])
        name = get_cfstr(did, prop_name)
        if not name:
            continue
        uid = get_cfstr(did, prop_uid)
        in_ch = min(get_input_channels(did), MAX_COREAUDIO_INPUT_CHANNELS)
        rates = get_supported_rates(did)
        labels: dict[int, str] = {}
        for ch in range(1, in_ch + 1):
            label = get_cfstr(did, prop_elem_name, scope_input, ch)
            if label and label.strip():
                labels[ch] = label.strip()
            else:
                labels[ch] = f"Input {ch}"
        result[name] = {
            "uid": uid,
            "supported_samplerates": rates,
            "input_channel_labels": labels,
        }
    return result


def list_audio_devices(input_only: bool = False) -> list[AudioDeviceInfo]:
    """Enumerate available audio devices with macOS CoreAudio 1-indexed channel labels."""
    raw_devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    ca_meta = _query_coreaudio_metadata()

    default_in, default_out = sd.default.device
    devices: list[AudioDeviceInfo] = []

    for idx, dev in enumerate(raw_devices):
        max_in = int(dev.get("max_input_channels", 0))
        max_out = int(dev.get("max_output_channels", 0))
        if input_only and max_in <= 0:
            continue

        name = str(dev.get("name", f"Device {idx}"))
        hostapi_idx = int(dev.get("hostapi", 0))
        hostapi_name = (
            str(hostapis[hostapi_idx].get("name", ""))
            if 0 <= hostapi_idx < len(hostapis)
            else ""
        )
        meta = ca_meta.get(name, {})
        labels: dict[int, str] = dict(meta.get("input_channel_labels", {}))
        for ch in range(1, max_in + 1):
            labels.setdefault(ch, f"Input {ch}")

        devices.append(
            AudioDeviceInfo(
                index=idx,
                name=name,
                uid=meta.get("uid"),
                hostapi=hostapi_name,
                max_input_channels=max_in,
                max_output_channels=max_out,
                default_samplerate=float(dev.get("default_samplerate", 48000.0)),
                supported_samplerates=list(meta.get("supported_samplerates", [])),
                is_default_input=(idx == default_in),
                is_default_output=(idx == default_out),
                input_channel_labels=labels,
                input_latency_s=float(dev.get("default_low_input_latency", 0.0)),
                output_latency_s=float(dev.get("default_low_output_latency", 0.0)),
            )
        )

    return devices


def resolve_device(
    name_or_index: str | int | None = None,
    *,
    kind: Literal["input", "output"] = "input",
    devices: Sequence[AudioDeviceInfo] | None = None,
) -> AudioDeviceInfo:
    """Resolve an audio device by exact index, UID, exact name, or case-insensitive substring."""
    all_devs = (
        list(devices)
        if devices is not None
        else list_audio_devices(input_only=(kind == "input"))
    )
    if kind == "input":
        candidates = [d for d in all_devs if d.max_input_channels > 0]
    else:
        candidates = [d for d in all_devs if d.max_output_channels > 0]

    if not candidates:
        raise AudioDeviceNotFoundError(
            f"No CoreAudio/PortAudio {kind} devices found. "
            "On macOS, ensure CoreAudio access is permitted and your audio interface is connected."
        )

    if name_or_index is None:
        flag = "is_default_input" if kind == "input" else "is_default_output"
        for d in candidates:
            if getattr(d, flag):
                return d
        return candidates[0]

    if isinstance(name_or_index, bool):
        raise ValueError("Audio device identifier cannot be a boolean.")

    if isinstance(name_or_index, int) or (
        isinstance(name_or_index, str) and name_or_index.strip().isdigit()
    ):
        idx = int(name_or_index)
        for d in candidates:
            if d.index == idx:
                return d
        avail = ", ".join(f"[{d.index}] {d.name}" for d in candidates)
        raise AudioDeviceNotFoundError(
            f"Audio {kind} device index {idx} not found. Available: {avail}"
        )

    query = str(name_or_index).strip()
    query_lower = query.lower()

    # 1. Exact name or UID match
    for d in candidates:
        if d.name.lower() == query_lower or (d.uid and d.uid.lower() == query_lower):
            return d

    # 2. Substring match
    matches = [d for d in candidates if query_lower in d.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(f"[{d.index}] {d.name}" for d in matches)
        raise AudioDeviceNotFoundError(
            f"Ambiguous audio {kind} device {query!r}; matches: {names}"
        )

    avail = ", ".join(f"[{d.index}] {d.name} ({d.max_input_channels}ch)" for d in candidates)
    raise AudioDeviceNotFoundError(
        f"Audio {kind} device {query!r} not found. Available: {avail}"
    )


def parse_input_channels(
    spec: str | Sequence[int],
    max_channels: int | None = None,
) -> tuple[int, ...]:
    """Parse and validate 1-indexed mono ('3') or stereo ('3,4') input channel selection."""
    if isinstance(spec, str):
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if not parts:
            raise ValueError("Input channels specification cannot be empty (expected e.g. '3,4' or '3').")
        try:
            channels = tuple(int(p) for p in parts)
        except ValueError as exc:
            raise ValueError(
                f"Invalid input channels {spec!r}: expected 1-indexed integers like '3,4' or '1'."
            ) from exc
    else:
        parsed: list[int] = []
        for c in spec:
            if isinstance(c, bool) or not isinstance(c, int):
                raise ValueError(
                    f"Input channels must be 1-indexed integers (not {type(c).__name__}): {spec!r}"
                )
            parsed.append(c)
        channels = tuple(parsed)

    if len(channels) not in (1, 2):
        raise ValueError(
            f"Expected 1 (mono) or 2 (stereo L,R) input channels, got {len(channels)}: {channels}"
        )
    if any(c < 1 for c in channels):
        raise ValueError(
            f"Input channels must be 1-indexed (>= 1), got {channels}."
        )
    if len(channels) == 2 and channels[0] == channels[1]:
        raise ValueError(
            f"Stereo L/R input channels must be distinct (use mono '{channels[0]}' for a single jack), got {channels}."
        )
    if max_channels is not None:
        out_of_range = [c for c in channels if c > max_channels]
        if out_of_range:
            raise ValueError(
                f"Requested input channel(s) {out_of_range} exceed device's {max_channels} available input channel(s)."
            )
    return channels


def _dbfs(value: float) -> float:
    return float(20.0 * np.log10(max(float(value), _EPS)))


def probe_inputs(
    device: str | int | None = None,
    midi_player: Any | None = None,
    *,
    note: int = 60,
    velocity: int = 72,
    duration_s: float = 0.4,
    midi_channel: int = 0,
    pre_roll_s: float = 0.3,
    post_roll_s: float = 0.35,
    snr_threshold_db: float = 12.0,
    sample_rate: int | Literal["auto"] = "auto",
    stream_factory: Callable[..., Any] | None = None,
) -> InputProbeResult:
    """Measure noise floor across all device inputs, trigger a gentle MIDI note, and identify active L/R channels."""
    from kurzweil_control.audio.capture import check_tcc_all_zero

    if not math.isfinite(duration_s) or duration_s <= 0 or duration_s > MAX_PROBE_DURATION_S:
        raise ValueError(f"duration_s must be finite and in (0, {MAX_PROBE_DURATION_S}], got {duration_s}")
    if not math.isfinite(pre_roll_s) or pre_roll_s < 0 or pre_roll_s > MAX_PROBE_DURATION_S:
        raise ValueError(f"pre_roll_s must be finite and in [0, {MAX_PROBE_DURATION_S}], got {pre_roll_s}")
    if not math.isfinite(post_roll_s) or post_roll_s < 0 or post_roll_s > MAX_PROBE_DURATION_S:
        raise ValueError(f"post_roll_s must be finite and in [0, {MAX_PROBE_DURATION_S}], got {post_roll_s}")

    dev = resolve_device(device, kind="input")
    if sample_rate == "auto":
        sr = int(round(dev.default_samplerate))
    else:
        if isinstance(sample_rate, bool) or not MIN_SAMPLE_RATE_HZ <= int(sample_rate) <= MAX_SAMPLE_RATE_HZ:
            raise ValueError(
                f"sample_rate must be in {MIN_SAMPLE_RATE_HZ}..{MAX_SAMPLE_RATE_HZ}, got {sample_rate!r}"
            )
        sr = int(sample_rate)
    max_ch = dev.max_input_channels
    chunks: list[np.ndarray] = []

    def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info, status
        chunks.append(indata.copy())

    factory = stream_factory or sd.InputStream
    stream = factory(
        device=dev.index,
        channels=max_ch,
        samplerate=sr,
        dtype="float32",
        blocksize=256,
        callback=_callback,
    )

    with stream:
        time.sleep(pre_roll_s)
        pre_frames = sum(c.shape[0] for c in chunks)
        t0 = time.monotonic()
        if midi_player is not None:
            midi_player.play_note(
                note=note,
                velocity=velocity,
                duration_s=duration_s,
                channel=midi_channel,
            )
        elapsed = time.monotonic() - t0
        if elapsed < duration_s:
            time.sleep(duration_s - elapsed)
        time.sleep(post_roll_s)

    if not chunks:
        raise RuntimeError(f"No audio frames received from {dev.name!r}.")

    audio = np.concatenate(chunks, axis=0)
    check_tcc_all_zero(audio, dev.name)

    pre_frames = max(1, min(pre_frames, audio.shape[0] - 1))
    noise_seg = audio[:pre_frames]
    active_seg = audio[pre_frames:]

    meters: list[ChannelMeterResult] = []
    warnings: list[str] = []

    for ch_idx in range(max_ch):
        ch_num = ch_idx + 1
        noise_rms = float(np.sqrt(np.mean(noise_seg[:, ch_idx] ** 2)))
        sig_rms = float(np.sqrt(np.mean(active_seg[:, ch_idx] ** 2)))
        sig_peak = float(np.max(np.abs(active_seg[:, ch_idx])))

        noise_db = _dbfs(noise_rms)
        rms_db = _dbfs(sig_rms)
        peak_db = _dbfs(sig_peak)
        snr_db = float(rms_db - noise_db)
        peak_snr_db = float(peak_db - noise_db)
        is_active = (snr_db >= snr_threshold_db or peak_snr_db >= snr_threshold_db + 6.0) and peak_db > -55.0

        if peak_db >= -0.5:
            warnings.append(
                f"Channel {ch_num} ({dev.channel_label(ch_num)}) clipped at {peak_db:.1f} dBFS; lower preamp gain."
            )

        meters.append(
            ChannelMeterResult(
                channel=ch_num,
                label=dev.channel_label(ch_num),
                noise_floor_dbfs=round(noise_db, 2),
                peak_dbfs=round(peak_db, 2),
                rms_dbfs=round(rms_db, 2),
                snr_db=round(snr_db, 2),
                active=is_active,
            )
        )

    active_channels = sorted(
        [m for m in meters if m.active], key=lambda m: m.rms_dbfs, reverse=True
    )
    if len(active_channels) >= 2:
        top_two = sorted([active_channels[0].channel, active_channels[1].channel])
        recommended: tuple[int, ...] = (top_two[0], top_two[1])
    elif len(active_channels) == 1:
        recommended = (active_channels[0].channel,)
    else:
        recommended = ()
        warnings.append(
            "No active keyboard signal detected above threshold. Check Kurzweil volume, audio cables, and MIDI port."
        )

    return InputProbeResult(
        device_name=dev.name,
        sample_rate=sr,
        channels=meters,
        recommended_channels=recommended,
        warnings=warnings,
    )
