"""Synchronized multi-channel CoreAudio capture engine with TCC, clipping, and adaptive-tail guards."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import sounddevice as sd
import soundfile as sf

from kurzweil_control.audio.devices import (
    AudioDeviceInfo,
    parse_input_channels,
    resolve_device,
)

_EPS = 1e-12
CLIPPING_THRESHOLD_DBFS = -0.5
LOW_SNR_THRESHOLD_DB = 15.0
MAX_CAPTURE_DURATION_S = 60.0
MIN_SAMPLE_RATE_HZ = 8000
MAX_SAMPLE_RATE_HZ = 192000


class AudioCaptureError(RuntimeError):
    """Base error for audio capture failures."""


class AudioPermissionError(AudioCaptureError):
    """Raised when CoreAudio returns exact digital silence indicating missing macOS Microphone TCC permission."""


def _dbfs(val: float) -> float:
    return float(20.0 * np.log10(max(float(val), _EPS)))


def check_tcc_all_zero(audio: np.ndarray, device_name: str = "audio device") -> None:
    """Detect macOS Microphone TCC silent-zero buffers and raise an actionable error."""
    if audio.size == 0:
        raise AudioCaptureError(f"Captured empty audio buffer from {device_name!r}.")
    if bool(np.all(audio == 0.0)):
        raise AudioPermissionError(
            f"Captured exact all-zero digital silence from {device_name!r}. "
            "On macOS, this almost always means the terminal/IDE/Python binary lacks "
            "Microphone permission. Grant access in System Settings -> Privacy & Security -> Microphone "
            "and re-run outside the sandbox."
        )


def compute_level_stats(
    audio: np.ndarray,
    pre_roll_frames: int = 0,
) -> dict[str, Any]:
    """Compute noise floor, peak, RMS, SNR, clipping, and low-SNR flags for a captured buffer."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]

    total = arr.shape[0]
    pre = max(0, min(pre_roll_frames, total - 1)) if total > 1 else 0

    if pre > 0:
        noise_seg = arr[:pre]
        sig_seg = arr[pre:]
    else:
        noise_seg = arr[: max(1, min(total, int(0.05 * total)))]
        sig_seg = arr

    noise_rms = float(np.sqrt(np.mean(noise_seg**2)))
    sig_peak = float(np.max(np.abs(sig_seg)))
    # Measure RMS over active samples (above -45 dB relative to peak) so long reverb tails don't depress SNR
    active_thresh = max(sig_peak * 10.0 ** (-45.0 / 20.0), _EPS)
    frame_amp = np.max(np.abs(sig_seg), axis=1)
    active_mask = frame_amp >= active_thresh
    if np.any(active_mask):
        sig_rms = float(np.sqrt(np.mean(sig_seg[active_mask] ** 2)))
    else:
        sig_rms = float(np.sqrt(np.mean(sig_seg**2)))

    noise_floor_dbfs = _dbfs(noise_rms)
    peak_dbfs = _dbfs(sig_peak)
    rms_dbfs = _dbfs(sig_rms)
    snr_db = float(rms_dbfs - noise_floor_dbfs)

    clipping = peak_dbfs >= CLIPPING_THRESHOLD_DBFS
    low_snr = snr_db < LOW_SNR_THRESHOLD_DB

    warnings: list[str] = []
    if clipping:
        warnings.append(
            f"Audio clipped (peak {peak_dbfs:.2f} dBFS >= {CLIPPING_THRESHOLD_DBFS} dBFS). "
            "Lower the input gain knob on your audio interface or PC4 master volume."
        )
    if low_snr:
        warnings.append(
            f"Low signal-to-noise ratio ({snr_db:.1f} dB < {LOW_SNR_THRESHOLD_DB} dB; "
            f"signal RMS {rms_dbfs:.1f} dBFS vs noise floor {noise_floor_dbfs:.1f} dBFS). "
            "Verify --input-channels L,R matches the physical inputs carrying the Kurzweil."
        )

    return {
        "noise_floor_dbfs": round(noise_floor_dbfs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "snr_db": round(snr_db, 2),
        "clipping": clipping,
        "low_snr": low_snr,
        "warnings": warnings,
    }


@dataclass
class CapturedAudio:
    """Container for a synchronized multi-channel audio capture."""

    samples: np.ndarray  # float32, shape (n_frames, n_channels)
    sample_rate: int
    device_name: str
    input_channels: tuple[int, ...]
    noise_floor_dbfs: float
    peak_dbfs: float
    rms_dbfs: float
    snr_db: float
    clipping: bool
    low_snr: bool
    warnings: list[str] = field(default_factory=list)
    midi_trigger_offset_s: float = 0.0
    hold_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def num_channels(self) -> int:
        return 1 if self.samples.ndim == 1 else int(self.samples.shape[1])

    @property
    def duration_s(self) -> float:
        return float(self.num_frames / self.sample_rate) if self.sample_rate > 0 else 0.0

    def to_stereo(self) -> np.ndarray:
        """Return stereo float32 array of shape (n_frames, 2)."""
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim == 1:
            return np.column_stack([arr, arr])
        if arr.shape[1] == 1:
            return np.repeat(arr, 2, axis=1)
        return arr[:, :2]

    def to_mono(self) -> np.ndarray:
        """Return mono float32 array of shape (n_frames,)."""
        arr = np.asarray(self.samples, dtype=np.float32)
        if arr.ndim == 1:
            return arr
        return np.mean(arr, axis=1, dtype=np.float32)

    def save_wav(self, path: str | Path, subtype: str = "FLOAT") -> Path:
        """Write captured audio to a WAV file (defaults to 32-bit float WAV)."""
        out_path = Path(path)
        if out_path.is_symlink():
            raise ValueError(f"Refusing to write WAV to symlink target: {out_path}")
        if out_path.exists() and out_path.is_dir():
            raise ValueError(f"Refusing to write WAV to a directory: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), np.asarray(self.samples, dtype=np.float32), self.sample_rate, subtype=subtype)
        return out_path

    def summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable capture metadata summary."""
        return {
            "device_name": self.device_name,
            "input_channels": list(self.input_channels),
            "sample_rate": self.sample_rate,
            "num_frames": self.num_frames,
            "num_channels": self.num_channels,
            "duration_s": round(self.duration_s, 4),
            "noise_floor_dbfs": self.noise_floor_dbfs,
            "peak_dbfs": self.peak_dbfs,
            "rms_dbfs": self.rms_dbfs,
            "snr_db": self.snr_db,
            "clipping": self.clipping,
            "low_snr": self.low_snr,
            "midi_trigger_offset_s": round(self.midi_trigger_offset_s, 4),
            "hold_s": round(self.hold_s, 4),
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }


class AudioCaptureEngine:
    """Reliable multi-channel CoreAudio capture using all-channel InputStream + software L/R slicing.

    Opening `channels = max(input_channels)` and slicing `indata[:, [L-1, R-1]]` inside the
    callback avoids PortAudio `CoreAudioSettings(channel_map=...)` `-9998` errors on multi-channel
    USB interfaces and works identically across macOS, Linux, and Windows.
    """

    def __init__(
        self,
        device: str | int | None = "Studio 68c",
        input_channels: str | Sequence[int] = (3, 4),
        sample_rate: int | Literal["auto"] = "auto",
        *,
        blocksize: int = 256,
        force_stereo: bool = True,
        device_info: AudioDeviceInfo | None = None,
        stream_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._device_spec = device
        self._device_info = device_info
        self._input_channels_spec = input_channels
        self._sample_rate_spec = sample_rate
        self.blocksize = int(blocksize)
        self.force_stereo = bool(force_stereo)
        self._stream_factory = stream_factory or sd.InputStream

        if self._sample_rate_spec != "auto" and (
            isinstance(self._sample_rate_spec, bool)
            or not (MIN_SAMPLE_RATE_HZ <= int(self._sample_rate_spec) <= MAX_SAMPLE_RATE_HZ)
        ):
            raise ValueError(
                f"sample_rate must be in {MIN_SAMPLE_RATE_HZ}..{MAX_SAMPLE_RATE_HZ}, "
                f"got {self._sample_rate_spec!r}"
            )

        # Validate channel specification eagerly
        self.input_channels: tuple[int, ...] = parse_input_channels(
            input_channels,
            max_channels=device_info.max_input_channels if device_info else None,
        )

    def resolve(self) -> tuple[AudioDeviceInfo, int, tuple[int, ...]]:
        """Resolve concrete device info, native sample rate, and validated 1-indexed channels."""
        dev = self._device_info or resolve_device(self._device_spec, kind="input")
        channels = parse_input_channels(self.input_channels, max_channels=dev.max_input_channels)
        sr = (
            int(round(dev.default_samplerate))
            if self._sample_rate_spec == "auto"
            else int(self._sample_rate_spec)
        )
        return dev, sr, channels

    def _slice_channels(self, indata: np.ndarray, zero_based_indices: list[int]) -> np.ndarray:
        sliced = indata[:, zero_based_indices].copy()
        if self.force_stereo and sliced.shape[1] == 1:
            sliced = np.repeat(sliced, 2, axis=1)
        return np.asarray(sliced, dtype=np.float32)

    def record_duration(
        self,
        duration_s: float,
        *,
        max_duration_s: float = MAX_CAPTURE_DURATION_S,
        check_tcc: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> CapturedAudio:
        """Record a fixed duration of audio from the configured L/R channels."""
        if not math.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError(f"max_duration_s must be finite and positive, got {max_duration_s}")
        if not math.isfinite(duration_s) or duration_s <= 0 or duration_s > max_duration_s:
            raise ValueError(
                f"duration_s must be finite and in (0, {max_duration_s}], got {duration_s}"
            )

        dev, sr, channels = self.resolve()
        max_ch = max(channels)
        zero_idx = [c - 1 for c in channels]
        chunks: list[np.ndarray] = []
        lock = threading.Lock()

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info, status
            block = self._slice_channels(indata, zero_idx)
            with lock:
                chunks.append(block)

        stream = self._stream_factory(
            device=dev.index,
            channels=max_ch,
            samplerate=sr,
            dtype="float32",
            blocksize=self.blocksize,
            callback=_callback,
        )
        with stream:
            time.sleep(duration_s)

        with lock:
            if not chunks:
                raise AudioCaptureError(f"No audio frames captured from {dev.name!r}.")
            audio = np.concatenate(chunks, axis=0)

        if check_tcc:
            check_tcc_all_zero(audio, dev.name)

        stats = compute_level_stats(audio, pre_roll_frames=0)
        return CapturedAudio(
            samples=audio,
            sample_rate=sr,
            device_name=dev.name,
            input_channels=channels,
            noise_floor_dbfs=stats["noise_floor_dbfs"],
            peak_dbfs=stats["peak_dbfs"],
            rms_dbfs=stats["rms_dbfs"],
            snr_db=stats["snr_db"],
            clipping=stats["clipping"],
            low_snr=stats["low_snr"],
            warnings=stats["warnings"],
            midi_trigger_offset_s=0.0,
            hold_s=duration_s,
            metadata=dict(metadata or {}),
        )

    def record_with_midi(
        self,
        midi_trigger_fn: Callable[[], None],
        hold_s: float,
        *,
        pre_roll_s: float = 0.2,
        max_tail_s: float = 3.5,
        tail_threshold_db: float = 6.0,
        silence_hold_s: float = 0.2,
        min_tail_s: float = 0.25,
        max_duration_s: float = MAX_CAPTURE_DURATION_S,
        check_tcc: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> CapturedAudio:
        """Record synchronized stereo audio around a MIDI playback trigger with adaptive tail stop.

        1. Opens an InputStream covering `max(L, R)` channels and records `pre_roll_s` to stabilize
           USB buffers and profile the ambient noise floor.
        2. Executes `midi_trigger_fn()` (which may block for `hold_s` or return immediately).
        3. Continues recording post-note-off until the sliding 150 ms RMS drops below
           `max(noise_floor_dbfs + tail_threshold_db, -65.0)` for `silence_hold_s` (after at least
           `min_tail_s`), or until `max_tail_s` is reached.
        """
        if not math.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError(f"max_duration_s must be finite and positive, got {max_duration_s}")
        if not math.isfinite(hold_s) or hold_s < 0 or hold_s > max_duration_s:
            raise ValueError(
                f"hold_s must be finite and in [0, {max_duration_s}], got {hold_s}"
            )
        if not math.isfinite(pre_roll_s) or pre_roll_s < 0 or pre_roll_s > max_duration_s:
            raise ValueError(
                f"pre_roll_s must be finite and in [0, {max_duration_s}], got {pre_roll_s}"
            )
        if not math.isfinite(max_tail_s) or max_tail_s < 0 or max_tail_s > max_duration_s:
            raise ValueError(
                f"max_tail_s must be finite and in [0, {max_duration_s}], got {max_tail_s}"
            )
        if not math.isfinite(min_tail_s) or min_tail_s < 0 or not math.isfinite(silence_hold_s) or silence_hold_s < 0:
            raise ValueError("min_tail_s and silence_hold_s must be finite and non-negative.")

        dev, sr, channels = self.resolve()
        max_ch = max(channels)
        zero_idx = [c - 1 for c in channels]
        chunks: list[np.ndarray] = []
        lock = threading.Lock()
        total_frames = 0

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            nonlocal total_frames
            del frames, time_info, status
            block = self._slice_channels(indata, zero_idx)
            with lock:
                chunks.append(block)
                total_frames += block.shape[0]

        stream = self._stream_factory(
            device=dev.index,
            channels=max_ch,
            samplerate=sr,
            dtype="float32",
            blocksize=self.blocksize,
            callback=_callback,
        )

        window_frames = max(1, int(0.15 * sr))
        poll_interval_s = 0.03

        with stream:
            if pre_roll_s > 0:
                time.sleep(pre_roll_s)

            with lock:
                pre_frames = total_frames
                if chunks:
                    pre_audio = np.concatenate(chunks, axis=0)
                    pre_noise_rms = float(np.sqrt(np.mean(pre_audio**2)))
                else:
                    pre_noise_rms = _EPS

            noise_floor_est_db = _dbfs(pre_noise_rms)
            stop_thresh_db = max(noise_floor_est_db + tail_threshold_db, -65.0)

            t_trigger = time.monotonic()
            midi_trigger_fn()
            elapsed = time.monotonic() - t_trigger
            if elapsed < hold_s:
                time.sleep(hold_s - elapsed)

            # Adaptive reverb / release tail capture
            tail_start = time.monotonic()
            quiet_elapsed = 0.0
            while True:
                tail_elapsed = time.monotonic() - tail_start
                if tail_elapsed >= max_tail_s:
                    break

                time.sleep(min(poll_interval_s, max(0.0, max_tail_s - tail_elapsed)))
                tail_elapsed = time.monotonic() - tail_start
                if tail_elapsed < min_tail_s:
                    continue

                with lock:
                    if not chunks:
                        continue
                    collected = 0
                    recent_parts: list[np.ndarray] = []
                    for part in reversed(chunks):
                        recent_parts.append(part)
                        collected += part.shape[0]
                        if collected >= window_frames:
                            break
                    recent = np.concatenate(list(reversed(recent_parts)), axis=0)[-window_frames:]

                recent_rms_db = _dbfs(float(np.sqrt(np.mean(recent**2))))
                if recent_rms_db <= stop_thresh_db:
                    quiet_elapsed += poll_interval_s
                    if quiet_elapsed >= silence_hold_s:
                        break
                else:
                    quiet_elapsed = 0.0

        with lock:
            if not chunks:
                raise AudioCaptureError(f"No audio frames captured from {dev.name!r}.")
            audio = np.concatenate(chunks, axis=0)

        if check_tcc:
            check_tcc_all_zero(audio, dev.name)

        stats = compute_level_stats(audio, pre_roll_frames=pre_frames)
        return CapturedAudio(
            samples=audio,
            sample_rate=sr,
            device_name=dev.name,
            input_channels=channels,
            noise_floor_dbfs=stats["noise_floor_dbfs"],
            peak_dbfs=stats["peak_dbfs"],
            rms_dbfs=stats["rms_dbfs"],
            snr_db=stats["snr_db"],
            clipping=stats["clipping"],
            low_snr=stats["low_snr"],
            warnings=stats["warnings"],
            midi_trigger_offset_s=float(pre_frames / sr),
            hold_s=hold_s,
            metadata=dict(metadata or {}),
        )

    def session(
        self,
        *,
        pre_roll_s: float = 0.15,
        check_tcc: bool = True,
    ) -> PersistentCaptureSession:
        """Open a persistent CoreAudio InputStream for fast back-to-back MIDI captures."""
        return PersistentCaptureSession(self, pre_roll_s=pre_roll_s, check_tcc=check_tcc)


class PersistentCaptureSession:
    """Context manager keeping one CoreAudio InputStream open across an entire cloning batch.

    Eliminates per-trial PortAudio stream open/close latency and redundant 200 ms noise-floor
    pre-rolls across audition, optimization, and verification sweeps.
    """

    def __init__(
        self,
        engine: AudioCaptureEngine,
        *,
        pre_roll_s: float = 0.15,
        check_tcc: bool = True,
    ) -> None:
        if not math.isfinite(pre_roll_s) or pre_roll_s < 0 or pre_roll_s > MAX_CAPTURE_DURATION_S:
            raise ValueError(f"pre_roll_s must be finite and in [0, {MAX_CAPTURE_DURATION_S}], got {pre_roll_s}")
        self._engine = engine
        self._pre_roll_s = float(pre_roll_s)
        self._check_tcc = bool(check_tcc)

        self._dev: AudioDeviceInfo | None = None
        self._sr: int = 0
        self._channels: tuple[int, ...] = ()
        self._stream: Any = None
        self._lock = threading.Lock()
        self._recording = False
        self._chunks: list[np.ndarray] = []
        self._total_frames = 0
        self.noise_floor_dbfs: float = -70.0

    def __enter__(self) -> PersistentCaptureSession:
        dev, sr, channels = self._engine.resolve()
        self._dev = dev
        self._sr = sr
        self._channels = channels
        max_ch = max(channels)
        zero_idx = [c - 1 for c in channels]

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info, status
            block = self._engine._slice_channels(indata, zero_idx)
            with self._lock:
                if self._recording:
                    self._chunks.append(block)
                    self._total_frames += block.shape[0]

        self._stream = self._engine._stream_factory(
            device=dev.index,
            channels=max_ch,
            samplerate=sr,
            dtype="float32",
            blocksize=self._engine.blocksize,
            callback=_callback,
        )
        self._stream.__enter__()

        # Measure ambient noise floor once at session startup
        if self._pre_roll_s > 0:
            with self._lock:
                self._chunks = []
                self._total_frames = 0
                self._recording = True
            time.sleep(self._pre_roll_s)
            with self._lock:
                self._recording = False
                pre_chunks = list(self._chunks)
                self._chunks = []
                self._total_frames = 0
            if pre_chunks:
                pre_audio = np.concatenate(pre_chunks, axis=0)
                if self._check_tcc:
                    check_tcc_all_zero(pre_audio, dev.name)
                pre_rms = float(np.sqrt(np.mean(pre_audio.astype(np.float64) ** 2)))
                self.noise_floor_dbfs = round(_dbfs(pre_rms), 2)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with self._lock:
            self._recording = False
            self._chunks = []
            self._total_frames = 0
        if self._stream is not None:
            self._stream.__exit__(exc_type, exc, tb)
            self._stream = None

    def record_event(
        self,
        midi_trigger_fn: Callable[[], None],
        hold_s: float,
        *,
        settle_s: float = 0.03,
        max_tail_s: float = 1.5,
        tail_threshold_db: float = 8.0,
        silence_hold_s: float = 0.12,
        min_tail_s: float = 0.2,
        max_duration_s: float = MAX_CAPTURE_DURATION_S,
        check_tcc: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CapturedAudio:
        """Capture one MIDI-triggered event on the already-open stream with fast adaptive tail stop."""
        if self._stream is None or self._dev is None:
            raise AudioCaptureError("PersistentCaptureSession is not active (use as context manager).")
        if not math.isfinite(hold_s) or hold_s < 0 or hold_s > max_duration_s:
            raise ValueError(f"hold_s must be finite and in [0, {max_duration_s}], got {hold_s}")
        if not math.isfinite(settle_s) or settle_s < 0 or settle_s > max_duration_s:
            raise ValueError(f"settle_s must be finite and in [0, {max_duration_s}], got {settle_s}")
        if not math.isfinite(max_tail_s) or max_tail_s < 0 or max_tail_s > max_duration_s:
            raise ValueError(f"max_tail_s must be finite and in [0, {max_duration_s}], got {max_tail_s}")

        sr = self._sr
        dev = self._dev
        window_frames = max(1, int(0.12 * sr))
        poll_interval_s = 0.025
        stop_thresh_db = max(self.noise_floor_dbfs + tail_threshold_db, -62.0)

        with self._lock:
            self._chunks = []
            self._total_frames = 0
            self._recording = True

        try:
            if settle_s > 0:
                time.sleep(settle_s)
            with self._lock:
                pre_frames = self._total_frames

            t_trigger = time.monotonic()
            midi_trigger_fn()
            elapsed = time.monotonic() - t_trigger
            if elapsed < hold_s:
                time.sleep(hold_s - elapsed)

            tail_start = time.monotonic()
            quiet_elapsed = 0.0
            while True:
                tail_elapsed = time.monotonic() - tail_start
                if tail_elapsed >= max_tail_s:
                    break
                time.sleep(min(poll_interval_s, max(0.0, max_tail_s - tail_elapsed)))
                tail_elapsed = time.monotonic() - tail_start
                if tail_elapsed < min_tail_s:
                    continue

                with self._lock:
                    if not self._chunks:
                        continue
                    collected = 0
                    recent_parts: list[np.ndarray] = []
                    for part in reversed(self._chunks):
                        recent_parts.append(part)
                        collected += part.shape[0]
                        if collected >= window_frames:
                            break
                    recent = np.concatenate(list(reversed(recent_parts)), axis=0)[-window_frames:]

                recent_rms_db = _dbfs(float(np.sqrt(np.mean(recent**2))))
                if recent_rms_db <= stop_thresh_db:
                    quiet_elapsed += poll_interval_s
                    if quiet_elapsed >= silence_hold_s:
                        break
                else:
                    quiet_elapsed = 0.0
        finally:
            with self._lock:
                self._recording = False
                captured_chunks = list(self._chunks)
                self._chunks = []
                self._total_frames = 0

        if not captured_chunks:
            raise AudioCaptureError(f"No audio frames captured from {dev.name!r}.")
        audio = np.concatenate(captured_chunks, axis=0)

        eff_tcc = self._check_tcc if check_tcc is None else bool(check_tcc)
        if eff_tcc:
            check_tcc_all_zero(audio, dev.name)

        stats = compute_level_stats(audio, pre_roll_frames=pre_frames)
        return CapturedAudio(
            samples=audio,
            sample_rate=sr,
            device_name=dev.name,
            input_channels=self._channels,
            noise_floor_dbfs=stats["noise_floor_dbfs"],
            peak_dbfs=stats["peak_dbfs"],
            rms_dbfs=stats["rms_dbfs"],
            snr_db=stats["snr_db"],
            clipping=stats["clipping"],
            low_snr=stats["low_snr"],
            warnings=stats["warnings"],
            midi_trigger_offset_s=float(pre_frames / sr),
            hold_s=hold_s,
            metadata=dict(metadata or {}),
        )
