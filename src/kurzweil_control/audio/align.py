"""Onset detection, sub-millisecond envelope cross-correlation alignment, and loudness matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel
from scipy import signal

_EPS = 1e-12


class OnsetResult(BaseModel):
    """Detected audio onset location within a buffer."""

    onset_sample: int
    onset_time_s: float
    peak_sample: int
    confidence: float
    method: str


@dataclass
class AlignmentResult:
    """Result of aligning and optionally loudness-matching a candidate capture to a target."""

    target: np.ndarray  # float32, shape (n_frames, 2)
    candidate: np.ndarray  # float32, shape (n_frames, 2)
    sample_rate: int
    lag_samples: int
    lag_ms: float
    target_onset_sample: int
    candidate_onset_sample: int
    gain_db: float
    correlation: float


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Normalize any 1D or 2D audio array into float32 stereo shape (n_frames, 2)."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.column_stack([arr, arr]).astype(np.float32, copy=False)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1).astype(np.float32, copy=False)
    return arr[:, :2].astype(np.float32, copy=False)


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert mono or stereo audio into float32 1D mono array."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    return np.mean(arr, axis=1, dtype=np.float32)


def _smoothed_envelope(mono: np.ndarray, sr: int, smooth_ms: float = 2.0) -> np.ndarray:
    """Compute a zero-phase smoothed amplitude envelope using absolute value + moving RMS."""
    if mono.size == 0:
        return np.zeros(0, dtype=np.float64)
    win = min(mono.size, max(1, int(round(sr * smooth_ms / 1000.0))))
    sq = mono.astype(np.float64) ** 2
    kernel = np.ones(win, dtype=np.float64) / float(win)
    rms = np.sqrt(np.maximum(np.convolve(sq, kernel, mode="same"), 0.0))
    return rms


def _k_weight_filter(mono: np.ndarray, sr: int) -> np.ndarray:
    """Approximate ITU-R BS.1770 K-weighting (high-pass 60 Hz + gentle high-shelf) for LUFS-like matching."""
    if mono.size < 16 or sr <= 0:
        return mono
    # Stage 1: 2nd-order high-pass at 60 Hz
    sos_hp = signal.butter(2, min(60.0 / (0.5 * sr), 0.99), btype="highpass", output="sos")
    y = signal.sosfilt(sos_hp, mono.astype(np.float64))
    return np.asarray(y, dtype=np.float32)


def match_loudness(
    target: np.ndarray,
    candidate: np.ndarray,
    *,
    sr: int = 48000,
    mode: Literal["rms", "lufs_approx"] = "rms",
    active_threshold_db: float = -45.0,
) -> tuple[np.ndarray, float]:
    """Scale candidate amplitude to match target active loudness; returns (scaled_candidate, gain_db)."""
    t_mono = to_mono(target)
    c_mono = to_mono(candidate)

    if mode == "lufs_approx":
        t_eval = _k_weight_filter(t_mono, sr)
        c_eval = _k_weight_filter(c_mono, sr)
    else:
        t_eval = t_mono
        c_eval = c_mono

    def _active_rms(x: np.ndarray) -> float:
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak <= _EPS:
            return _EPS
        thresh = peak * 10.0 ** (active_threshold_db / 20.0)
        mask = np.abs(x) >= thresh
        if np.any(mask):
            return float(np.sqrt(np.mean(x[mask].astype(np.float64) ** 2)))
        return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

    t_rms = _active_rms(t_eval)
    c_rms = _active_rms(c_eval)

    if c_rms <= _EPS or t_rms <= _EPS:
        return np.asarray(candidate, dtype=np.float32).copy(), 0.0

    gain = float(np.clip(t_rms / c_rms, 10.0 ** (-40.0 / 20.0), 10.0 ** (40.0 / 20.0)))
    gain_db = float(20.0 * np.log10(gain))
    scaled = (np.asarray(candidate, dtype=np.float32) * gain).astype(np.float32)
    return scaled, round(gain_db, 3)


def detect_onset(
    audio: np.ndarray,
    sr: int,
    noise_floor_dbfs: float | None = None,
    *,
    search_start_s: float = 0.0,
    search_end_s: float | None = None,
) -> OnsetResult:
    """Detect the true start of a note/event using noise-floor-aware envelope backtracking."""
    mono = to_mono(audio)
    n = mono.size
    if n == 0:
        return OnsetResult(onset_sample=0, onset_time_s=0.0, peak_sample=0, confidence=0.0, method="empty")

    start_idx = max(0, min(n - 1, int(round(search_start_s * sr))))
    end_idx = n if search_end_s is None else max(start_idx + 1, min(n, int(round(search_end_s * sr))))
    region = mono[start_idx:end_idx]

    env = _smoothed_envelope(region, sr, smooth_ms=2.0)
    peak_local = int(np.argmax(env))
    peak_val = float(env[peak_local])
    if peak_val <= _EPS:
        return OnsetResult(
            onset_sample=start_idx,
            onset_time_s=float(start_idx / sr),
            peak_sample=start_idx,
            confidence=0.0,
            method="silence",
        )

    if noise_floor_dbfs is not None:
        noise_amp = 10.0 ** (noise_floor_dbfs / 20.0)
    else:
        # Estimate noise floor from quietest 10% of envelope frames
        noise_amp = float(np.percentile(env, 10))
        noise_amp = max(noise_amp, peak_val * 10.0 ** (-55.0 / 20.0))

    high_thresh = min(peak_val * 0.5, max(noise_amp * 4.0, peak_val * 10.0 ** (-30.0 / 20.0)))
    low_thresh = min(high_thresh * 0.5, max(noise_amp * 1.45, peak_val * 10.0 ** (-44.0 / 20.0)))

    above_high = np.flatnonzero(env >= high_thresh)
    if above_high.size == 0:
        onset_local = peak_local
        conf = 0.3
    else:
        first_high = int(above_high[0])
        onset_local = first_high
        # Backtrack to the start of the rising edge
        while onset_local > 0 and env[onset_local] > low_thresh and env[onset_local - 1] <= env[onset_local]:
            onset_local -= 1
        snr_ratio = peak_val / max(noise_amp, _EPS)
        conf = float(np.clip(np.log10(max(snr_ratio, 1.0)) / 2.5, 0.0, 1.0))

    onset_sample = start_idx + onset_local
    return OnsetResult(
        onset_sample=onset_sample,
        onset_time_s=round(float(onset_sample / sr), 6),
        peak_sample=start_idx + peak_local,
        confidence=round(conf, 3),
        method="envelope_backtrack",
    )


def trim_to_onset(
    audio: np.ndarray,
    sr: int,
    *,
    noise_floor_dbfs: float | None = None,
    pre_onset_ms: float = 5.0,
    max_duration_s: float | None = None,
) -> tuple[np.ndarray, OnsetResult]:
    """Trim leading silence ahead of the detected onset, preserving a small pre-onset margin."""
    stereo = ensure_stereo(audio)
    onset = detect_onset(stereo, sr, noise_floor_dbfs=noise_floor_dbfs)
    pre_samples = max(0, int(round(sr * pre_onset_ms / 1000.0)))
    start = max(0, onset.onset_sample - pre_samples)
    trimmed = stereo[start:]
    if max_duration_s is not None:
        max_samples = max(1, int(round(sr * max_duration_s)))
        trimmed = trimmed[:max_samples]
    return trimmed, onset


def _shift_stereo(audio: np.ndarray, shift_samples: int, target_len: int) -> np.ndarray:
    """Shift a stereo signal by `shift_samples` (>0 delays signal, <0 advances signal) and fit to `target_len`."""
    out = np.zeros((target_len, audio.shape[1]), dtype=np.float32)
    if shift_samples >= 0:
        src_start = 0
        dst_start = shift_samples
    else:
        src_start = -shift_samples
        dst_start = 0

    if src_start >= audio.shape[0] or dst_start >= target_len:
        return out

    copy_len = min(audio.shape[0] - src_start, target_len - dst_start)
    if copy_len > 0:
        out[dst_start : dst_start + copy_len] = audio[src_start : src_start + copy_len]
    return out


def align_to_reference(
    target: np.ndarray,
    candidate: np.ndarray,
    sr: int,
    *,
    max_lag_ms: float = 30.0,
    target_noise_floor_dbfs: float | None = None,
    candidate_noise_floor_dbfs: float | None = None,
    pre_onset_ms: float = 10.0,
    normalize_loudness: bool = True,
    loudness_mode: Literal["rms", "lufs_approx"] = "rms",
) -> AlignmentResult:
    """Align candidate audio to target using coarse onset trimming + envelope cross-correlation.

    Eliminates variable USB MIDI -> PC4 DSP -> CoreAudio ADC round-trip latency jitter before
    computing STFT, envelope, and spectral comparison metrics.
    """
    t_stereo = ensure_stereo(target)
    c_stereo = ensure_stereo(candidate)

    if t_stereo.shape[0] == 0 or c_stereo.shape[0] == 0:
        target_len = t_stereo.shape[0]
        return AlignmentResult(
            target=t_stereo.astype(np.float32, copy=False),
            candidate=np.zeros((target_len, 2), dtype=np.float32),
            sample_rate=sr,
            lag_samples=0,
            lag_ms=0.0,
            target_onset_sample=0,
            candidate_onset_sample=0,
            gain_db=0.0,
            correlation=0.0,
        )

    t_onset = detect_onset(t_stereo, sr, noise_floor_dbfs=target_noise_floor_dbfs)
    c_onset = detect_onset(c_stereo, sr, noise_floor_dbfs=candidate_noise_floor_dbfs)

    pre_samples = max(0, int(round(sr * pre_onset_ms / 1000.0)))
    t_start = max(0, t_onset.onset_sample - pre_samples)
    c_start = max(0, c_onset.onset_sample - pre_samples)

    t_trim = t_stereo[t_start:]
    c_trim = c_stereo[c_start:]

    # Compare the first up-to-1.0s onset/attack+decay envelope via cross-correlation
    env_len = min(max(t_trim.shape[0], c_trim.shape[0]), int(round(sr * 1.0)))
    t_env_src = np.zeros(env_len, dtype=np.float32)
    c_env_src = np.zeros(env_len, dtype=np.float32)
    t_mono = to_mono(t_trim)[:env_len]
    c_mono = to_mono(c_trim)[:env_len]
    t_env_src[: t_mono.size] = t_mono
    c_env_src[: c_mono.size] = c_mono

    t_env = _smoothed_envelope(t_env_src, sr, smooth_ms=3.0)
    c_env = _smoothed_envelope(c_env_src, sr, smooth_ms=3.0)

    # Zero-mean normalize envelopes for clean lag peak
    t_norm = t_env - np.mean(t_env)
    c_norm = c_env - np.mean(c_env)
    denom = float(np.linalg.norm(t_norm) * np.linalg.norm(c_norm))

    max_lag = max(0, int(round(sr * max_lag_ms / 1000.0)))
    lag_samples = 0
    best_corr = 0.0

    if denom > _EPS and max_lag > 0 and env_len > 2:
        corr = signal.correlate(t_norm, c_norm, mode="full", method="fft")
        lags = signal.correlation_lags(env_len, env_len, mode="full")
        mask = (lags >= -max_lag) & (lags <= max_lag)
        valid_corr = corr[mask]
        valid_lags = lags[mask]
        best_i = int(np.argmax(valid_corr))
        lag_samples = int(valid_lags[best_i])
        best_corr = float(np.clip(valid_corr[best_i] / denom, -1.0, 1.0))

    target_len = t_trim.shape[0]
    c_aligned = _shift_stereo(c_trim, lag_samples, target_len)

    gain_db = 0.0
    if normalize_loudness:
        c_aligned, gain_db = match_loudness(t_trim, c_aligned, sr=sr, mode=loudness_mode)

    total_lag_samples = (c_onset.onset_sample - t_onset.onset_sample) - lag_samples
    return AlignmentResult(
        target=t_trim.astype(np.float32, copy=False),
        candidate=c_aligned.astype(np.float32, copy=False),
        sample_rate=sr,
        lag_samples=int(total_lag_samples),
        lag_ms=round(float(total_lag_samples * 1000.0 / sr), 3),
        target_onset_sample=t_onset.onset_sample,
        candidate_onset_sample=c_onset.onset_sample,
        gain_db=gain_db,
        correlation=round(best_corr, 4),
    )
