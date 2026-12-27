"""Multi-resolution STFT, Log-Mel, MFCC, ADSR, spectral, and stereo FX comparison metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import librosa
import numpy as np
from pydantic import BaseModel, Field

from kurzweil_control.audio.align import (
    AlignmentResult,
    align_to_reference,
    detect_onset,
    ensure_stereo,
    to_mono,
)
from kurzweil_control.cloning.features import (
    StereoFXFeatures,
    TimbreProfile,
    extract_stereo_and_fx_fast,
    extract_timbre_profile,
)

_EPS = 1e-7
DEFAULT_MR_STFT_SIZES: tuple[int, ...] = (256, 512, 1024, 2048, 4096)


class LossBreakdown(BaseModel):
    """Component-level perceptual & structural losses between target and candidate audio."""

    mr_stft_mid: float
    mr_stft_side: float
    mr_stft_total: float
    log_mel_l1: float
    mfcc_cosine: float
    adsr_l1: float
    centroid_l1: float
    stereo_fx_penalty: float
    composite_loss: float
    similarity_score: float


class ComparisonReport(BaseModel):
    """Complete quantitative and human-readable comparison of PC4 candidate vs target sound."""

    similarity_score: float
    losses: LossBreakdown
    target_profile: TimbreProfile
    candidate_profile: TimbreProfile
    feature_deltas: dict[str, float] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list)
    alignment_lag_ms: float = 0.0
    loudness_gain_db: float = 0.0


@dataclass
class PrecomputedTarget:
    """Cached target audio representations & features to avoid recomputing static target DSP per trial."""

    target_stereo: np.ndarray
    target_trimmed: np.ndarray
    sample_rate: int
    hold_s: float | None
    fft_sizes: tuple[int, ...]
    mid_stfts: dict[int, tuple[np.ndarray, float]]
    side_stfts: dict[int, tuple[np.ndarray, float]]
    log_mel: np.ndarray | None
    mfcc_mean: np.ndarray | None
    rms_db: np.ndarray | None
    centroid: np.ndarray | None
    stereo_fx: StereoFXFeatures
    profile: TimbreProfile | None = None


def precompute_target(
    target: np.ndarray,
    sr: int,
    *,
    hold_s: float | None = None,
    fft_sizes: Sequence[int] = DEFAULT_MR_STFT_SIZES,
    pre_onset_ms: float = 10.0,
    include_full_profile: bool = True,
) -> PrecomputedTarget:
    """Precompute target STFTs, Log-Mel, MFCC, envelope/centroid trajectories, and TimbreProfile once."""
    t_stereo = ensure_stereo(target)
    t_onset = detect_onset(t_stereo, sr)
    pre_samples = max(0, int(round(sr * pre_onset_ms / 1000.0)))
    t_start = max(0, t_onset.onset_sample - pre_samples)
    t_trim = t_stereo[t_start:].astype(np.float32, copy=False)

    sizes = tuple(int(s) for s in fft_sizes)
    t_mid = (0.5 * (t_trim[:, 0] + t_trim[:, 1])).astype(np.float32)
    t_side = (0.5 * (t_trim[:, 0] - t_trim[:, 1])).astype(np.float32)
    n = t_mid.size

    mid_stfts: dict[int, tuple[np.ndarray, float]] = {}
    side_stfts: dict[int, tuple[np.ndarray, float]] = {}
    if n >= 64:
        for n_fft in sizes:
            if n_fft > n:
                continue
            hop = max(1, n_fft // 4)
            sm = np.abs(librosa.stft(t_mid, n_fft=n_fft, hop_length=hop))
            ss = np.abs(librosa.stft(t_side, n_fft=n_fft, hop_length=hop))
            mid_stfts[n_fft] = (sm, float(np.linalg.norm(sm)))
            side_stfts[n_fft] = (ss, float(np.linalg.norm(ss)))

    t_mono = to_mono(t_trim).astype(np.float32)
    log_mel: np.ndarray | None = None
    mfcc_mean: np.ndarray | None = None
    rms_db: np.ndarray | None = None
    centroid: np.ndarray | None = None

    if n >= 512:
        fmax = min(16000.0, 0.49 * sr)
        n_fft = min(2048, max(256, 1 << int(np.floor(np.log2(n)))))
        hop = max(64, n_fft // 4)
        n_mels = min(128, max(24, n_fft // 16))
        mel_t = librosa.feature.melspectrogram(
            y=t_mono, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmin=20.0, fmax=fmax
        )
        log_mel = librosa.power_to_db(mel_t + 1e-10, ref=float(np.max(mel_t)) + 1e-10, top_db=80.0)
        mfcc_t = librosa.feature.mfcc(S=log_mel, n_mfcc=20)[1:]
        mfcc_mean = np.mean(mfcc_t, axis=1)

        frame_len = min(1024, n_fft)
        rms_t = librosa.feature.rms(y=t_mono, frame_length=frame_len, hop_length=hop)[0]
        rms_db = 20.0 * np.log10(np.maximum(rms_t, 1e-5) / (float(np.max(rms_t)) + 1e-5))
        centroid = librosa.feature.spectral_centroid(y=t_mono, sr=sr, n_fft=n_fft, hop_length=hop)[0]

    profile = extract_timbre_profile(t_trim, sr, hold_s=hold_s) if include_full_profile else None
    stereo_fx = (
        profile.stereo_fx
        if profile is not None
        else extract_stereo_and_fx_fast(t_trim, sr, hold_s=hold_s)
    )
    return PrecomputedTarget(
        target_stereo=t_stereo,
        target_trimmed=t_trim,
        sample_rate=sr,
        hold_s=hold_s,
        fft_sizes=sizes,
        mid_stfts=mid_stfts,
        side_stfts=side_stfts,
        log_mel=log_mel,
        mfcc_mean=mfcc_mean,
        rms_db=rms_db,
        centroid=centroid,
        stereo_fx=stereo_fx,
        profile=profile,
    )


def _compute_mr_stft_loss_cached(
    cached_stfts: dict[int, tuple[np.ndarray, float]],
    candidate_1d: np.ndarray,
    *,
    fft_sizes: Sequence[int] = DEFAULT_MR_STFT_SIZES,
) -> float:
    """Compute Multi-Resolution STFT loss against precomputed target STFT magnitude matrices."""
    n = candidate_1d.size
    if n < 64:
        return 0.0
    c = candidate_1d.astype(np.float32, copy=False)
    losses: list[float] = []
    for n_fft in fft_sizes:
        entry = cached_stfts.get(n_fft)
        if entry is None or n_fft > n:
            continue
        st, t_norm = entry
        hop = max(1, n_fft // 4)
        sc = np.abs(librosa.stft(c, n_fft=n_fft, hop_length=hop))
        if sc.shape != st.shape:
            min_t = min(sc.shape[1], st.shape[1])
            st_use = st[:, :min_t]
            sc_use = sc[:, :min_t]
            t_norm_use = float(np.linalg.norm(st_use))
        else:
            st_use = st
            sc_use = sc
            t_norm_use = t_norm
        spec_conv = float(np.linalg.norm(st_use - sc_use) / (t_norm_use + _EPS))
        log_mag_l1 = float(np.mean(np.abs(np.log(st_use + _EPS) - np.log(sc_use + _EPS))))
        losses.append(spec_conv + 0.25 * log_mag_l1)
    return float(np.mean(losses)) if losses else 0.0


def compute_fast_loss(
    precomputed: PrecomputedTarget,
    candidate: np.ndarray,
    sr: int,
    *,
    max_lag_ms: float = 30.0,
) -> tuple[float, float, AlignmentResult]:
    """Compute exact composite loss & similarity in <80 ms by reusing cached target DSP and skipping pYIN/HPSS."""
    aligned = align_to_reference(
        precomputed.target_stereo,
        candidate,
        sr,
        max_lag_ms=max_lag_ms,
        normalize_loudness=True,
    )
    t_stereo = aligned.target
    c_stereo = aligned.candidate
    can_reuse_cache = (
        sr == precomputed.sample_rate
        and t_stereo.shape[0] == precomputed.target_trimmed.shape[0]
    )

    c_mid = (0.5 * (c_stereo[:, 0] + c_stereo[:, 1])).astype(np.float32)
    c_side = (0.5 * (c_stereo[:, 0] - c_stereo[:, 1])).astype(np.float32)

    if can_reuse_cache and precomputed.mid_stfts:
        mr_mid = _compute_mr_stft_loss_cached(
            precomputed.mid_stfts, c_mid, fft_sizes=precomputed.fft_sizes
        )
        mr_side = _compute_mr_stft_loss_cached(
            precomputed.side_stfts, c_side, fft_sizes=precomputed.fft_sizes
        )
    else:
        t_mid = (0.5 * (t_stereo[:, 0] + t_stereo[:, 1])).astype(np.float32)
        t_side = (0.5 * (t_stereo[:, 0] - t_stereo[:, 1])).astype(np.float32)
        mr_mid = compute_mr_stft_loss(t_mid, c_mid, fft_sizes=precomputed.fft_sizes)
        mr_side = compute_mr_stft_loss(t_side, c_side, fft_sizes=precomputed.fft_sizes)
    mr_total = 0.80 * mr_mid + 0.20 * mr_side

    c_mono = to_mono(c_stereo).astype(np.float32)
    n = min(t_stereo.shape[0], c_mono.size)
    if (
        can_reuse_cache
        and n >= 512
        and precomputed.log_mel is not None
        and precomputed.mfcc_mean is not None
        and precomputed.rms_db is not None
        and precomputed.centroid is not None
    ):
        fmax = min(16000.0, 0.49 * sr)
        n_fft = min(2048, max(256, 1 << int(np.floor(np.log2(n)))))
        hop = max(64, n_fft // 4)
        n_mels = min(128, max(24, n_fft // 16))

        mel_c = librosa.feature.melspectrogram(
            y=c_mono[:n], sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmin=20.0, fmax=fmax
        )
        log_c = librosa.power_to_db(mel_c + 1e-10, ref=float(np.max(mel_c)) + 1e-10, top_db=80.0)
        m_frames = min(log_c.shape[1], precomputed.log_mel.shape[1])
        log_mel_l1 = float(np.mean(np.abs(precomputed.log_mel[:, :m_frames] - log_c[:, :m_frames])) / 20.0)

        mfcc_c = librosa.feature.mfcc(S=log_c, n_mfcc=20)[1:]
        vc = np.mean(mfcc_c, axis=1)
        vt = precomputed.mfcc_mean
        denom = float(np.linalg.norm(vt) * np.linalg.norm(vc))
        mfcc_cos = 0.0 if denom <= _EPS else float(np.clip(1.0 - float(np.dot(vt, vc) / denom), 0.0, 2.0))

        frame_len = min(1024, n_fft)
        rms_c = librosa.feature.rms(y=c_mono[:n], frame_length=frame_len, hop_length=hop)[0]
        db_c = 20.0 * np.log10(np.maximum(rms_c, 1e-5) / (float(np.max(rms_c)) + 1e-5))
        r_len = min(db_c.size, precomputed.rms_db.size)
        db_t = precomputed.rms_db[:r_len]
        db_c = db_c[:r_len]
        adsr_l1 = float(np.mean(np.abs(db_t - db_c)) / 20.0)

        cent_c = librosa.feature.spectral_centroid(y=c_mono[:n], sr=sr, n_fft=n_fft, hop_length=hop)[0][:r_len]
        cent_t = precomputed.centroid[:r_len]
        active = (db_t > -35.0) | (db_c > -35.0)
        if np.any(active):
            centroid_l1 = float(
                np.mean(np.abs(np.log2(np.maximum(cent_t[active], 40.0) / np.maximum(cent_c[active], 40.0))))
            )
        else:
            centroid_l1 = 0.0
    else:
        t_mono = to_mono(t_stereo)
        log_mel_l1, mfcc_cos = _compute_log_mel_and_mfcc(t_mono, c_mono, sr)
        adsr_l1, centroid_l1 = _compute_trajectory_losses(t_mono, c_mono, sr)

    t_fx = precomputed.stereo_fx
    c_fx = extract_stereo_and_fx_fast(c_stereo, sr, hold_s=precomputed.hold_s)
    width_diff = abs(t_fx.stereo_width - c_fx.stereo_width)
    icc_diff = abs(t_fx.icc_mean - c_fx.icc_mean)
    rt60_diff = min(2.0, abs(t_fx.reverb_rt60_s - c_fx.reverb_rt60_s)) / 2.0
    stereo_fx_penalty = float(0.45 * width_diff + 0.25 * icc_diff + 0.30 * rt60_diff)

    composite = float(
        0.34 * mr_total
        + 0.22 * log_mel_l1
        + 0.12 * mfcc_cos
        + 0.14 * adsr_l1
        + 0.10 * centroid_l1
        + 0.08 * stereo_fx_penalty
    )
    similarity = float(np.clip(100.0 * np.exp(-0.85 * composite), 0.0, 100.0))
    return round(composite, 4), round(similarity, 2), aligned


def compute_mr_stft_loss(
    target_1d: np.ndarray,
    candidate_1d: np.ndarray,
    *,
    fft_sizes: Sequence[int] = DEFAULT_MR_STFT_SIZES,
) -> float:
    """Compute Multi-Resolution STFT loss (Spectral Convergence + Log-Magnitude L1) across FFT scales."""
    n = min(target_1d.size, candidate_1d.size)
    if n < 64:
        return 0.0
    t = target_1d[:n].astype(np.float32)
    c = candidate_1d[:n].astype(np.float32)

    if float(np.max(np.abs(t))) < _EPS and float(np.max(np.abs(c))) < _EPS:
        return 0.0

    losses: list[float] = []
    for n_fft in fft_sizes:
        if n_fft > n:
            continue
        hop = max(1, n_fft // 4)
        st = np.abs(librosa.stft(t, n_fft=n_fft, hop_length=hop))
        sc = np.abs(librosa.stft(c, n_fft=n_fft, hop_length=hop))
        t_norm = float(np.linalg.norm(st))
        spec_conv = float(np.linalg.norm(st - sc) / (t_norm + _EPS))
        log_mag_l1 = float(np.mean(np.abs(np.log(st + _EPS) - np.log(sc + _EPS))))
        losses.append(spec_conv + 0.25 * log_mag_l1)

    return float(np.mean(losses)) if losses else 0.0


def _compute_log_mel_and_mfcc(
    target_mono: np.ndarray,
    candidate_mono: np.ndarray,
    sr: int,
) -> tuple[float, float]:
    """Return (log_mel_l1_db_norm, mfcc_cosine_distance)."""
    n = min(target_mono.size, candidate_mono.size)
    if n < 512:
        return 0.0, 0.0
    t = target_mono[:n].astype(np.float32)
    c = candidate_mono[:n].astype(np.float32)
    fmax = min(16000.0, 0.49 * sr)

    n_fft = min(2048, max(256, 1 << int(np.floor(np.log2(n)))))
    hop = max(64, n_fft // 4)
    n_mels = min(128, max(24, n_fft // 16))

    mel_t = librosa.feature.melspectrogram(y=t, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmin=20.0, fmax=fmax)
    mel_c = librosa.feature.melspectrogram(y=c, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmin=20.0, fmax=fmax)

    log_t = librosa.power_to_db(mel_t + 1e-10, ref=float(np.max(mel_t)) + 1e-10, top_db=80.0)
    log_c = librosa.power_to_db(mel_c + 1e-10, ref=float(np.max(mel_c)) + 1e-10, top_db=80.0)
    log_mel_l1 = float(np.mean(np.abs(log_t - log_c)) / 20.0)  # normalized scale (~0..4)

    mfcc_t = librosa.feature.mfcc(S=log_t, n_mfcc=20)[1:]  # exclude C0 energy term
    mfcc_c = librosa.feature.mfcc(S=log_c, n_mfcc=20)[1:]
    # Average cosine distance across frames
    vt = np.mean(mfcc_t, axis=1)
    vc = np.mean(mfcc_c, axis=1)
    denom = float(np.linalg.norm(vt) * np.linalg.norm(vc))
    if denom <= _EPS:
        mfcc_cos = 0.0
    else:
        mfcc_cos = float(np.clip(1.0 - float(np.dot(vt, vc) / denom), 0.0, 2.0))
    return log_mel_l1, mfcc_cos


def _compute_trajectory_losses(
    target_mono: np.ndarray,
    candidate_mono: np.ndarray,
    sr: int,
) -> tuple[float, float]:
    """Compute time-aligned dB amplitude envelope L1 and log-spectral-centroid trajectory L1."""
    n = min(target_mono.size, candidate_mono.size)
    if n < 512:
        return 0.0, 0.0
    t = target_mono[:n].astype(np.float32)
    c = candidate_mono[:n].astype(np.float32)
    n_fft = min(2048, max(256, 1 << int(np.floor(np.log2(n)))))
    frame_len = min(1024, n_fft)
    hop = max(64, n_fft // 4)

    rms_t = librosa.feature.rms(y=t, frame_length=frame_len, hop_length=hop)[0]
    rms_c = librosa.feature.rms(y=c, frame_length=frame_len, hop_length=hop)[0]
    db_t = 20.0 * np.log10(np.maximum(rms_t, 1e-5) / (float(np.max(rms_t)) + 1e-5))
    db_c = 20.0 * np.log10(np.maximum(rms_c, 1e-5) / (float(np.max(rms_c)) + 1e-5))
    adsr_l1 = float(np.mean(np.abs(db_t - db_c)) / 20.0)

    cent_t = librosa.feature.spectral_centroid(y=t, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    cent_c = librosa.feature.spectral_centroid(y=c, sr=sr, n_fft=n_fft, hop_length=hop)[0]
    active = (db_t > -35.0) | (db_c > -35.0)
    if np.any(active):
        oct_diff = np.abs(np.log2(np.maximum(cent_t[active], 40.0) / np.maximum(cent_c[active], 40.0)))
        centroid_l1 = float(np.mean(oct_diff))
    else:
        centroid_l1 = 0.0
    return adsr_l1, centroid_l1


def _build_diagnostics(target: TimbreProfile, cand: TimbreProfile) -> tuple[dict[str, float], list[str]]:
    """Compute signed candidate-minus-target deltas and plain-English Kurzweil synthesis advice."""
    deltas: dict[str, float] = {
        "attack_ms": round(cand.adsr.attack_ms - target.adsr.attack_ms, 2),
        "decay_ms": round(cand.adsr.decay_ms - target.adsr.decay_ms, 2),
        "sustain_db": round(cand.adsr.sustain_db - target.adsr.sustain_db, 2),
        "release_ms": round(cand.adsr.release_ms - target.adsr.release_ms, 2),
        "centroid_mean_hz": round(cand.spectral.centroid_hz_mean - target.spectral.centroid_hz_mean, 1),
        "centroid_attack_hz": round(cand.spectral.centroid_hz_attack - target.spectral.centroid_hz_attack, 1),
        "centroid_sustain_hz": round(cand.spectral.centroid_hz_sustain - target.spectral.centroid_hz_sustain, 1),
        "spectral_slope_db_per_oct": round(
            cand.spectral.spectral_slope_db_per_oct - target.spectral.spectral_slope_db_per_oct, 2
        ),
        "odd_even_harmonic_ratio_db": round(
            cand.engine.odd_even_harmonic_ratio_db - target.engine.odd_even_harmonic_ratio_db, 2
        ),
        "stereo_width": round(cand.stereo_fx.stereo_width - target.stereo_fx.stereo_width, 3),
        "reverb_rt60_s": round(cand.stereo_fx.reverb_rt60_s - target.stereo_fx.reverb_rt60_s, 3),
        "vibrato_depth_cents": round(
            cand.pitch_mod.vibrato_depth_cents - target.pitch_mod.vibrato_depth_cents, 2
        ),
    }

    advice: list[str] = []

    # 1. Engine / Harmonic match
    if cand.engine.predicted_engine != target.engine.predicted_engine:
        advice.append(
            f"Engine mismatch: target looks like '{target.engine.predicted_engine}' "
            f"({target.engine.engine_rationale}) while PC4 sounds like '{cand.engine.predicted_engine}'."
        )
    if abs(deltas["odd_even_harmonic_ratio_db"]) > 5.0:
        if deltas["odd_even_harmonic_ratio_db"] < 0:
            advice.append(
                f"Harmonics too even-heavy ({deltas['odd_even_harmonic_ratio_db']:+.1f} dB odd/even vs target) "
                "-> try square/pulse oscillator or adjust PWM width."
            )
        else:
            advice.append(
                f"Harmonics too hollow/odd-heavy ({deltas['odd_even_harmonic_ratio_db']:+.1f} dB odd/even vs target) "
                "-> try sawtooth oscillator or add even-harmonic layer/FM modulator."
            )

    # 2. ADSR
    if deltas["attack_ms"] > 15.0:
        advice.append(
            f"Attack too slow by +{deltas['attack_ms']:.1f} ms -> shorten AMPENV Attack."
        )
    elif deltas["attack_ms"] < -15.0:
        advice.append(
            f"Attack too sharp by {deltas['attack_ms']:.1f} ms -> lengthen AMPENV Attack."
        )
    if deltas["sustain_db"] > 4.0:
        advice.append(
            f"Sustain too loud by +{deltas['sustain_db']:.1f} dB -> lower AMPENV Sustain or shorten Decay."
        )
    elif deltas["sustain_db"] < -4.0:
        advice.append(
            f"Sustain too quiet by {deltas['sustain_db']:.1f} dB -> raise AMPENV Sustain."
        )
    if abs(deltas["release_ms"]) > 120.0:
        direction = "shorten" if deltas["release_ms"] > 0 else "lengthen"
        advice.append(
            f"Release differs by {deltas['release_ms']:+.0f} ms -> {direction} AMPENV Release."
        )

    # 3. Filter / Spectral brightness
    if target.spectral.centroid_hz_sustain > 0:
        rel_cent = (cand.spectral.centroid_hz_sustain - target.spectral.centroid_hz_sustain) / target.spectral.centroid_hz_sustain
        if rel_cent < -0.18:
            advice.append(
                f"Sustain too dark ({deltas['centroid_sustain_hz']:+.0f} Hz centroid) -> raise Filter Cutoff or upper-mid EQ."
            )
        elif rel_cent > 0.18:
            advice.append(
                f"Sustain too bright ({deltas['centroid_sustain_hz']:+.0f} Hz centroid) -> lower Filter Cutoff or use steeper 24 dB/oct 4-pole LPF."
            )
    if abs(deltas["centroid_attack_hz"]) > 350.0 and abs(deltas["centroid_sustain_hz"]) < 250.0:
        action = "increase" if deltas["centroid_attack_hz"] < 0 else "decrease"
        advice.append(
            f"Attack brightness differs by {deltas['centroid_attack_hz']:+.0f} Hz -> {action} Filter Envelope Depth."
        )

    # 4. Stereo / Modulation / FX
    if deltas["stereo_width"] < -0.15:
        advice.append(
            f"Stereo image too narrow ({cand.stereo_fx.stereo_width:.2f} vs target {target.stereo_fx.stereo_width:.2f}) "
            "-> add Stereo Chorus, detuned panned layers, or stereo reverb."
        )
    elif deltas["stereo_width"] > 0.18:
        advice.append(
            f"Stereo image too wide ({cand.stereo_fx.stereo_width:.2f} vs target {target.stereo_fx.stereo_width:.2f}) "
            "-> reduce Chorus depth or narrow layer panning."
        )
    if deltas["reverb_rt60_s"] < -0.35:
        advice.append(
            f"Tail too dry (RT60 {cand.stereo_fx.reverb_rt60_s:.2f}s vs target {target.stereo_fx.reverb_rt60_s:.2f}s) "
            "-> increase Aux Reverb wet mix and decay time."
        )
    elif deltas["reverb_rt60_s"] > 0.45:
        advice.append(
            f"Tail too wet/long (RT60 {cand.stereo_fx.reverb_rt60_s:.2f}s vs target {target.stereo_fx.reverb_rt60_s:.2f}s) "
            "-> reduce Reverb wet mix or decay time."
        )
    if target.pitch_mod.vibrato_depth_cents >= 10.0 and cand.pitch_mod.vibrato_depth_cents < target.pitch_mod.vibrato_depth_cents * 0.5:
        advice.append(
            f"Missing vibrato (target ~{target.pitch_mod.vibrato_rate_hz:.1f} Hz, "
            f"{target.pitch_mod.vibrato_depth_cents:.0f} cents) -> add LFO Pitch modulation."
        )

    if not advice:
        advice.append("Timbre, envelope, brightness, and stereo FX are closely matched to target.")

    return deltas, advice


def compare_audio(
    target: np.ndarray,
    candidate: np.ndarray,
    sr: int,
    *,
    align: bool = True,
    max_lag_ms: float = 30.0,
    hold_s: float | None = None,
    fft_sizes: Sequence[int] = DEFAULT_MR_STFT_SIZES,
    precomputed_target: PrecomputedTarget | None = None,
) -> ComparisonReport:
    """Compare target and PC4 candidate stereo audio and return quantitative losses + synthesis diagnostics."""
    if align:
        aligned = align_to_reference(target, candidate, sr, max_lag_ms=max_lag_ms, normalize_loudness=True)
        t_stereo = aligned.target
        c_stereo = aligned.candidate
        lag_ms = aligned.lag_ms
        gain_db = aligned.gain_db
    else:
        t_stereo = ensure_stereo(target)
        c_stereo = ensure_stereo(candidate)
        n = min(t_stereo.shape[0], c_stereo.shape[0])
        t_stereo = t_stereo[:n]
        c_stereo = c_stereo[:n]
        lag_ms = 0.0
        gain_db = 0.0

    can_reuse = (
        precomputed_target is not None
        and sr == precomputed_target.sample_rate
        and t_stereo.shape[0] == precomputed_target.target_trimmed.shape[0]
        and tuple(int(s) for s in fft_sizes) == precomputed_target.fft_sizes
    )

    c_mid = 0.5 * (c_stereo[:, 0] + c_stereo[:, 1])
    c_side = 0.5 * (c_stereo[:, 0] - c_stereo[:, 1])

    if can_reuse and precomputed_target is not None and precomputed_target.mid_stfts:
        mr_mid = _compute_mr_stft_loss_cached(precomputed_target.mid_stfts, c_mid, fft_sizes=fft_sizes)
        mr_side = _compute_mr_stft_loss_cached(precomputed_target.side_stfts, c_side, fft_sizes=fft_sizes)
    else:
        t_mid = 0.5 * (t_stereo[:, 0] + t_stereo[:, 1])
        t_side = 0.5 * (t_stereo[:, 0] - t_stereo[:, 1])
        mr_mid = compute_mr_stft_loss(t_mid, c_mid, fft_sizes=fft_sizes)
        mr_side = compute_mr_stft_loss(t_side, c_side, fft_sizes=fft_sizes)
    mr_total = 0.80 * mr_mid + 0.20 * mr_side

    t_mono = to_mono(t_stereo)
    c_mono = to_mono(c_stereo)
    log_mel_l1, mfcc_cos = _compute_log_mel_and_mfcc(t_mono, c_mono, sr)
    adsr_l1, centroid_l1 = _compute_trajectory_losses(t_mono, c_mono, sr)

    if can_reuse and precomputed_target is not None and precomputed_target.profile is not None:
        t_prof = precomputed_target.profile
    else:
        t_prof = extract_timbre_profile(t_stereo, sr, hold_s=hold_s)
    c_prof = extract_timbre_profile(c_stereo, sr, hold_s=hold_s)

    width_diff = abs(t_prof.stereo_fx.stereo_width - c_prof.stereo_fx.stereo_width)
    icc_diff = abs(t_prof.stereo_fx.icc_mean - c_prof.stereo_fx.icc_mean)
    rt60_diff = min(2.0, abs(t_prof.stereo_fx.reverb_rt60_s - c_prof.stereo_fx.reverb_rt60_s)) / 2.0
    stereo_fx_penalty = float(0.45 * width_diff + 0.25 * icc_diff + 0.30 * rt60_diff)

    composite = float(
        0.34 * mr_total
        + 0.22 * log_mel_l1
        + 0.12 * mfcc_cos
        + 0.14 * adsr_l1
        + 0.10 * centroid_l1
        + 0.08 * stereo_fx_penalty
    )
    # Smooth exponential mapping from composite loss in [0, inf) -> similarity score in (0, 100]
    similarity = float(np.clip(100.0 * np.exp(-0.85 * composite), 0.0, 100.0))

    losses = LossBreakdown(
        mr_stft_mid=round(mr_mid, 4),
        mr_stft_side=round(mr_side, 4),
        mr_stft_total=round(mr_total, 4),
        log_mel_l1=round(log_mel_l1, 4),
        mfcc_cosine=round(mfcc_cos, 4),
        adsr_l1=round(adsr_l1, 4),
        centroid_l1=round(centroid_l1, 4),
        stereo_fx_penalty=round(stereo_fx_penalty, 4),
        composite_loss=round(composite, 4),
        similarity_score=round(similarity, 2),
    )

    deltas, diagnostics = _build_diagnostics(t_prof, c_prof)
    return ComparisonReport(
        similarity_score=round(similarity, 2),
        losses=losses,
        target_profile=t_prof,
        candidate_profile=c_prof,
        feature_deltas=deltas,
        diagnostics=diagnostics,
        alignment_lag_ms=round(lag_ms, 3),
        loudness_gain_db=round(gain_db, 3),
    )
