"""Stage 1 interpretable acoustic & synthesis-relevant timbre profiler for Kurzweil PC4 cloning."""

from __future__ import annotations

from typing import Literal

import librosa
import numpy as np
from pydantic import BaseModel, Field
from scipy import signal

from kurzweil_control.audio.align import detect_onset, ensure_stereo, to_mono

_EPS = 1e-12

_BAND_RANGES_HZ: dict[str, tuple[float, float]] = {
    "sub": (20.0, 60.0),
    "bass": (60.0, 180.0),
    "low_mid": (180.0, 500.0),
    "mid": (500.0, 1500.0),
    "upper_mid": (1500.0, 4000.0),
    "presence": (4000.0, 8000.0),
    "air": (8000.0, 20000.0),
}


class EngineArchetypeFeatures(BaseModel):
    """Harmonicity, percussiveness, and partial structure classifying PC4 synthesis engine."""

    hnr_db: float
    harmonic_ratio: float
    percussive_ratio: float
    odd_even_harmonic_ratio_db: float
    inharmonicity_index: float
    non_integer_sideband_ratio: float
    predicted_engine: Literal["vast_va", "fm_6op", "rompler_keymap", "kb3_organ", "hybrid"]
    engine_confidence: float
    engine_rationale: str


class AmplitudeADSRFeatures(BaseModel):
    """Amplitude envelope descriptors mapped to AMPENV parameters."""

    attack_ms: float
    decay_ms: float
    sustain_db: float
    release_ms: float
    crest_factor_db: float
    peak_dbfs: float
    rms_dbfs: float
    duration_s: float


class SpectralFilterFeatures(BaseModel):
    """Spectral shape, filter pole slope, resonance, and filter envelope tracking."""

    centroid_hz_mean: float
    centroid_hz_attack: float
    centroid_hz_sustain: float
    centroid_decay_ms: float
    centroid_to_f0_ratio: float
    rolloff85_hz: float
    rolloff95_hz: float
    spectral_slope_db_per_oct: float
    estimated_filter_poles: Literal["12dB/oct (2-pole)", "24dB/oct (4-pole)", "bright/open"]
    spectral_flatness: float
    resonance_prominence_db: float
    resonance_freq_hz: float
    band_energies_db: dict[str, float] = Field(default_factory=dict)


class PitchModFeatures(BaseModel):
    """Pitch contour, attack scoop, vibrato LFO, and amplitude tremolo LFO metrics."""

    f0_hz_median: float
    midi_note_estimate: int
    tuning_offset_cents: float
    pitch_scoop_cents: float
    pitch_scoop_ms: float
    vibrato_rate_hz: float
    vibrato_depth_cents: float
    tremolo_rate_hz: float
    tremolo_depth_db: float
    f0_voiced_ratio: float


class StereoFXFeatures(BaseModel):
    """Stereo width, modulation/chorus decorrelation, echo/delay, and reverb tail decay."""

    mid_side_ratio_db: float
    stereo_width: float
    icc_mean: float
    icc_time_variance: float
    chorus_detected: bool
    delay_detected: bool
    delay_time_ms: float
    delay_strength: float
    reverb_rt60_s: float
    reverb_low_rt60_s: float
    reverb_high_rt60_s: float


class TimbreProfile(BaseModel):
    """Complete interpretable acoustic & synthesis-relevant profile of a sound."""

    sample_rate: int
    duration_s: float
    engine: EngineArchetypeFeatures
    adsr: AmplitudeADSRFeatures
    spectral: SpectralFilterFeatures
    pitch_mod: PitchModFeatures
    stereo_fx: StereoFXFeatures


def _dbfs(x: float) -> float:
    return float(20.0 * np.log10(max(float(x), _EPS)))


def _hilbert_rms_envelope(mono: np.ndarray, sr: int, smooth_ms: float = 5.0) -> np.ndarray:
    """Compute smooth amplitude envelope via moving RMS (fast & exact for arbitrary lengths)."""
    if mono.size == 0:
        return np.zeros(0, dtype=np.float64)
    win = min(mono.size, max(1, int(round(sr * smooth_ms / 1000.0))))
    sq = mono.astype(np.float64) ** 2
    env = np.sqrt(np.maximum(np.convolve(sq, np.ones(win) / win, mode="same"), 0.0))
    return env


def _estimate_rt60_from_tail(tail: np.ndarray, sr: int) -> float:
    """Estimate RT60 decay time in seconds from an exponential energy decay tail via linear fit."""
    if tail.size < max(64, int(0.05 * sr)):
        return 0.0
    hop = max(1, int(round(0.01 * sr)))
    n_frames = tail.size // hop
    if n_frames < 5:
        return 0.0
    frames = tail[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    peak = float(np.max(rms))
    if peak <= _EPS:
        return 0.0
    db = 20.0 * np.log10(np.maximum(rms, _EPS) / peak)
    # Fit slope over the -3 dB to -28 dB decay region (or until noise floor)
    valid = np.flatnonzero((db <= -3.0) & (db >= -32.0))
    if valid.size < 3:
        valid = np.arange(min(n_frames, max(3, n_frames // 2)))
    t = valid.astype(np.float64) * (hop / sr)
    y = db[valid]
    slope, _ = np.polyfit(t, y, 1)
    if slope >= -0.5:
        return 0.0
    rt60 = float(-60.0 / slope)
    return float(np.clip(rt60, 0.0, 15.0))


def _extract_adsr(mono: np.ndarray, sr: int, hold_s: float | None) -> tuple[AmplitudeADSRFeatures, int, int]:
    """Extract ADSR parameters and return (features, onset_sample, peak_sample)."""
    peak_raw = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms_raw = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
    crest_db = _dbfs(peak_raw) - _dbfs(rms_raw)

    onset = detect_onset(mono, sr)
    env = _hilbert_rms_envelope(mono, sr, smooth_ms=4.0)
    peak_idx = int(np.argmax(env)) if env.size else 0
    peak_val = float(env[peak_idx]) if env.size else 0.0

    if peak_val <= _EPS:
        return (
            AmplitudeADSRFeatures(
                attack_ms=0.0,
                decay_ms=0.0,
                sustain_db=-60.0,
                release_ms=0.0,
                crest_factor_db=0.0,
                peak_dbfs=-120.0,
                rms_dbfs=-120.0,
                duration_s=round(float(mono.size / sr), 4),
            ),
            0,
            0,
        )

    # 10% -> 90% attack time
    post_onset = env[onset.onset_sample : peak_idx + 1]
    if post_onset.size > 1:
        i10 = int(np.argmax(post_onset >= 0.1 * peak_val))
        i90 = int(np.argmax(post_onset >= 0.9 * peak_val))
        attack_ms = max(0.5, float(max(0, i90 - i10) * 1000.0 / sr))
    else:
        attack_ms = 1.0

    # Determine sustain region (middle 35%-70% of active note duration)
    active_thresh = peak_val * 10.0 ** (-30.0 / 20.0)
    active_idx = np.flatnonzero(env >= active_thresh)
    active_end = int(active_idx[-1]) if active_idx.size else mono.size - 1
    if hold_s is not None:
        release_start = min(mono.size - 1, onset.onset_sample + int(round(hold_s * sr)))
    else:
        release_start = active_end

    sustain_lo = min(release_start, peak_idx + int(round(0.30 * max(1, release_start - peak_idx))))
    sustain_hi = min(release_start, peak_idx + int(round(0.75 * max(1, release_start - peak_idx))))
    if sustain_hi > sustain_lo + 4:
        sustain_amp = float(np.median(env[sustain_lo:sustain_hi]))
    else:
        sustain_amp = float(env[min(peak_idx, env.size - 1)])
    sustain_db = float(np.clip(20.0 * np.log10(max(sustain_amp, _EPS) / peak_val), -60.0, 0.0))

    # Decay time: peak down to sustain + 3 dB (or -10 dB for percussive plucks)
    decay_target = max(sustain_amp * 1.41, peak_val * 0.316) if sustain_db < -3.0 else peak_val * 0.95
    post_peak = env[peak_idx:release_start]
    below_decay = np.flatnonzero(post_peak <= decay_target)
    if below_decay.size > 0 and sustain_db < -2.0:
        decay_ms = float(below_decay[0] * 1000.0 / sr)
    else:
        decay_ms = 0.0

    # Release time from release_start (or last 30% decay tail)
    tail_start = min(mono.size - 1, max(peak_idx, release_start - int(round(0.02 * sr))))
    tail_audio = mono[tail_start:]
    if tail_audio.size < int(0.08 * sr):
        # Use post-peak decay slope if clip ends abruptly
        tail_audio = mono[peak_idx:]
    rt60_s = _estimate_rt60_from_tail(tail_audio, sr)
    release_ms = float(rt60_s * 1000.0 * 0.5)  # T30-equivalent perceptual release

    return (
        AmplitudeADSRFeatures(
            attack_ms=round(attack_ms, 2),
            decay_ms=round(decay_ms, 2),
            sustain_db=round(sustain_db, 2),
            release_ms=round(release_ms, 2),
            crest_factor_db=round(float(crest_db), 2),
            peak_dbfs=round(_dbfs(peak_raw), 2),
            rms_dbfs=round(_dbfs(rms_raw), 2),
            duration_s=round(float(mono.size / sr), 4),
        ),
        onset.onset_sample,
        peak_idx,
    )


def _extract_pitch_and_mod(mono: np.ndarray, sr: int, onset_sample: int) -> PitchModFeatures:
    """Extract F0 contour, attack pitch scoop, vibrato rate/depth, and tremolo rate/depth."""
    seg = mono[onset_sample:] if onset_sample < mono.size - 1024 else mono
    if seg.size == 0 or float(np.max(np.abs(seg))) <= _EPS:
        return PitchModFeatures(
            f0_hz_median=261.63,
            midi_note_estimate=60,
            tuning_offset_cents=0.0,
            pitch_scoop_cents=0.0,
            pitch_scoop_ms=0.0,
            vibrato_rate_hz=0.0,
            vibrato_depth_cents=0.0,
            tremolo_rate_hz=0.0,
            tremolo_depth_db=0.0,
            f0_voiced_ratio=0.0,
        )

    hop = 256
    fmin_hz = float(librosa.note_to_hz("C1"))
    fmax_hz = min(float(librosa.note_to_hz("C7")), 0.45 * sr)
    # Downsample 44.1/48kHz+ audio by 2x for pYIN (fmax <= 2093 Hz << 11 kHz Nyquist) for ~2.5x speedup
    if sr >= 40000 and seg.size >= 4096:
        pyin_sr = sr // 2
        pyin_seg = signal.resample_poly(seg.astype(np.float32), 1, 2).astype(np.float32)
        pyin_hop = 128
        min_pyin_frame = 2048
    else:
        pyin_sr = sr
        pyin_seg = seg.astype(np.float32)
        pyin_hop = hop
        min_pyin_frame = 4096 if sr >= 32000 else 2048

    if pyin_seg.size >= min_pyin_frame:
        f0, voiced_flag, _ = librosa.pyin(
            pyin_seg,
            fmin=fmin_hz,
            fmax=min(fmax_hz, 0.45 * pyin_sr),
            sr=pyin_sr,
            frame_length=min_pyin_frame,
            hop_length=pyin_hop,
        )
        valid_mask = np.isfinite(f0) & (voiced_flag if voiced_flag is not None else True)
        voiced_ratio = float(np.mean(valid_mask)) if f0.size else 0.0
        voiced_f0 = f0[valid_mask]
    else:
        voiced_ratio = 0.0
        voiced_f0 = np.array([], dtype=np.float64)

    if voiced_f0.size >= 2:
        f0_med = float(np.median(voiced_f0))
        exact_midi = float(librosa.hz_to_midi(f0_med))
        midi_est = int(np.clip(round(exact_midi), 21, 108))
        tuning_cents = float((exact_midi - midi_est) * 100.0)

        cents_contour = 1200.0 * np.log2(np.maximum(voiced_f0, _EPS) / f0_med)
        n_att = max(1, min(cents_contour.size // 3, int(round(0.08 * pyin_sr / pyin_hop))))
        pitch_scoop_cents = float(np.mean(cents_contour[:n_att]))
        settled = np.flatnonzero(np.abs(cents_contour) < max(15.0, abs(pitch_scoop_cents) * 0.25))
        pitch_scoop_ms = float(settled[0] * pyin_hop * 1000.0 / pyin_sr) if settled.size > 0 and abs(pitch_scoop_cents) > 15.0 else 0.0

        # Vibrato LFO via FFT of detrended sustain F0 contour (1.5 - 12 Hz)
        sustain_c = cents_contour[n_att:] if cents_contour.size > n_att + 8 else cents_contour
        f0_sr = pyin_sr / pyin_hop
        vibrato_rate_hz = 0.0
        vibrato_depth_cents = 0.0
        if sustain_c.size >= 16:
            detrended = signal.detrend(sustain_c)
            n_fft = max(128, 1 << int(np.ceil(np.log2(detrended.size * 4))))
            spec = np.abs(np.fft.rfft(detrended * np.hanning(detrended.size), n=n_fft))
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / f0_sr)
            band = (freqs >= 1.5) & (freqs <= 12.0)
            if np.any(band):
                idx = int(np.argmax(spec[band]))
                peak_mag = float(spec[band][idx])
                mean_mag = float(np.mean(spec[band]))
                depth = float(np.std(detrended) * np.sqrt(2.0))
                if peak_mag > mean_mag * 2.5 and depth >= 4.0:
                    vibrato_rate_hz = float(freqs[band][idx])
                    vibrato_depth_cents = depth
    else:
        # Fallback spectral peak
        n_fft = min(8192, max(1024, 1 << int(np.ceil(np.log2(max(seg.size, 1024))))))
        mag = np.abs(np.fft.rfft(seg * np.hanning(seg.size), n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        band = (freqs >= 40.0) & (freqs <= 2500.0)
        f0_med = float(freqs[band][int(np.argmax(mag[band]))]) if np.any(band) else 261.6256
        exact_midi = float(librosa.hz_to_midi(max(f0_med, 20.0)))
        midi_est = int(np.clip(round(exact_midi), 21, 108))
        tuning_cents = float((exact_midi - midi_est) * 100.0)
        pitch_scoop_cents = 0.0
        pitch_scoop_ms = 0.0
        vibrato_rate_hz = 0.0
        vibrato_depth_cents = 0.0

    # Tremolo LFO via FFT of sustain amplitude envelope (1.0 - 15 Hz)
    env_hop = 256
    rms_frame_len = min(1024, max(32, seg.size))
    rms_frames = librosa.feature.rms(y=seg.astype(np.float32), frame_length=rms_frame_len, hop_length=env_hop)[0]
    tremolo_rate_hz = 0.0
    tremolo_depth_db = 0.0
    if rms_frames.size >= 20:
        s_lo = max(1, rms_frames.size // 6)
        s_hi = max(s_lo + 12, int(rms_frames.size * 0.85))
        s_env = rms_frames[s_lo:s_hi]
        if s_env.size >= 12 and float(np.max(s_env)) > _EPS:
            env_db = 20.0 * np.log10(np.maximum(s_env, _EPS))
            detr = signal.detrend(env_db)
            env_sr = sr / env_hop
            n_fft = max(128, 1 << int(np.ceil(np.log2(detr.size * 4))))
            spec = np.abs(np.fft.rfft(detr * np.hanning(detr.size), n=n_fft))
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / env_sr)
            band = (freqs >= 1.0) & (freqs <= 15.0)
            if np.any(band):
                idx = int(np.argmax(spec[band]))
                depth = float(np.std(detr) * np.sqrt(2.0))
                if float(spec[band][idx]) > float(np.mean(spec[band])) * 2.5 and depth >= 0.8:
                    tremolo_rate_hz = float(freqs[band][idx])
                    tremolo_depth_db = depth

    return PitchModFeatures(
        f0_hz_median=round(f0_med, 2),
        midi_note_estimate=midi_est,
        tuning_offset_cents=round(tuning_cents, 2),
        pitch_scoop_cents=round(pitch_scoop_cents, 2),
        pitch_scoop_ms=round(pitch_scoop_ms, 2),
        vibrato_rate_hz=round(vibrato_rate_hz, 2),
        vibrato_depth_cents=round(vibrato_depth_cents, 2),
        tremolo_rate_hz=round(tremolo_rate_hz, 2),
        tremolo_depth_db=round(tremolo_depth_db, 2),
        f0_voiced_ratio=round(voiced_ratio, 3),
    )


def _extract_spectral_and_engine(
    mono: np.ndarray,
    sr: int,
    onset_sample: int,
    f0_hz: float,
    adsr: AmplitudeADSRFeatures,
) -> tuple[SpectralFilterFeatures, EngineArchetypeFeatures]:
    """Extract filter/spectral evolution features and classify the PC4 synthesis engine archetype."""
    seg = mono[onset_sample:] if onset_sample < mono.size - 1024 else mono
    if seg.size == 0 or float(np.max(np.abs(seg))) <= _EPS:
        return (
            SpectralFilterFeatures(
                centroid_hz_mean=0.0,
                centroid_hz_attack=0.0,
                centroid_hz_sustain=0.0,
                centroid_decay_ms=0.0,
                centroid_to_f0_ratio=0.0,
                rolloff85_hz=0.0,
                rolloff95_hz=0.0,
                spectral_slope_db_per_oct=0.0,
                estimated_filter_poles="bright/open",
                spectral_flatness=0.0,
                resonance_prominence_db=0.0,
                resonance_freq_hz=0.0,
                band_energies_db={k: -120.0 for k in _BAND_RANGES_HZ},
            ),
            EngineArchetypeFeatures(
                hnr_db=0.0,
                harmonic_ratio=0.0,
                percussive_ratio=0.0,
                odd_even_harmonic_ratio_db=0.0,
                inharmonicity_index=0.0,
                non_integer_sideband_ratio=0.0,
                predicted_engine="hybrid",
                engine_confidence=0.0,
                engine_rationale="Silent or empty audio buffer.",
            ),
        )

    n_fft = min(2048, max(8, 1 << int(np.floor(np.log2(max(seg.size, 8))))))
    hop = max(4, n_fft // 4)

    stft_mag = np.abs(librosa.stft(seg.astype(np.float32), n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)[0]
    roll85 = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, roll_percent=0.85)[0]
    roll95 = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, roll_percent=0.95)[0]
    flatness = librosa.feature.spectral_flatness(S=stft_mag)[0]

    # Weight spectral stats by frame energy so silent tails don't bias centroid
    frame_energy = np.sum(stft_mag**2, axis=0)
    max_frame_e = float(np.max(frame_energy)) if frame_energy.size else 0.0
    active_frames = (
        frame_energy >= max_frame_e * 0.01
        if max_frame_e > _EPS
        else np.zeros_like(frame_energy, dtype=bool)
    )
    if np.any(active_frames) and float(np.sum(frame_energy[active_frames])) > _EPS:
        c_mean = float(np.average(centroid[active_frames], weights=frame_energy[active_frames]))
        r85 = float(np.average(roll85[active_frames], weights=frame_energy[active_frames]))
        r95 = float(np.average(roll95[active_frames], weights=frame_energy[active_frames]))
        flat_mean = float(np.average(flatness[active_frames], weights=frame_energy[active_frames]))
    else:
        c_mean = float(np.mean(centroid)) if centroid.size else 0.0
        r85 = float(np.mean(roll85)) if roll85.size else 0.0
        r95 = float(np.mean(roll95)) if roll95.size else 0.0
        flat_mean = float(np.mean(flatness)) if flatness.size else 0.0

    # Attack vs Sustain centroid (Filter Envelope tracking)
    n_att = max(1, min(centroid.size // 4, int(round(0.08 * sr / hop))))
    c_attack = float(np.max(centroid[:n_att])) if centroid.size else c_mean
    s_lo = min(centroid.size - 1, max(n_att, int(centroid.size * 0.35)))
    s_hi = min(centroid.size, max(s_lo + 1, int(centroid.size * 0.75)))
    c_sustain = float(np.median(centroid[s_lo:s_hi])) if centroid.size > 1 else c_mean

    # Centroid decay time (how fast filter envelope closes)
    c_decay_ms = 0.0
    if c_attack > c_sustain * 1.15 and centroid.size > n_att + 2:
        peak_c_idx = int(np.argmax(centroid[: max(n_att, 2)]))
        mid_c = c_sustain + 0.35 * (c_attack - c_sustain)
        below = np.flatnonzero(centroid[peak_c_idx:] <= mid_c)
        if below.size > 0:
            c_decay_ms = float(below[0] * hop * 1000.0 / sr)

    # Average power spectrum over active frames
    mean_mag = np.mean(stft_mag[:, active_frames], axis=1) if np.any(active_frames) else np.mean(stft_mag, axis=1)
    mean_pow = mean_mag**2
    total_pow = float(np.sum(mean_pow)) + _EPS

    band_energies_db: dict[str, float] = {}
    for bname, (f_lo, f_hi) in _BAND_RANGES_HZ.items():
        mask = (freqs >= f_lo) & (freqs < min(f_hi, 0.5 * sr))
        bpow = float(np.sum(mean_pow[mask])) if np.any(mask) else 0.0
        band_energies_db[bname] = round(float(10.0 * np.log10(max(bpow / total_pow, _EPS))), 2)

    # Spectral slope (dB/octave) above max(f0*1.5, 400 Hz) up to rolloff95
    slope_mask = (freqs >= max(f0_hz * 1.5, 400.0)) & (freqs <= max(min(r95 * 1.5, 0.45 * sr), 1500.0))
    if int(np.sum(slope_mask)) >= 4:
        octaves = np.log2(freqs[slope_mask])
        mag_db = 20.0 * np.log10(np.maximum(mean_mag[slope_mask], _EPS))
        slope_db_oct = float(np.polyfit(octaves, mag_db, 1)[0])
    else:
        slope_db_oct = -6.0

    if slope_db_oct <= -18.0:
        filter_poles: Literal["12dB/oct (2-pole)", "24dB/oct (4-pole)", "bright/open"] = "24dB/oct (4-pole)"
    elif slope_db_oct <= -10.5:
        filter_poles = "12dB/oct (2-pole)"
    else:
        filter_poles = "bright/open"

    # Resonance peak prominence above local smoothed spectral envelope
    mag_db_full = 20.0 * np.log10(np.maximum(mean_mag, _EPS))
    smooth_db = signal.medfilt(mag_db_full, kernel_size=15) if mag_db_full.size >= 15 else mag_db_full
    resid = mag_db_full - smooth_db
    res_band = (freqs >= max(f0_hz * 1.8, 300.0)) & (freqs <= min(12000.0, 0.45 * sr))
    if np.any(res_band):
        res_idx = int(np.argmax(resid[res_band]))
        res_prom_db = max(0.0, float(resid[res_band][res_idx]))
        res_freq_hz = float(freqs[res_band][res_idx])
    else:
        res_prom_db = 0.0
        res_freq_hz = 0.0

    spectral = SpectralFilterFeatures(
        centroid_hz_mean=round(c_mean, 1),
        centroid_hz_attack=round(c_attack, 1),
        centroid_hz_sustain=round(c_sustain, 1),
        centroid_decay_ms=round(c_decay_ms, 1),
        centroid_to_f0_ratio=round(float(c_mean / max(f0_hz, 20.0)), 2),
        rolloff85_hz=round(r85, 1),
        rolloff95_hz=round(r95, 1),
        spectral_slope_db_per_oct=round(slope_db_oct, 2),
        estimated_filter_poles=filter_poles,
        spectral_flatness=round(flat_mean, 4),
        resonance_prominence_db=round(res_prom_db, 2),
        resonance_freq_hz=round(res_freq_hz, 1),
        band_energies_db=band_energies_db,
    )

    # --- Engine Archetype Analysis ---
    if seg.size >= 256:
        y_harm, y_perc = librosa.effects.hpss(seg.astype(np.float32), n_fft=n_fft)
        e_harm = float(np.sum(y_harm.astype(np.float64) ** 2))
        e_perc = float(np.sum(y_perc.astype(np.float64) ** 2))
        e_tot = e_harm + e_perc + _EPS
        harm_ratio = float(e_harm / e_tot)
        perc_ratio = float(e_perc / e_tot)
    else:
        harm_ratio = 1.0
        perc_ratio = 0.0

    # High-resolution spectrum for harmonic vs inharmonic/FM partial analysis
    hi_nfft = min(16384, max(4096, 1 << int(np.ceil(np.log2(max(seg.size, 4096))))))
    hi_seg = seg[: min(seg.size, hi_nfft)]
    hi_mag = np.abs(np.fft.rfft(hi_seg * np.hanning(hi_seg.size), n=hi_nfft))
    hi_freqs = np.fft.rfftfreq(hi_nfft, d=1.0 / sr)
    hi_pow = hi_mag**2

    odd_pow = 0.0
    even_pow = 0.0
    harm_band_pow = 0.0
    inharm_devs: list[float] = []
    f0_safe = max(f0_hz, 30.0)
    tol_hz = max(12.0, f0_safe * 0.045)

    for k in range(1, 13):
        fk = k * f0_safe
        if fk >= 0.45 * sr:
            break
        mask = np.abs(hi_freqs - fk) <= tol_hz
        if not np.any(mask):
            continue
        local_pow = float(np.sum(hi_pow[mask]))
        peak_f = float(hi_freqs[mask][int(np.argmax(hi_pow[mask]))])
        harm_band_pow += local_pow
        if k % 2 == 1:
            odd_pow += local_pow
        else:
            even_pow += local_pow
        if k >= 2 and local_pow > float(np.max(hi_pow)) * 1e-4:
            inharm_devs.append(abs(peak_f - fk) / fk)

    total_hi_pow = float(np.sum(hi_pow[(hi_freqs >= f0_safe * 0.7) & (hi_freqs <= min(f0_safe * 13.0, 0.45 * sr))])) + _EPS
    non_harm_pow = max(total_hi_pow - harm_band_pow, _EPS)
    hnr_db = float(10.0 * np.log10(max(harm_band_pow, _EPS) / non_harm_pow))
    odd_even_db = float(10.0 * np.log10(max(odd_pow, _EPS) / max(even_pow, _EPS)))
    inharmonicity = float(np.mean(inharm_devs)) if inharm_devs else 0.0
    non_integer_ratio = float(np.clip(non_harm_pow / total_hi_pow, 0.0, 1.0))

    # Heuristic classification aligned to Kurzweil PC4 engines
    if non_integer_ratio >= 0.42 and flat_mean < 0.15 and adsr.attack_ms < 40.0:
        pred_engine: Literal["vast_va", "fm_6op", "rompler_keymap", "kb3_organ", "hybrid"] = "fm_6op"
        conf = float(np.clip(0.55 + (non_integer_ratio - 0.42), 0.55, 0.95))
        rationale = (
            f"High non-integer sideband energy ({non_integer_ratio:.2f}) with tonal spectrum "
            f"(flatness {flat_mean:.3f}) and fast attack ({adsr.attack_ms:.1f} ms) matches 6-op FM synthesis."
        )
    elif adsr.attack_ms < 25.0 and abs(adsr.sustain_db) < 3.5 and hnr_db > 10.0 and c_attack <= c_sustain * 1.15:
        pred_engine = "kb3_organ"
        conf = 0.72
        rationale = (
            f"Instant onset ({adsr.attack_ms:.1f} ms), flat sustain ({adsr.sustain_db:.1f} dB), "
            "and stationary integer harmonics match KB3 Tonewheel Organ / static drawbars."
        )
    elif perc_ratio > 0.28 or (inharmonicity > 0.008 and adsr.sustain_db < -8.0):
        pred_engine = "rompler_keymap"
        conf = 0.75
        rationale = (
            f"Percussive attack transient ({perc_ratio:.2f}) and natural partial inharmonicity ({inharmonicity:.4f}) "
            "indicate acoustic/electro-mechanical ROMpler Keymap (piano/EP/strings/mallet)."
        )
    elif hnr_db >= 4.0 and non_integer_ratio < 0.42:
        pred_engine = "vast_va"
        conf = float(np.clip(0.65 + 0.02 * min(hnr_db, 15.0), 0.65, 0.95))
        rationale = (
            f"Strong integer harmonic series (HNR {hnr_db:.1f} dB, odd/even {odd_even_db:+.1f} dB, "
            f"slope {slope_db_oct:.1f} dB/oct) matches V.A.S.T. subtractive / virtual-analog synthesis."
        )
    else:
        pred_engine = "hybrid"
        conf = 0.55
        rationale = "Mixed harmonic/noisy/inharmonic character suggests a layered V.A.S.T. + Keymap or Multi patch."

    engine = EngineArchetypeFeatures(
        hnr_db=round(hnr_db, 2),
        harmonic_ratio=round(harm_ratio, 3),
        percussive_ratio=round(perc_ratio, 3),
        odd_even_harmonic_ratio_db=round(odd_even_db, 2),
        inharmonicity_index=round(inharmonicity, 5),
        non_integer_sideband_ratio=round(non_integer_ratio, 3),
        predicted_engine=pred_engine,
        engine_confidence=round(conf, 2),
        engine_rationale=rationale,
    )
    return spectral, engine


def _extract_stereo_and_fx(stereo: np.ndarray, sr: int, onset_sample: int, hold_s: float | None) -> StereoFXFeatures:
    """Extract Mid/Side ratio, stereo width, ICC modulation (chorus/phaser), delay peaks, and band RT60."""
    left = stereo[:, 0].astype(np.float64)
    right = stereo[:, 1].astype(np.float64)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)

    e_mid = float(np.sum(mid**2)) + _EPS
    e_side = float(np.sum(side**2))
    ms_ratio_db = float(10.0 * np.log10(e_mid / max(e_side, _EPS)))
    stereo_width = float(np.clip(np.sqrt(e_side / (e_mid + e_side)), 0.0, 1.0))

    # Frame-wise Inter-Channel Cross-Correlation (ICC) to detect chorus/phaser time-varying decorrelation
    win = max(256, int(round(0.04 * sr)))
    hop = win // 2
    n_frames = max(0, (stereo.shape[0] - win) // hop)
    iccs: list[float] = []
    for i in range(n_frames):
        s0 = i * hop
        l_seg = left[s0 : s0 + win]
        r_seg = right[s0 : s0 + win]
        denom = float(np.linalg.norm(l_seg) * np.linalg.norm(r_seg))
        if denom > 1e-6:
            iccs.append(float(np.dot(l_seg, r_seg) / denom))

    icc_mean = float(np.mean(iccs)) if iccs else 1.0
    icc_var = float(np.var(iccs)) if len(iccs) > 1 else 0.0
    chorus_detected = bool((stereo_width >= 0.12 and icc_mean < 0.92) or icc_var >= 0.015)

    # Delay / echo detection via autocorrelation of post-onset amplitude envelope at 60..800 ms lags
    mono = to_mono(stereo)
    env_hop = max(1, int(round(0.005 * sr)))
    n_env = mono.size // env_hop
    delay_detected = False
    delay_time_ms = 0.0
    delay_strength = 0.0
    if n_env >= 40:
        env = np.sqrt(np.mean(mono[: n_env * env_hop].reshape(n_env, env_hop).astype(np.float64) ** 2, axis=1))
        # High-pass envelope derivative to isolate discrete echo pulses
        d_env = np.maximum(np.diff(env, prepend=env[0]), 0.0)
        d_norm = d_env - np.mean(d_env)
        ac_denom = float(np.dot(d_norm, d_norm))
        if ac_denom > _EPS:
            ac = signal.correlate(d_norm, d_norm, mode="full")[d_norm.size - 1 :] / ac_denom
            min_lag = max(1, int(round(0.060 * sr / env_hop)))
            max_lag = min(ac.size - 1, int(round(0.800 * sr / env_hop)))
            if max_lag > min_lag + 2:
                region = ac[min_lag:max_lag]
                p_idx = int(np.argmax(region))
                best_val = float(region[p_idx])
                if best_val >= 0.28:
                    delay_detected = True
                    delay_time_ms = float((min_lag + p_idx) * env_hop * 1000.0 / sr)
                    delay_strength = best_val

    # Band-limited reverb tail RT60 estimation
    tail_start = (
        max(0, min(mono.size - 1, onset_sample + int(round(hold_s * sr))))
        if hold_s is not None
        else max(0, min(mono.size - 1, int(mono.size * 0.55)))
    )
    tail = mono[tail_start:]
    rt60_full = _estimate_rt60_from_tail(tail, sr)
    rt60_low = rt60_full
    rt60_high = rt60_full
    if tail.size >= max(128, int(0.1 * sr)) and sr > 4000:
        sos_lo = signal.butter(4, min(800.0 / (0.5 * sr), 0.95), btype="lowpass", output="sos")
        sos_hi = signal.butter(4, min(2000.0 / (0.5 * sr), 0.95), btype="highpass", output="sos")
        rt60_low = _estimate_rt60_from_tail(signal.sosfilt(sos_lo, tail), sr)
        rt60_high = _estimate_rt60_from_tail(signal.sosfilt(sos_hi, tail), sr)

    return StereoFXFeatures(
        mid_side_ratio_db=round(float(np.clip(ms_ratio_db, -60.0, 60.0)), 2),
        stereo_width=round(stereo_width, 3),
        icc_mean=round(float(np.clip(icc_mean, -1.0, 1.0)), 3),
        icc_time_variance=round(icc_var, 5),
        chorus_detected=chorus_detected,
        delay_detected=delay_detected,
        delay_time_ms=round(delay_time_ms, 1),
        delay_strength=round(delay_strength, 3),
        reverb_rt60_s=round(rt60_full, 3),
        reverb_low_rt60_s=round(rt60_low, 3),
        reverb_high_rt60_s=round(rt60_high, 3),
    )


def extract_stereo_and_fx_fast(
    audio: np.ndarray,
    sr: int,
    *,
    hold_s: float | None = None,
) -> StereoFXFeatures:
    """Fast Stereo/FX-only extraction (~15 ms) skipping heavy pYIN and HPSS computations."""
    stereo = ensure_stereo(audio)
    onset = detect_onset(to_mono(stereo), sr)
    return _extract_stereo_and_fx(stereo, sr, onset_sample=onset.onset_sample, hold_s=hold_s)


def extract_timbre_profile(
    audio: np.ndarray,
    sr: int,
    *,
    hold_s: float | None = None,
) -> TimbreProfile:
    """Extract all 5 synthesis-relevant acoustic feature groups from mono or stereo audio."""
    stereo = ensure_stereo(audio)
    mono = to_mono(stereo)

    adsr, onset_sample, _ = _extract_adsr(mono, sr, hold_s=hold_s)
    pitch_mod = _extract_pitch_and_mod(mono, sr, onset_sample=onset_sample)
    spectral, engine = _extract_spectral_and_engine(
        mono,
        sr,
        onset_sample=onset_sample,
        f0_hz=pitch_mod.f0_hz_median,
        adsr=adsr,
    )
    stereo_fx = _extract_stereo_and_fx(stereo, sr, onset_sample=onset_sample, hold_s=hold_s)

    return TimbreProfile(
        sample_rate=int(sr),
        duration_s=round(float(stereo.shape[0] / sr), 4),
        engine=engine,
        adsr=adsr,
        spectral=spectral,
        pitch_mod=pitch_mod,
        stereo_fx=stereo_fx,
    )
