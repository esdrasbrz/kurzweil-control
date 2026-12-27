"""Multimodal iteration artifact generator: aligned WAVs, A/B listening file, 4-panel PNG, and metrics JSON."""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from pydantic import BaseModel

from kurzweil_control.audio.align import (
    AlignmentResult,
    align_to_reference,
    ensure_stereo,
    to_mono,
)
from kurzweil_control.cloning.metrics import (
    ComparisonReport,
    PrecomputedTarget,
    compare_audio,
)

_EPS = 1e-10


class IterationArtifacts(BaseModel):
    """Paths to all generated multimodal artifacts for a single cloning iteration."""

    iteration: int
    pc4_wav: str
    ab_wav: str
    compare_png: str
    metrics_json: str
    similarity_score: float


def write_ab_wav(
    target: np.ndarray,
    candidate: np.ndarray,
    sr: int,
    output_path: str | Path,
    *,
    gap_ms: float = 300.0,
) -> Path:
    """Write concatenated `[Target] -> gap_ms silence -> [PC4]` stereo WAV for instant A/B listening."""
    t_st = ensure_stereo(target)
    c_st = ensure_stereo(candidate)
    gap_frames = max(1, int(round(sr * gap_ms / 1000.0)))
    gap = np.zeros((gap_frames, 2), dtype=np.float32)

    combined = np.concatenate([t_st, gap, c_st], axis=0)
    peak = float(np.max(np.abs(combined))) if combined.size else 0.0
    if peak > 0.98:
        combined = (combined * (0.95 / peak)).astype(np.float32)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), combined, sr, subtype="PCM_24")
    return out


def render_comparison_plot(
    target: np.ndarray,
    candidate: np.ndarray,
    sr: int,
    report: ComparisonReport,
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Render a 4-panel diagnostic PNG comparing Target vs PC4 audio.

    Panels:
      1. Target vs PC4 Log-Mel Spectrograms (top-left & top-right)
      2. Signed Difference Spectrogram (PC4 - Target, dB) (bottom-left)
      3. ADSR Amplitude Envelope + Average Harmonic Spectrum / Centroid overlay (bottom-right)
    """
    t_mono = to_mono(target).astype(np.float32)
    c_mono = to_mono(candidate).astype(np.float32)
    n = min(t_mono.size, c_mono.size)
    t_mono = t_mono[:n]
    c_mono = c_mono[:n]

    fmax = min(16000.0, 0.49 * sr)
    hop = 512
    n_fft = 2048

    mel_t = librosa.feature.melspectrogram(y=t_mono, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=96, fmin=20.0, fmax=fmax)
    mel_c = librosa.feature.melspectrogram(y=c_mono, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=96, fmin=20.0, fmax=fmax)
    ref = max(float(np.max(mel_t)), float(np.max(mel_c)), _EPS)
    db_t = librosa.power_to_db(mel_t + _EPS, ref=ref, top_db=80.0)
    db_c = librosa.power_to_db(mel_c + _EPS, ref=ref, top_db=80.0)
    diff_db = db_c - db_t

    times = np.arange(db_t.shape[1]) * (hop / sr)
    mel_freqs = librosa.mel_frequencies(n_mels=96, fmin=20.0, fmax=fmax)
    extent = [0.0, float(times[-1]) if times.size else 1.0, float(mel_freqs[0]), float(mel_freqs[-1])]

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=130)
    try:
        fig.suptitle(
            title or f"Target vs Kurzweil PC4  |  Similarity: {report.similarity_score:.1f}%  (Loss: {report.losses.composite_loss:.3f})",
            fontsize=12,
            fontweight="bold",
        )

        # Panel 1: Target Log-Mel Spectrogram
        ax00 = axes[0, 0]
        im0 = ax00.imshow(db_t, origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=-80, vmax=0)
        ax00.set_title("1. Target Log-Mel Spectrogram (dB)")
        ax00.set_xlabel("Time (s)")
        ax00.set_ylabel("Mel Frequency (Hz)")
        fig.colorbar(im0, ax=ax00, fraction=0.046, pad=0.04)

        # Panel 2: PC4 Candidate Log-Mel Spectrogram
        ax01 = axes[0, 1]
        im1 = ax01.imshow(db_c, origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=-80, vmax=0)
        ax01.set_title("2. Kurzweil PC4 Log-Mel Spectrogram (dB)")
        ax01.set_xlabel("Time (s)")
        ax01.set_ylabel("Mel Frequency (Hz)")
        fig.colorbar(im1, ax=ax01, fraction=0.046, pad=0.04)

        # Panel 3: Signed Difference Spectrogram (Red = PC4 brighter/louder, Blue = PC4 missing energy)
        ax10 = axes[1, 0]
        im2 = ax10.imshow(diff_db, origin="lower", aspect="auto", extent=extent, cmap="coolwarm", vmin=-25, vmax=25)
        ax10.set_title("3. Signed Difference (PC4 - Target, dB)")
        ax10.set_xlabel("Time (s)")
        ax10.set_ylabel("Mel Frequency (Hz)")
        fig.colorbar(im2, ax=ax10, fraction=0.046, pad=0.04)

        # Panel 4: ADSR Amplitude Envelope + Spectral Centroid Trajectory Overlay
        ax11 = axes[1, 1]
        rms_t = librosa.feature.rms(y=t_mono, frame_length=1024, hop_length=hop)[0]
        rms_c = librosa.feature.rms(y=c_mono, frame_length=1024, hop_length=hop)[0]
        env_t = 20.0 * np.log10(np.maximum(rms_t, 1e-5) / (float(np.max(rms_t)) + 1e-5))
        env_c = 20.0 * np.log10(np.maximum(rms_c, 1e-5) / (float(np.max(rms_c)) + 1e-5))
        t_env = np.arange(env_t.size) * (hop / sr)

        l1 = ax11.plot(t_env, env_t, color="#1f77b4", lw=2.0, label="Target Env (dB)")
        l2 = ax11.plot(t_env, env_c, color="#d62728", lw=1.8, linestyle="--", label="PC4 Env (dB)")
        ax11.set_ylim(-65, 3)
        ax11.set_xlabel("Time (s)")
        ax11.set_ylabel("Amplitude (dB rel. peak)")
        ax11.grid(True, alpha=0.25)

        ax11_r = ax11.twinx()
        cent_t = librosa.feature.spectral_centroid(y=t_mono, sr=sr, n_fft=n_fft, hop_length=hop)[0]
        cent_c = librosa.feature.spectral_centroid(y=c_mono, sr=sr, n_fft=n_fft, hop_length=hop)[0]
        t_c = np.arange(cent_t.size) * (hop / sr)
        l3 = ax11_r.plot(t_c, cent_t / 1000.0, color="#2ca02c", lw=1.4, alpha=0.8, label="Target Centroid (kHz)")
        l4 = ax11_r.plot(t_c, cent_c / 1000.0, color="#ff7f0e", lw=1.4, linestyle=":", alpha=0.9, label="PC4 Centroid (kHz)")
        ax11_r.set_ylabel("Spectral Centroid (kHz)")

        lines = l1 + l2 + l3 + l4
        labels = [ln.get_label() for ln in lines]
        ax11.legend(lines, labels, loc="upper right", fontsize=7.5, framealpha=0.85)
        ax11.set_title(
            f"4. ADSR & Centroid | Att Δ{report.feature_deltas.get('attack_ms', 0):+.0f}ms, "
            f"Width Δ{report.feature_deltas.get('stereo_width', 0):+.2f}"
        )

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(out))
    finally:
        plt.close(fig)
    return out


def generate_iteration_artifacts(
    target: np.ndarray,
    candidate: np.ndarray,
    sr: int,
    output_dir: str | Path,
    iteration: int,
    *,
    report: ComparisonReport | None = None,
    aligned: AlignmentResult | None = None,
    precomputed_target: PrecomputedTarget | None = None,
    hold_s: float | None = None,
    max_lag_ms: float = 30.0,
) -> tuple[IterationArtifacts, ComparisonReport]:
    """Align target & PC4 candidate and write iter_k_pc4.wav, iter_k_ab.wav, iter_k_compare.png, and iter_k_metrics.json."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"iter_{iteration:03d}"

    if aligned is None:
        aligned = align_to_reference(target, candidate, sr, max_lag_ms=max_lag_ms, normalize_loudness=True)
    if report is None:
        report = compare_audio(
            aligned.target,
            aligned.candidate,
            sr,
            align=False,
            hold_s=hold_s,
            precomputed_target=precomputed_target,
        )
        report.alignment_lag_ms = aligned.lag_ms
        report.loudness_gain_db = aligned.gain_db

    pc4_wav = out / f"{prefix}_pc4.wav"
    sf.write(str(pc4_wav), aligned.candidate, sr, subtype="FLOAT")

    ab_wav = write_ab_wav(aligned.target, aligned.candidate, sr, out / f"{prefix}_ab.wav")
    compare_png = render_comparison_plot(
        aligned.target,
        aligned.candidate,
        sr,
        report,
        out / f"{prefix}_compare.png",
        title=f"Iteration {iteration}  |  Similarity: {report.similarity_score:.1f}%  |  MR-STFT: {report.losses.mr_stft_total:.3f}",
    )

    metrics_json = out / f"{prefix}_metrics.json"
    metrics_json.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

    artifacts = IterationArtifacts(
        iteration=iteration,
        pc4_wav=str(pc4_wav.resolve()),
        ab_wav=str(ab_wav.resolve()),
        compare_png=str(compare_png.resolve()),
        metrics_json=str(metrics_json.resolve()),
        similarity_score=report.similarity_score,
    )
    return artifacts, report
