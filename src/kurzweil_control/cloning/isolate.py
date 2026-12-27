"""Stage 0 target acquisition: audio loading, BlackHole loopback, stem separation, and MIDI probe extraction."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field
from scipy import signal

from kurzweil_control.audio.align import detect_onset, ensure_stereo, to_mono
from kurzweil_control.audio.capture import AudioCaptureEngine

_EPS = 1e-12
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FFMPEG_TIMEOUT_S = 120
_DEMUCS_TIMEOUT_S = 600


def _validate_roformer_model(model: str) -> str:
    """Ensure roformer_model is a plain filename without path separators or traversal."""
    if (
        not model
        or "/" in model
        or "\\" in model
        or ".." in model
        or "\x00" in model
        or model in (".", "..")
        or Path(model).name != model
    ):
        raise ValueError(
            f"Invalid roformer_model {model!r}: must be a plain filename without path separators or '..'."
        )
    return model


class CloningDependencyError(ImportError):
    """Raised when an optional [cloning] dependency (audio-separator, demucs, basic-pitch) is missing."""


class MidiProbeStimulus(BaseModel):
    """Extracted MIDI stimulus mirroring the target audio's pitch, voicing, duration, and dynamics."""

    midi_notes: list[int]
    primary_note: int
    note_names: list[str]
    tuning_offset_cents: float = 0.0
    duration_s: float = 1.0
    velocity: int = 90
    is_polyphonic: bool = False
    segment_start_s: float = 0.0
    segment_end_s: float = 1.0


class IsolationResult(BaseModel):
    """Result of Stage 0 target audio preparation and optional stem separation."""

    source_path: str
    isolated_wav_path: str
    sample_rate: int
    duration_s: float
    backend: str
    stem_name: str
    all_stems: dict[str, str] = Field(default_factory=dict)
    stimulus: MidiProbeStimulus
    full_excerpt_wav_path: str | None = None
    event_window_s: tuple[float, float] | None = None


def midi_to_note_name(midi_note: int) -> str:
    """Convert MIDI note number (0..127) to standard scientific pitch name (60 -> 'C4')."""
    note = int(np.clip(midi_note, 0, 127))
    octave = (note // 12) - 1
    return f"{_NOTE_NAMES[note % 12]}{octave}"


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality polyphase resampling for mono or stereo float32 audio."""
    if orig_sr == target_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    gcd = int(np.gcd(orig_sr, target_sr))
    up = target_sr // gcd
    down = orig_sr // gcd
    if audio.ndim == 1:
        return np.asarray(signal.resample_poly(audio.astype(np.float64), up, down), dtype=np.float32)
    cols = [
        signal.resample_poly(audio[:, c].astype(np.float64), up, down)
        for c in range(audio.shape[1])
    ]
    return np.column_stack(cols).astype(np.float32)


def load_audio(
    path: str | Path,
    *,
    target_sr: int | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> tuple[np.ndarray, int]:
    """Load audio from WAV/FLAC/OGG (via soundfile) or MP3/M4A/AAC (via ffmpeg), trimmed & stereoized."""
    if start_s is not None and (not math.isfinite(start_s) or start_s < 0):
        raise ValueError(f"start_s must be finite and >= 0, got {start_s}")
    if end_s is not None and (not math.isfinite(end_s) or end_s < 0):
        raise ValueError(f"end_s must be finite and >= 0, got {end_s}")
    if target_sr is not None and (isinstance(target_sr, bool) or not 8000 <= int(target_sr) <= 192000):
        raise ValueError(f"target_sr must be in 8000..192000, got {target_sr!r}")

    src_raw = Path(path)
    if not src_raw.exists():
        raise FileNotFoundError(f"Audio file not found: {src_raw}")
    if not src_raw.is_file():
        raise ValueError(f"Audio path is not a regular file: {src_raw}")
    src = src_raw.resolve()

    audio: np.ndarray
    sr: int
    try:
        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
        audio = ensure_stereo(data)
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError(
                f"Cannot decode {src.name} with soundfile and `ffmpeg` is not installed on PATH."
            ) from None
        with tempfile.TemporaryDirectory(prefix="kurzweil_dec_") as tmpdir:
            tmp_wav = Path(tmpdir) / "decoded.wav"
            cmd = [
                ffmpeg_bin,
                "-nostdin",
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-i",
                f"file:{src}",
            ]
            if start_s is not None and start_s > 0:
                cmd.extend(["-ss", f"{start_s:.6f}"])
            if end_s is not None:
                if start_s is not None and start_s > 0:
                    cmd.extend(["-t", f"{max(0.01, end_s - start_s):.6f}"])
                else:
                    cmd.extend(["-to", f"{end_s:.6f}"])
            cmd.extend(["-c:a", "pcm_f32le", str(tmp_wav)])
            subprocess.run(  # noqa: S603
                cmd,
                check=True,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=_FFMPEG_TIMEOUT_S,
            )
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
            audio = ensure_stereo(data)
            start_s = None
            end_s = None

    if start_s is not None or end_s is not None:
        i0 = max(0, int(round((start_s or 0.0) * sr)))
        i1 = audio.shape[0] if end_s is None else min(audio.shape[0], int(round(end_s * sr)))
        if i1 <= i0:
            raise ValueError(f"Invalid trim window: start_s={start_s}, end_s={end_s}")
        audio = audio[i0:i1]

    if target_sr is not None and sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr

    return ensure_stereo(audio), int(sr)


def record_from_blackhole(
    duration_s: float,
    output_path: str | Path,
    *,
    device: str = "BlackHole 2ch",
    sample_rate: int | Literal["auto"] = 48000,
) -> Path:
    """Capture a reference audio excerpt from macOS BlackHole virtual loopback into a WAV file."""
    engine = AudioCaptureEngine(
        device=device,
        input_channels=(1, 2),
        sample_rate=sample_rate,
        force_stereo=True,
    )
    captured = engine.record_duration(duration_s=duration_s, check_tcc=True)
    return captured.save_wav(output_path)


def separate_stems(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    backend: Literal["auto", "roformer", "htdemucs_6s", "none"] = "auto",
    target_instrument: str = "synth",
    roformer_model: str = "model_bs_roformer_ep_368_sdr_12.9628.ckpt",
) -> tuple[str, Path, dict[str, Path]]:
    """Separate stems using BS-RoFormer (`audio-separator`) or 6-stem `htdemucs_6s` fallback.

    Returns `(used_backend, selected_stem_path, all_stems_map)`.
    """
    _validate_roformer_model(roformer_model)
    src_raw = Path(input_path)
    if not src_raw.exists():
        raise FileNotFoundError(f"Audio file not found: {src_raw}")
    if not src_raw.is_file():
        raise ValueError(f"Audio path is not a regular file: {src_raw}")
    src = src_raw.resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if backend == "none":
        return "none", src, {"original": src}

    if backend in ("auto", "roformer"):
        try:
            from audio_separator.separator import Separator  # type: ignore[import-not-found]

            sep = Separator(output_dir=str(out), output_format="WAV")
            sep.load_model(model_filename=roformer_model)
            produced = [Path(p) for p in sep.separate(str(src))]
            stems: dict[str, Path] = {}
            for p in produced:
                full = p if p.is_absolute() else out / p
                key = "vocals" if "vocal" in full.stem.lower() else "instrumental"
                stems[key] = full
            selected = stems.get("instrumental") or stems.get("vocals") or (produced[0] if produced else src)
            if not selected.is_absolute():
                selected = out / selected
            return "roformer", selected, stems
        except ImportError:
            if backend == "roformer":
                raise CloningDependencyError(
                    "BS-RoFormer stem separation requires `audio-separator`. "
                    "Install optional cloning dependencies via: `uv sync --extra cloning` "
                    "(or `uv pip install 'audio-separator[cpu]'`)."
                ) from None

    if backend in ("auto", "htdemucs_6s"):
        try:
            import demucs  # type: ignore[import-not-found]  # noqa: F401

            has_demucs = True
        except ImportError:
            has_demucs = False

        if not has_demucs:
            raise CloningDependencyError(
                "Stem separation requires either `audio-separator` (BS-RoFormer) or `demucs` (`htdemucs_6s`). "
                "Install optional cloning dependencies via: `uv sync --extra cloning`, "
                "or pass `separate_backend='none'` for an already-isolated sample."
            )

        stem_dir = (out / "htdemucs_6s" / src.stem).resolve()
        if not stem_dir.is_relative_to(out):
            raise ValueError(
                f"Refusing stem output path outside output_dir: {stem_dir} (stem={src.stem!r})"
            )

        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "-n",
            "htdemucs_6s",
            "-o",
            str(out),
            "--",
            str(src),
        ]
        subprocess.run(  # noqa: S603
            cmd,
            check=True,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=_DEMUCS_TIMEOUT_S,
        )
        stems = {p.stem.lower(): p for p in sorted(stem_dir.glob("*.wav"))} if stem_dir.exists() else {}
        inst_map = {
            "piano": "piano",
            "ep": "piano",
            "keys": "piano",
            "guitar": "guitar",
            "bass": "bass",
            "drums": "drums",
            "vocals": "vocals",
            "synth": "other",
            "pad": "other",
            "lead": "other",
            "strings": "other",
            "brass": "other",
            "organ": "other",
        }
        preferred = inst_map.get(target_instrument.lower(), "other")
        selected = stems.get(preferred) or stems.get("other") or stems.get("piano") or src
        return "htdemucs_6s", selected, stems

    raise ValueError(f"Unsupported stem separation backend: {backend!r}")


def _detect_polyphonic_notes(mono: np.ndarray, sr: int, primary_midi: int) -> list[int]:
    """Detect prominent chord notes from CQT harmonic peaks relative to the strongest note."""
    if mono.size < 2048:
        return [primary_midi]
    hop = 512
    buf = mono.astype(np.float32)
    min_len = max(16384, int(sr * 0.75))
    if buf.size < min_len:
        buf = np.pad(buf, (0, min_len - buf.size))
    cqt = np.abs(
        librosa.cqt(
            buf,
            sr=sr,
            hop_length=hop,
            n_bins=72,
            bins_per_octave=12,
            fmin=float(librosa.note_to_hz("C2")),
        )
    )
    mean_spec = np.mean(cqt, axis=1)
    if float(np.max(mean_spec)) <= _EPS:
        return [primary_midi]

    rel_db = 20.0 * np.log10(np.maximum(mean_spec, _EPS) / float(np.max(mean_spec)))
    peaks, _ = signal.find_peaks(rel_db, height=-10.0, distance=2, prominence=4.0)
    base_midi = 36  # C2
    # Filter out obvious 2nd/3rd/4th harmonic overtones of lower detected pitches
    candidate_notes = sorted(int(base_midi + p) for p in peaks if 36 <= base_midi + p <= 108)
    chord: list[int] = []
    for n in candidate_notes:
        is_harmonic = any((n - root) in (12, 19, 24, 28, 31) for root in chord)
        if not is_harmonic:
            chord.append(n)
    if primary_midi not in chord:
        chord.append(primary_midi)
    chord = sorted(set(chord))[:6]
    return chord


def select_cleanest_event_window(
    audio: np.ndarray,
    sr: int,
    *,
    min_hold_s: float = 0.6,
    max_hold_s: float = 1.8,
    max_total_s: float = 2.8,
    pre_onset_s: float = 0.015,
) -> tuple[float, float, float]:
    """Find the cleanest single-chord or single-note event slice inside a longer audio excerpt.

    Comparing a 10s multi-chord phrase against a 4s static MIDI probe corrupts MR-STFT, ADSR,
    and RT60 metrics and slows capture by 3x. This scores candidate onset-bounded windows by
    onset cleanliness, active energy, harmonic stability (low chroma variance), and usable hold
    duration, returning `(start_s, end_s, suggested_hold_s)`.
    """
    mono = to_mono(audio)
    total_s = float(mono.size / sr) if sr > 0 else 0.0
    if mono.size == 0 or total_s <= 0.0 or float(np.max(np.abs(mono))) <= _EPS:
        return 0.0, total_s, float(np.clip(total_s, min_hold_s, max_hold_s))

    if total_s <= max_total_s:
        onset = detect_onset(mono, sr)
        t0 = max(0.0, onset.onset_time_s - pre_onset_s)
        rem = max(0.05, total_s - t0)
        hold_s = float(np.clip(rem * 0.72, min(min_hold_s, rem), min(max_hold_s, rem)))
        return round(t0, 4), round(total_s, 4), round(hold_s, 3)

    hop = 512
    y = mono.astype(np.float32)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop,
        backtrack=True,
        wait=max(1, int(round(0.25 * sr / hop))),
    )
    onset_times = [float(f * hop / sr) for f in onset_frames]
    first_onset = detect_onset(mono, sr).onset_time_s
    if not onset_times or abs(onset_times[0] - first_onset) > 0.15:
        onset_times = sorted(set([first_onset, *onset_times]))

    rms_all = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    global_rms_peak = float(np.max(rms_all)) if rms_all.size else _EPS
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=2048, hop_length=hop)

    best_score = -1e9
    best_window = (0.0, min(total_s, max_total_s), float(min(max_hold_s, total_s * 0.7)))

    for idx, t0 in enumerate(onset_times):
        if total_s - t0 < min_hold_s:
            continue
        # Find next distinct onset after min_hold_s (or cap at max_total_s)
        next_t = min(total_s, t0 + max_total_s)
        for nxt in onset_times[idx + 1 :]:
            if nxt >= t0 + min_hold_s:
                next_t = min(next_t, nxt)
                break
        dur = next_t - t0
        if dur < min_hold_s:
            continue

        f0 = max(0, min(rms_all.size - 1, int(round(t0 * sr / hop))))
        f1 = max(f0 + 2, min(rms_all.size, int(round(next_t * sr / hop))))
        seg_rms = rms_all[f0:f1]
        seg_peak = float(np.max(seg_rms)) if seg_rms.size else 0.0
        if seg_peak < global_rms_peak * 0.18:
            continue

        # Pre-onset quietness -> clean attack transient without prior chord bleed
        pre_lo = max(0, f0 - max(2, int(round(0.08 * sr / hop))))
        pre_rms = float(np.mean(rms_all[pre_lo:f0])) if f0 > pre_lo else 0.0
        attack_contrast = float(np.log1p(seg_peak / max(pre_rms, global_rms_peak * 0.02)))

        # Harmonic stability (low frame-to-frame chroma variance = single steady chord/note)
        c_slice = chroma[:, f0 : min(chroma.shape[1], f1)]
        if c_slice.shape[1] >= 4:
            c_norm = c_slice / (np.linalg.norm(c_slice, axis=0, keepdims=True) + _EPS)
            chroma_var = float(np.mean(np.var(c_norm, axis=1)))
        else:
            chroma_var = 0.2
        stability = 1.0 / (1.0 + 12.0 * chroma_var)

        # Prefer prominent energy and a comfortable 1.1..2.4s event window
        energy_score = seg_peak / max(global_rms_peak, _EPS)
        dur_bonus = float(np.clip((dur - min_hold_s) / max(1.2, max_total_s - min_hold_s), 0.0, 1.0))

        # Slight bonus for a clean tail decay toward the end of the slice
        tail_ratio = float(np.mean(seg_rms[-max(1, seg_rms.size // 4) :]) / max(seg_peak, _EPS))
        decay_bonus = float(np.clip(1.0 - tail_ratio, 0.0, 1.0))

        score = (
            1.4 * stability
            + 1.1 * energy_score
            + 0.7 * min(attack_contrast, 3.0) / 3.0
            + 0.6 * dur_bonus
            + 0.4 * decay_bonus
        )
        if score > best_score:
            best_score = score
            ev_start = max(0.0, t0 - pre_onset_s)
            ev_end = min(total_s, next_t)
            hold_est = float(np.clip((ev_end - t0) * 0.68, min_hold_s, min(max_hold_s, ev_end - t0)))
            best_window = (round(ev_start, 4), round(ev_end, 4), round(hold_est, 3))

    return best_window


def extract_midi_stimulus(
    audio: np.ndarray,
    sr: int,
    *,
    min_note_s: float = 0.15,
    max_segment_s: float = 1.8,
) -> MidiProbeStimulus:
    """Analyze an isolated target clip to extract pitch(es), tuning offset, velocity, and hold duration."""
    mono = to_mono(audio)
    total_s = float(mono.size / sr) if sr > 0 else 0.0
    if mono.size == 0 or float(np.max(np.abs(mono))) <= _EPS:
        return MidiProbeStimulus(
            midi_notes=[60],
            primary_note=60,
            note_names=["C4"],
            tuning_offset_cents=0.0,
            duration_s=1.0,
            velocity=90,
            is_polyphonic=False,
            segment_start_s=0.0,
            segment_end_s=min(1.0, total_s),
        )

    onset = detect_onset(mono, sr)
    seg_start = onset.onset_sample
    max_len = int(round(max_segment_s * sr))
    seg = mono[seg_start : min(mono.size, seg_start + max_len)]

    # Measure active hold duration where amplitude stays above -24 dB from peak
    win = min(seg.size, max(1, int(round(0.015 * sr))))
    env = np.sqrt(np.convolve(seg.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    peak = float(np.max(env)) if env.size else 0.0
    active = np.flatnonzero(env >= peak * 10.0 ** (-24.0 / 20.0))
    active_dur = float((active[-1] - active[0]) / sr) if active.size > 1 else float(seg.size / sr)
    hold_s = float(np.clip(active_dur, min_note_s, max_segment_s))

    # Fundamental frequency estimation via pYIN (ensure frame_length >= 2 periods of C1)
    min_pyin_frame = 4096 if sr >= 32000 else 2048
    if seg.size >= min_pyin_frame:
        f0, voiced_flag, _ = librosa.pyin(
            seg.astype(np.float32),
            fmin=float(librosa.note_to_hz("C1")),
            fmax=min(float(librosa.note_to_hz("C7")), 0.45 * sr),
            sr=sr,
            frame_length=min_pyin_frame,
            hop_length=512,
        )
        voiced_f0 = f0[np.isfinite(f0) & (voiced_flag if voiced_flag is not None else True)]
    else:
        voiced_f0 = np.array([], dtype=np.float64)

    if voiced_f0.size > 0:
        median_f0 = float(np.median(voiced_f0))
        exact_midi = float(librosa.hz_to_midi(median_f0))
        primary_midi = int(round(exact_midi))
        tuning_cents = float((exact_midi - primary_midi) * 100.0)
    else:
        # Spectral peak fallback for highly percussive/inharmonic FM sounds
        n_fft = min(8192, max(1024, 1 << int(np.ceil(np.log2(max(seg.size, 1024))))))
        mag = np.abs(np.fft.rfft(seg * np.hanning(seg.size), n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        band = (freqs >= 40.0) & (freqs <= 2500.0)
        idx = int(np.argmax(mag[band])) if np.any(band) else 0
        peak_hz = float(freqs[band][idx]) if np.any(band) else 261.6256
        exact_midi = float(librosa.hz_to_midi(max(peak_hz, 20.0)))
        primary_midi = int(round(exact_midi))
        tuning_cents = float((exact_midi - primary_midi) * 100.0)

    primary_midi = int(np.clip(primary_midi, 21, 108))
    notes = _detect_polyphonic_notes(seg, sr, primary_midi)
    # Only flag polyphonic if multiple non-harmonic pitch classes have very strong energy
    is_poly = len(notes) > 1

    # Estimate velocity from transient crest factor + upper-frequency brightness
    rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    crest_db = float(20.0 * np.log10(max(float(np.max(np.abs(seg))), _EPS) / max(rms, _EPS)))
    cent_nfft = min(2048, max(8, 1 << int(np.floor(np.log2(max(seg.size, 8))))))
    centroid = float(
        np.mean(librosa.feature.spectral_centroid(y=seg.astype(np.float32), sr=sr, n_fft=cent_nfft, hop_length=max(4, cent_nfft // 4)))
    )
    vel_est = int(np.clip(round(68.0 + (crest_db - 6.0) * 2.5 + np.log2(max(centroid / 1000.0, 0.25)) * 8.0), 45, 120))

    seg_start_s = float(seg_start / sr)
    seg_end_s = min(total_s, seg_start_s + hold_s)
    return MidiProbeStimulus(
        midi_notes=notes if is_poly else [primary_midi],
        primary_note=primary_midi,
        note_names=[midi_to_note_name(n) for n in (notes if is_poly else [primary_midi])],
        tuning_offset_cents=round(tuning_cents, 2),
        duration_s=round(hold_s, 3),
        velocity=vel_est,
        is_polyphonic=is_poly,
        segment_start_s=round(seg_start_s, 4),
        segment_end_s=round(seg_end_s, 4),
    )


def prepare_target(
    source_path: str | Path,
    output_dir: str | Path,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    separate_backend: Literal["auto", "roformer", "htdemucs_6s", "none"] = "none",
    target_instrument: str = "synth",
    target_sr: int = 48000,
    auto_slice_event: bool = True,
    max_probe_s: float = 1.8,
    max_event_s: float = 2.8,
) -> IsolationResult:
    """Full Stage 0 pipeline: trim/decode source, optionally separate stems, auto-slice cleanest event, extract MIDI probe."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    trimmed, sr = load_audio(source_path, target_sr=target_sr, start_s=start_s, end_s=end_s)
    trimmed_wav = out / "target_excerpt.wav"
    sf.write(str(trimmed_wav), trimmed, sr, subtype="FLOAT")

    used_backend, selected_path, stems = separate_stems(
        trimmed_wav,
        out / "stems",
        backend=separate_backend,
        target_instrument=target_instrument,
    )

    isolated_audio, iso_sr = load_audio(selected_path, target_sr=target_sr)
    full_excerpt_wav = out / "target_full_excerpt.wav"
    sf.write(str(full_excerpt_wav), isolated_audio, iso_sr, subtype="FLOAT")

    event_window: tuple[float, float] | None = None
    suggested_hold_s: float | None = None
    full_dur_s = float(isolated_audio.shape[0] / iso_sr) if iso_sr > 0 else 0.0
    if auto_slice_event and full_dur_s > max_event_s:
        ev_start, ev_end, suggested_hold_s = select_cleanest_event_window(
            isolated_audio,
            iso_sr,
            max_hold_s=max_probe_s,
            max_total_s=max_event_s,
        )
        i0 = max(0, int(round(ev_start * iso_sr)))
        i1 = min(isolated_audio.shape[0], int(round(ev_end * iso_sr)))
        if i1 > i0 + max(16, int(0.1 * iso_sr)):
            isolated_audio = isolated_audio[i0:i1]
            event_window = (ev_start, ev_end)

    isolated_wav = out / "target_isolated.wav"
    sf.write(str(isolated_wav), isolated_audio, iso_sr, subtype="FLOAT")

    stimulus = extract_midi_stimulus(
        isolated_audio,
        iso_sr,
        max_segment_s=min(max_probe_s, suggested_hold_s) if suggested_hold_s is not None else max_probe_s,
    )
    return IsolationResult(
        source_path=str(Path(source_path).resolve()),
        isolated_wav_path=str(isolated_wav.resolve()),
        sample_rate=iso_sr,
        duration_s=round(float(isolated_audio.shape[0] / iso_sr), 4),
        backend=used_backend,
        stem_name=selected_path.stem,
        all_stems={k: str(v.resolve()) for k, v in stems.items()},
        stimulus=stimulus,
        full_excerpt_wav_path=str(full_excerpt_wav.resolve()),
        event_window_s=event_window,
    )
