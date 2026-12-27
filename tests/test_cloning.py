"""Offline unit tests for Stage 0 isolation, timbre feature extraction, metrics, artifacts, and HIL cloning loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from kurzweil_control.cloning import (
    CloningDependencyError,
    CloningSession,
    ParameterSpec,
    compare_audio,
    extract_midi_stimulus,
    extract_timbre_profile,
    generate_iteration_artifacts,
    prepare_target,
    separate_stems,
)

# ---------------------------------------------------------------------------
# Deterministic synthetic sound generators
# ---------------------------------------------------------------------------


def _synth_vast_saw_lpf(
    sr: int = 24000,
    f0: float = 261.6256,
    duration_s: float = 1.2,
    attack_s: float = 0.008,
    cutoff_start_hz: float = 4800.0,
    cutoff_sustain_hz: float = 1200.0,
    release_start_s: float = 0.8,
) -> np.ndarray:
    """Band-limited additive sawtooth with time-varying low-pass filter sweep (2-stage crossfade)."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    saw = np.zeros(n, dtype=np.float64)
    for k in range(1, 28):
        fk = k * f0
        if fk >= 0.45 * sr:
            break
        saw += ((-1.0) ** (k + 1)) * (1.0 / k) * np.sin(2.0 * np.pi * fk * t)
    saw /= np.max(np.abs(saw)) + 1e-12

    # Filter bright vs dark and morph using exponential filter envelope
    sos_hi = signal.butter(4, min(cutoff_start_hz / (0.5 * sr), 0.95), btype="lowpass", output="sos")
    sos_lo = signal.butter(4, min(cutoff_sustain_hz / (0.5 * sr), 0.95), btype="lowpass", output="sos")
    y_hi = signal.sosfilt(sos_hi, saw)
    y_lo = signal.sosfilt(sos_lo, saw)
    f_env = np.exp(-t / 0.14)
    y = f_env * y_hi + (1.0 - f_env) * y_lo

    # ADSR envelope
    amp = np.ones(n, dtype=np.float64)
    att_n = max(1, int(attack_s * sr))
    amp[:att_n] = np.linspace(0.0, 1.0, att_n)
    rel_idx = int(release_start_s * sr)
    if rel_idx < n:
        amp[rel_idx:] = np.exp(-(t[rel_idx:] - t[rel_idx]) / 0.09)
    y = (0.5 * y * amp).astype(np.float32)
    return np.column_stack([y, y])


def _synth_fm_bell(sr: int = 24000, f0: float = 261.6256, duration_s: float = 1.2) -> np.ndarray:
    """Classic 2-operator inharmonic FM bell (C:M = 1 : sqrt(2)) producing Bessel sidebands."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    mod_freq = f0 * np.sqrt(2.0)
    mod_index = 4.5 * np.exp(-t / 0.25)
    y = np.sin(2.0 * np.pi * f0 * t + mod_index * np.sin(2.0 * np.pi * mod_freq * t))
    env = (1.0 - np.exp(-t / 0.003)) * np.exp(-t / 0.35)
    sig = (0.5 * y * env).astype(np.float32)
    return np.column_stack([sig, sig])


def _synth_stereo_chorused_pad(sr: int = 24000, f0: float = 220.0, duration_s: float = 1.5) -> np.ndarray:
    """Slow-attack stereo chorused pad with L/R detune + modulated phase + long decay tail."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    lfo = np.sin(2.0 * np.pi * 0.8 * t)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    for k in range(1, 10):
        amp_k = 1.0 / (k**1.5)
        left += amp_k * np.sin(2.0 * np.pi * k * (f0 * 0.996) * t + 0.9 * k * lfo)
        right += amp_k * np.sin(2.0 * np.pi * k * (f0 * 1.004) * t - 0.9 * k * lfo + 1.2)

    att_n = int(0.22 * sr)
    env = np.ones(n, dtype=np.float64)
    env[:att_n] = np.linspace(0.0, 1.0, att_n)
    rel_idx = int(0.95 * sr)
    env[rel_idx:] = np.exp(-(t[rel_idx:] - t[rel_idx]) / 0.28)

    left = (0.35 * left * env).astype(np.float32)
    right = (0.35 * right * env).astype(np.float32)
    return np.column_stack([left, right])


def _synth_vibrato_lead(sr: int = 24000, f0: float = 440.0, duration_s: float = 1.2) -> np.ndarray:
    """Harmonic lead with 5.5 Hz, ±35 cents pitch vibrato."""
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    vib_rate = 5.5
    depth_ratio = 2.0 ** (35.0 / 1200.0) - 1.0  # ~35 cents
    inst_phase = 2.0 * np.pi * f0 * (t - (depth_ratio / (2.0 * np.pi * vib_rate)) * np.cos(2.0 * np.pi * vib_rate * t))
    y = np.sin(inst_phase) + 0.4 * np.sin(2.0 * inst_phase) + 0.25 * np.sin(3.0 * inst_phase)
    y = (0.35 * y).astype(np.float32)
    return np.column_stack([y, y])


# ---------------------------------------------------------------------------
# Feature Extraction Tests
# ---------------------------------------------------------------------------


def test_extract_timbre_profile_distinguishes_vast_fm_and_stereo_pad() -> None:
    sr = 24000
    saw_prof = extract_timbre_profile(_synth_vast_saw_lpf(sr=sr), sr, hold_s=0.8)
    fm_prof = extract_timbre_profile(_synth_fm_bell(sr=sr), sr, hold_s=0.8)
    pad_prof = extract_timbre_profile(_synth_stereo_chorused_pad(sr=sr), sr, hold_s=0.95)
    vib_prof = extract_timbre_profile(_synth_vibrato_lead(sr=sr), sr, hold_s=1.0)

    # Sawtooth VA with LPF sweep
    assert saw_prof.engine.predicted_engine == "vast_va"
    assert saw_prof.adsr.attack_ms < 40.0
    assert saw_prof.spectral.centroid_hz_attack > saw_prof.spectral.centroid_hz_sustain
    assert saw_prof.stereo_fx.stereo_width < 0.05

    # FM Bell (high non-integer Bessel sidebands -> fm_6op)
    assert fm_prof.engine.non_integer_sideband_ratio > 0.4
    assert fm_prof.engine.predicted_engine == "fm_6op"

    # Stereo Chorused Pad (slow attack + wide stereo + chorus detected + reverb/release tail)
    assert pad_prof.adsr.attack_ms > 100.0
    assert pad_prof.stereo_fx.stereo_width > 0.35
    assert pad_prof.stereo_fx.chorus_detected is True
    assert pad_prof.stereo_fx.reverb_rt60_s > 0.5

    # Vibrato Lead (detects ~5.5 Hz pitch modulation)
    assert abs(vib_prof.pitch_mod.vibrato_rate_hz - 5.5) < 1.2
    assert vib_prof.pitch_mod.vibrato_depth_cents > 12.0


# ---------------------------------------------------------------------------
# Isolation & MIDI Probe Stimulus Tests
# ---------------------------------------------------------------------------


def test_isolate_and_midi_stimulus_extraction(tmp_path: Path) -> None:
    sr = 24000
    saw = _synth_vast_saw_lpf(sr=sr, f0=261.6256, duration_s=1.0)
    src_wav = tmp_path / "target_c4.wav"
    sf.write(str(src_wav), saw, sr, subtype="FLOAT")

    stim = extract_midi_stimulus(saw, sr)
    assert stim.primary_note == 60  # Middle C
    assert "C4" in stim.note_names
    assert abs(stim.tuning_offset_cents) < 15.0
    assert 0.5 <= stim.duration_s <= 1.2

    iso = prepare_target(src_wav, tmp_path / "out", separate_backend="none", target_sr=sr)
    assert Path(iso.isolated_wav_path).exists()
    assert iso.stimulus.primary_note == 60


def test_separate_stems_missing_dependency_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = tmp_path / "song.wav"
    sf.write(str(dummy), np.zeros((1024, 2), dtype=np.float32), 24000)

    import builtins

    real_import = builtins.__import__

    def _block_roformer(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("audio_separator"):
            raise ImportError("mocked missing audio_separator")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_roformer)
    with pytest.raises(CloningDependencyError, match="uv sync --extra cloning"):
        separate_stems(dummy, tmp_path / "stems", backend="roformer")


# ---------------------------------------------------------------------------
# Comparison Metrics & Multimodal Artifacts
# ---------------------------------------------------------------------------


def test_compare_audio_self_vs_mismatch_and_diagnostics() -> None:
    sr = 24000
    target = _synth_vast_saw_lpf(sr=sr, cutoff_start_hz=4500.0, cutoff_sustain_hz=2000.0, attack_s=0.008)
    dark_slow = _synth_vast_saw_lpf(sr=sr, cutoff_start_hz=600.0, cutoff_sustain_hz=450.0, attack_s=0.14)

    rep_self = compare_audio(target, target, sr, hold_s=0.8)
    rep_diff = compare_audio(target, dark_slow, sr, hold_s=0.8)

    assert rep_self.similarity_score > 96.0
    assert rep_self.losses.mr_stft_total < 0.05
    assert rep_diff.similarity_score < rep_self.similarity_score - 15.0
    assert any("attack too slow" in d.lower() for d in rep_diff.diagnostics)
    assert any("too dark" in d.lower() for d in rep_diff.diagnostics)


def test_generate_iteration_artifacts_writes_wav_ab_png_and_json(tmp_path: Path) -> None:
    sr = 24000
    target = _synth_vast_saw_lpf(sr=sr, cutoff_sustain_hz=1800.0, duration_s=0.7)
    cand = _synth_vast_saw_lpf(sr=sr, cutoff_sustain_hz=1000.0, duration_s=0.7)

    artifacts, report = generate_iteration_artifacts(target, cand, sr, tmp_path, iteration=1, hold_s=0.5)

    pc4_wav = Path(artifacts.pc4_wav)
    ab_wav = Path(artifacts.ab_wav)
    png_path = Path(artifacts.compare_png)
    json_path = Path(artifacts.metrics_json)

    assert pc4_wav.exists() and pc4_wav.stat().st_size > 1000
    assert ab_wav.exists() and ab_wav.stat().st_size > pc4_wav.stat().st_size
    assert png_path.exists() and png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert json_path.exists()

    ab_data, ab_sr = sf.read(str(ab_wav))
    assert ab_sr == sr
    assert ab_data.ndim == 2 and ab_data.shape[1] == 2
    assert ab_data.shape[0] > target.shape[0] * 1.8

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["similarity_score"] == report.similarity_score


# ---------------------------------------------------------------------------
# 4-Phase Closed-Loop CloningSession & Continuous Optimizer Tests
# ---------------------------------------------------------------------------


def test_cloning_session_full_four_phase_loop(tmp_path: Path) -> None:
    sr = 24000
    true_cutoff = 2400.0
    target = _synth_vast_saw_lpf(sr=sr, cutoff_start_hz=3200.0, cutoff_sustain_hz=true_cutoff, duration_s=0.6, release_start_s=0.4)

    session_dir = tmp_path / "run_01"
    session = CloningSession.from_array(session_dir, target, sr, scratch_slot=4901)
    assert session.config.scratch_slot == 4901

    # Phase A: Factory Batch Audition should rank closer saw higher than FM bell
    def _factory_probe(prog_id: int, stim: object) -> np.ndarray:
        del stim
        if prog_id == 100:
            return _synth_fm_bell(sr=sr, duration_s=0.6)
        return _synth_vast_saw_lpf(sr=sr, cutoff_start_hz=2800.0, cutoff_sustain_hz=1500.0, duration_s=0.6, release_start_s=0.4)

    audition = session.audition_factory_programs([(100, "DX Bell"), (200, "Warm Saw")], _factory_probe)
    assert audition.best_program_id == 200
    assert len(audition.ranked) == 2

    # Phase B: Single iteration + reload persistence + checkpoint lookup
    # (Phase A default generate_all_artifacts=False only saves full artifacts for the winning #1 candidate -> iter 1)
    rec, _ = session.run_single_iteration(
        {"cutoff_hz": 1800.0},
        lambda p, _s: _synth_vast_saw_lpf(sr=sr, cutoff_start_hz=3200.0, cutoff_sustain_hz=p["cutoff_hz"], duration_s=0.6, release_start_s=0.4),
        label="manual_cutoff_bump",
    )
    assert rec.iteration == 2

    reloaded = CloningSession(session_dir)
    assert len(reloaded.history) == 2
    assert reloaded.get_checkpoint(2).params["cutoff_hz"] == 1800.0

    # Phase C: Continuous Optimization starting far away (550 Hz) should move toward 2400 Hz
    specs = [ParameterSpec(name="cutoff_hz", min_val=400.0, max_val=4500.0, initial=550.0, step=450.0)]
    opt = reloaded.optimize_parameters(
        specs,
        lambda p, _s: _synth_vast_saw_lpf(
            sr=sr,
            cutoff_start_hz=3200.0,
            cutoff_sustain_hz=p["cutoff_hz"],
            duration_s=0.6,
            release_start_s=0.4,
        ),
        method="coordinate",
        max_trials=10,
    )
    assert opt.best_loss < opt.trials[0].loss
    assert abs(opt.best_params["cutoff_hz"] - true_cutoff) < abs(550.0 - true_cutoff)
    assert reloaded.best_iteration() is not None

    # Phase D: Multi-register & multi-velocity verification sweep
    def _verify_play(note: int, vel: int, dur_s: float) -> np.ndarray:
        f0 = float(440.0 * (2.0 ** ((note - 69) / 12.0)))
        gain = 0.25 + 0.65 * (vel / 127.0)
        cutoff = 900.0 + 25.0 * vel
        return _synth_vast_saw_lpf(sr=sr, f0=f0, cutoff_start_hz=cutoff + 600.0, cutoff_sustain_hz=cutoff, duration_s=dur_s, release_start_s=dur_s * 0.7) * gain

    sweep = reloaded.verify_register_velocity(_verify_play, notes=(48, 60, 72), velocities=(55, 110), duration_s=0.4)
    assert len(sweep.cells) == 6
    assert sweep.velocity_brightness_monotonic is True
    assert all(Path(c.wav_path).exists() for c in sweep.cells)


# ---------------------------------------------------------------------------
# Edge-case guards: ParameterSpec bounds, silent/short/mono DSP stability
# ---------------------------------------------------------------------------


def _assert_all_finite(obj: Any) -> None:
    if isinstance(obj, float):
        assert np.isfinite(obj), f"Non-finite float encountered: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_all_finite(v)
    elif isinstance(obj, list):
        for item in obj:
            _assert_all_finite(item)


def test_parameter_spec_rejects_inverted_bounds_and_nonpositive_step() -> None:
    with pytest.raises(ValueError, match="min_val"):
        ParameterSpec(name="cutoff", min_val=100.0, max_val=50.0, initial=75.0)
    with pytest.raises(ValueError, match="step"):
        ParameterSpec(name="cutoff", min_val=0.0, max_val=100.0, initial=50.0, step=0.0)


@pytest.mark.parametrize(
    ("length", "is_silent", "is_mono"),
    [
        (0, True, False),
        (0, True, True),
        (4096, True, False),
        (50, False, True),
        (50, True, True),
        (1000, False, True),
        (1000, False, False),
    ],
)
def test_features_stimulus_and_compare_edge_cases_at_48khz(
    length: int,
    is_silent: bool,
    is_mono: bool,
) -> None:
    sr = 48000
    t = np.arange(length, dtype=np.float32) / float(sr)
    wave = np.zeros(length, dtype=np.float32) if is_silent else (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    audio = wave if is_mono else np.column_stack([wave, wave])

    prof = extract_timbre_profile(audio, sr)
    _assert_all_finite(prof.model_dump())

    stim = extract_midi_stimulus(audio, sr)
    _assert_all_finite(stim.model_dump())

    rep = compare_audio(audio, audio, sr)
    _assert_all_finite(rep.model_dump())
    assert 0.0 <= rep.similarity_score <= 100.0


# ---------------------------------------------------------------------------
# Security regression tests (H-01, H-03, M-02, L-02, L-04)
# ---------------------------------------------------------------------------


def test_cloning_session_rejects_target_wav_traversal_and_oversized_json(tmp_path: Path) -> None:
    sr = 24000
    target = _synth_vast_saw_lpf(sr=sr, duration_s=0.35)
    session_dir = tmp_path / "sess_sec"
    CloningSession.from_array(session_dir, target, sr)

    # 1. Tamper session.json so target_wav_path points outside session_dir
    outside_wav = tmp_path / "outside.wav"
    sf.write(str(outside_wav), target, sr, subtype="FLOAT")
    cfg_path = session_dir / "session.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["target_wav_path"] = str(outside_wav)
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    with pytest.raises(ValueError, match="outside session directory"):
        CloningSession(session_dir)

    # Restore valid path, then tamper via escaping symlink inside session_dir
    escaped_link = session_dir / "escape.wav"
    escaped_link.symlink_to(outside_wav)
    cfg_data["target_wav_path"] = str(escaped_link)
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")

    with pytest.raises(ValueError, match="outside session directory"):
        CloningSession(session_dir)

    # 2. Oversized history.json (> 16 MiB) rejected before reading into memory
    cfg_data["target_wav_path"] = str((session_dir / "target_isolated.wav").resolve())
    cfg_path.write_text(json.dumps(cfg_data), encoding="utf-8")
    big_history = session_dir / "history.json"
    with big_history.open("wb") as fh:
        fh.truncate(16 * 1024 * 1024 + 1024)

    with pytest.raises(ValueError, match="too large"):
        CloningSession(session_dir)


def test_cloning_session_atomic_write_ignores_planted_tmp_symlink(tmp_path: Path) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_text("untouched", encoding="utf-8")

    target_file = tmp_path / "session.json"
    planted_tmp = tmp_path / ".session.json.tmp"
    planted_tmp.symlink_to(victim)

    CloningSession._atomic_write_text(target_file, '{"ok": true}')
    assert target_file.read_text(encoding="utf-8") == '{"ok": true}'
    assert victim.read_text(encoding="utf-8") == "untouched"

    # Also refuses if target itself is a symlink
    symlink_target = tmp_path / "sym_session.json"
    symlink_target.symlink_to(victim)
    with pytest.raises(ValueError, match="symlink"):
        CloningSession._atomic_write_text(symlink_target, '{"bad": true}')
    assert victim.read_text(encoding="utf-8") == "untouched"


def test_isolate_load_audio_and_separate_stems_subprocess_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os
    import subprocess
    import sys

    import kurzweil_control.cloning.isolate as isolate_mod

    # 1. Reject directory and FIFO (non-regular files)
    subdir = tmp_path / "not_a_file"
    subdir.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        isolate_mod.load_audio(subdir)

    fifo = tmp_path / "pipe.wav"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular file"):
        isolate_mod.load_audio(fifo)
    with pytest.raises(ValueError, match="regular file"):
        isolate_mod.separate_stems(fifo, tmp_path / "out", backend="none")

    # 2. Reject non-finite trim args and invalid target_sr
    wav = tmp_path / "ok.wav"
    sf.write(str(wav), _synth_vast_saw_lpf(sr=24000, duration_s=0.3), 24000, subtype="FLOAT")
    with pytest.raises(ValueError, match="start_s"):
        isolate_mod.load_audio(wav, start_s=float("nan"))
    with pytest.raises(ValueError, match="target_sr"):
        isolate_mod.load_audio(wav, target_sr=10_000_000)

    # 3. Verify ffmpeg invocation uses -nostdin, -protocol_whitelist file, file:<resolved>, DEVNULL, capture, timeout
    mp3_like = tmp_path / "concat:evil.mp3"
    mp3_like.write_bytes(b"not_a_wav_so_soundfile_fails")
    recorded_ffmpeg: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_run_ffmpeg(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_ffmpeg.append((list(cmd), dict(kwargs)))
        out_wav = Path(cmd[-1])
        sf.write(str(out_wav), _synth_vast_saw_lpf(sr=24000, duration_s=0.2), 24000, subtype="FLOAT")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(isolate_mod.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(isolate_mod.subprocess, "run", _fake_run_ffmpeg)

    audio, sr = isolate_mod.load_audio(mp3_like)
    assert sr == 24000 and audio.shape[1] == 2
    ff_cmd, ff_kw = recorded_ffmpeg[0]
    assert "-nostdin" in ff_cmd
    idx_wl = ff_cmd.index("-protocol_whitelist")
    assert ff_cmd[idx_wl + 1] == "file"
    idx_i = ff_cmd.index("-i")
    assert ff_cmd[idx_i + 1] == f"file:{mp3_like.resolve()}"
    assert ff_kw["stdin"] is subprocess.DEVNULL
    assert ff_kw["capture_output"] is True
    assert ff_kw["text"] is True
    assert ff_kw["timeout"] == 120

    # 4. Validate roformer_model rejects path separators and '..'
    for bad_model in ("../evil.ckpt", "sub/model.ckpt", "sub\\model.ckpt", "..", ""):
        with pytest.raises(ValueError, match="roformer_model"):
            isolate_mod.separate_stems(wav, tmp_path / "stems", backend="none", roformer_model=bad_model)

    # 5. Verify demucs invocation uses [sys.executable, "-m", "demucs", ..., "--", str(src)] with DEVNULL/capture/timeout
    dash_file = tmp_path / "--repo.wav"
    sf.write(str(dash_file), _synth_vast_saw_lpf(sr=24000, duration_s=0.2), 24000, subtype="FLOAT")
    recorded_demucs: list[tuple[list[str], dict[str, Any]]] = []

    def _fake_run_demucs(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        recorded_demucs.append((list(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(isolate_mod.subprocess, "run", _fake_run_demucs)
    import types

    monkeypatch.setitem(sys.modules, "demucs", types.ModuleType("demucs"))
    out_dir = tmp_path / "demucs_out"
    backend_used, _sel, _stems = isolate_mod.separate_stems(dash_file, out_dir, backend="htdemucs_6s")
    assert backend_used == "htdemucs_6s"
    dm_cmd, dm_kw = recorded_demucs[0]
    assert dm_cmd == [
        sys.executable,
        "-m",
        "demucs",
        "-n",
        "htdemucs_6s",
        "-o",
        str(out_dir.resolve()),
        "--",
        str(dash_file.resolve()),
    ]
    assert dm_kw["stdin"] is subprocess.DEVNULL
    assert dm_kw["capture_output"] is True
    assert dm_kw["text"] is True
    assert dm_kw["timeout"] == 600


# ---------------------------------------------------------------------------
# Fast Closed-Loop Performance, Auto-Slicing, Pruning & DX7 FM EP Tests
# ---------------------------------------------------------------------------


def test_single_event_auto_segmentation_from_long_progression(tmp_path: Path) -> None:
    """Long 8-second multi-chord progression is auto-sliced to one clean <=2.8s event."""
    sr = 24000
    notes = [261.63, 293.66, 329.63, 349.23]
    chunks = [
        _synth_vast_saw_lpf(sr=sr, f0=f, duration_s=2.0, release_start_s=1.2)
        for f in notes
    ]
    progression = np.concatenate(chunks, axis=0)
    src_wav = tmp_path / "prog_8s.wav"
    sf.write(str(src_wav), progression, sr, subtype="FLOAT")

    iso = prepare_target(
        src_wav,
        tmp_path / "target_out",
        separate_backend="none",
        target_sr=sr,
        auto_slice_event=True,
        max_probe_s=1.6,
        max_event_s=2.8,
    )
    assert iso.duration_s <= 2.85
    assert iso.event_window_s is not None
    assert iso.full_excerpt_wav_path is not None and Path(iso.full_excerpt_wav_path).is_file()

    sliced_audio, sliced_sr = sf.read(iso.isolated_wav_path, dtype="float32")
    prof = extract_timbre_profile(sliced_audio, sliced_sr, hold_s=iso.stimulus.duration_s)
    assert prof.adsr.attack_ms < 80.0
    rep = compare_audio(sliced_audio, sliced_audio, sliced_sr, hold_s=iso.stimulus.duration_s)
    assert rep.similarity_score > 90.0


def test_fast_loss_matches_compare_audio_and_is_faster() -> None:
    """PrecomputedTarget + compute_fast_loss matches compare_audio loss closely and skips pYIN/HPSS."""
    import time

    from kurzweil_control.cloning.metrics import compute_fast_loss, precompute_target

    sr = 48000
    target = _synth_vast_saw_lpf(sr=sr, cutoff_sustain_hz=2200.0, duration_s=1.4, release_start_s=0.9)
    cand = _synth_vast_saw_lpf(sr=sr, cutoff_sustain_hz=1500.0, duration_s=1.4, release_start_s=0.9)

    precomp = precompute_target(target, sr, hold_s=0.9)

    t0 = time.perf_counter()
    full_rep = compare_audio(target, cand, sr, align=True, hold_s=0.9)
    full_dt = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast_loss, fast_sim, _ = compute_fast_loss(precomp, cand, sr)
    fast_dt = time.perf_counter() - t0

    assert abs(fast_loss - full_rep.losses.composite_loss) < 0.05
    assert abs(fast_sim - full_rep.similarity_score) < 3.0
    assert fast_dt < full_dt


def test_optimizer_prunes_dead_knobs_and_stops_early() -> None:
    """Dead knobs (|delta_loss| < sensitivity_eps) are pruned and early stopping halts plateaus."""
    from kurzweil_control.cloning.optimizer import optimize_continuous_params

    specs = [
        ParameterSpec(name="active_a", min_val=0.0, max_val=100.0, initial=20.0, integer=True),
        ParameterSpec(name="dead_x", min_val=0.0, max_val=100.0, initial=50.0, integer=True),
        ParameterSpec(name="active_b", min_val=0.0, max_val=100.0, initial=80.0, integer=True),
        ParameterSpec(name="dead_y", min_val=0.0, max_val=100.0, initial=50.0, integer=True),
    ]

    def _obj(p: dict[str, float]) -> tuple[float, float]:
        # Only active_a (target=70) and active_b (target=30) affect loss
        loss = ((p["active_a"] - 70.0) / 50.0) ** 2 + ((p["active_b"] - 30.0) / 50.0) ** 2
        sim = float(100.0 * np.exp(-0.85 * loss))
        return loss, sim

    res = optimize_continuous_params(
        specs,
        _obj,
        method="adaptive_coordinate",
        max_trials=30,
        prune_dead_knobs=True,
        sensitivity_eps=0.005,
        patience=5,
    )
    assert "dead_x" in res.pruned_params
    assert "dead_y" in res.pruned_params
    assert "active_a" not in res.pruned_params
    assert "active_b" not in res.pruned_params
    assert res.best_loss < 0.08
    assert res.num_trials <= 30


def test_dx7_fm_ep_template_roundtrip_and_vced_checksum() -> None:
    """Parametric DX7 6-op FM EP builder emits valid 163B VCED SysEx that round-trips cleanly."""
    from kurzweil_control.cloning.fm_ep import build_fm_ep_vced
    from kurzweil_control.protocol.dx7_fm import VCED_TOTAL_SIZE, decode_dx7_syx

    syx = build_fm_ep_vced(
        {
            "fm_tine_level": 84,
            "fm_tine_decay": 52,
            "fm_body_level": 71,
            "fm_detune": 3,
            "fm_release": 58,
        },
        name="A LOBA EP",
        channel=8,
    )
    assert len(syx) == VCED_TOTAL_SIZE
    assert syx[0] == 0xF0 and syx[-1] == 0xF7
    assert syx[2] == 8  # MIDI channel
    voices = decode_dx7_syx(syx, verify_checksum=True)
    assert len(voices) == 1
    patch = voices[0]
    assert patch.algorithm == 5
    assert patch.name == "A LOBA EP"
    assert patch.operator(6).output_level == 84
    assert patch.operator(6).eg.rates[1] == 52
    assert patch.operator(4).output_level == 71
    assert patch.operator(3).detune == 10  # 7 + 3
    assert patch.operator(5).detune == 4   # 7 - 3
    assert patch.operator(1).eg.rates[3] == 58


