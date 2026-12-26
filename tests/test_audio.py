"""Offline unit tests for CoreAudio device resolution, L/R channel slicing, TCC/clipping guards, and alignment."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from kurzweil_control.audio import (
    AudioCaptureEngine,
    AudioDeviceInfo,
    AudioDeviceNotFoundError,
    AudioPermissionError,
    align_to_reference,
    check_tcc_all_zero,
    compute_level_stats,
    detect_onset,
    match_loudness,
    parse_input_channels,
    probe_inputs,
    resolve_device,
)


def _mock_studio_68c() -> AudioDeviceInfo:
    return AudioDeviceInfo(
        index=2,
        name="Studio 68c",
        uid="AppleUSBAudioEngine:PreSonus:Studio 68c:0132B592:1,2",
        hostapi="Core Audio",
        max_input_channels=6,
        max_output_channels=6,
        default_samplerate=48000.0,
        supported_samplerates=[44100, 48000, 96000],
        is_default_input=True,
        is_default_output=True,
        input_channel_labels={
            1: "Mic/Inst/Line 1",
            2: "Mic/Inst/Line 2",
            3: "Mic/Line 3",
            4: "Mic/Line 4",
            5: "S/PDIF In Left",
            6: "S/PDIF In Right",
        },
    )


class _FakeInputStream:
    """Deterministic multi-channel PortAudio InputStream mock feeding blocks to the callback."""

    def __init__(
        self,
        block_generator: Any,
        *,
        channels: int,
        samplerate: int,
        blocksize: int,
        callback: Any,
        **kwargs: Any,
    ) -> None:
        self.channels = channels
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.callback = callback
        self.kwargs = kwargs
        self._gen = block_generator
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_cursor = 0

    def __enter__(self) -> _FakeInputStream:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        dt = self.blocksize / float(self.samplerate)
        while not self._stop.is_set():
            block = self._gen(self._frame_cursor, self.blocksize, self.channels, self.samplerate)
            self._frame_cursor += self.blocksize
            self.callback(block.astype(np.float32), self.blocksize, None, None)
            time.sleep(min(dt, 0.005))


# ---------------------------------------------------------------------------
# Device resolution & channel parsing
# ---------------------------------------------------------------------------


def test_parse_input_channels_valid() -> None:
    assert parse_input_channels("3,4", max_channels=6) == (3, 4)
    assert parse_input_channels(" 1 , 2 ", max_channels=6) == (1, 2)
    assert parse_input_channels("3", max_channels=6) == (3,)
    assert parse_input_channels([5, 6], max_channels=6) == (5, 6)


@pytest.mark.parametrize(
    "bad_spec",
    ["", "0,1", "3,3", "1,2,3", "7,8", "foo,bar", "-1,2"],
)
def test_parse_input_channels_invalid(bad_spec: str) -> None:
    with pytest.raises(ValueError):
        parse_input_channels(bad_spec, max_channels=6)


def test_resolve_device_by_name_uid_substring_and_index() -> None:
    devs = [
        AudioDeviceInfo(index=0, name="MacBook Pro Microphone", max_input_channels=1),
        AudioDeviceInfo(index=1, name="BlackHole 2ch", uid="BlackHole2ch_UID", max_input_channels=2, max_output_channels=2),
        _mock_studio_68c(),
    ]
    assert resolve_device(None, devices=devs).name == "Studio 68c"
    assert resolve_device("Studio 68c", devices=devs).index == 2
    assert resolve_device("studio 68", devices=devs).index == 2
    assert resolve_device("BlackHole2ch_UID", devices=devs).name == "BlackHole 2ch"
    assert resolve_device(0, devices=devs).name == "MacBook Pro Microphone"

    with pytest.raises(AudioDeviceNotFoundError):
        resolve_device("Nonexistent Interface", devices=devs)
    with pytest.raises(AudioDeviceNotFoundError):
        resolve_device(99, devices=devs)


# ---------------------------------------------------------------------------
# Capture engine: L/R slicing, TCC all-zero guard, clipping & SNR guards
# ---------------------------------------------------------------------------


def test_capture_engine_slices_exact_lr_channels_and_saves_wav(tmp_path: Path) -> None:
    dev = _mock_studio_68c()
    opened_channels: list[int] = []

    def _gen(start: int, n: int, ch: int, sr: int) -> np.ndarray:
        t = (np.arange(start, start + n) / float(sr)).astype(np.float32)
        rng = np.random.default_rng(start)
        buf = rng.normal(0.0, 1e-4, size=(n, ch)).astype(np.float32)
        # Put distinct sine tones on 1-indexed channels 3 (idx 2: 440 Hz) and 4 (idx 3: 880 Hz)
        if ch > 2:
            buf[:, 2] += 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        if ch > 3:
            buf[:, 3] += 0.35 * np.sin(2.0 * np.pi * 880.0 * t)
        return buf

    def _factory(**kwargs: Any) -> _FakeInputStream:
        opened_channels.append(kwargs["channels"])
        return _FakeInputStream(_gen, **kwargs)

    engine = AudioCaptureEngine(
        device="Studio 68c",
        input_channels="3,4",
        sample_rate=24000,
        device_info=dev,
        stream_factory=_factory,
    )
    cap = engine.record_duration(duration_s=0.12)

    assert opened_channels == [4]  # max(3, 4) opened without CoreAudio channel_map
    assert cap.input_channels == (3, 4)
    assert cap.num_channels == 2
    assert not cap.clipping

    # Verify left channel is 440 Hz and right channel is 880 Hz
    freqs = np.fft.rfftfreq(cap.num_frames, d=1.0 / cap.sample_rate)
    l_peak = freqs[int(np.argmax(np.abs(np.fft.rfft(cap.samples[:, 0]))))]
    r_peak = freqs[int(np.argmax(np.abs(np.fft.rfft(cap.samples[:, 1]))))]
    assert abs(l_peak - 440.0) < 25.0
    assert abs(r_peak - 880.0) < 25.0

    wav_path = cap.save_wav(tmp_path / "captured.wav")
    loaded, loaded_sr = sf.read(str(wav_path), dtype="float32")
    assert loaded_sr == 24000
    assert loaded.shape == cap.samples.shape


def test_tcc_all_zero_guard_raises_audio_permission_error() -> None:
    zeros = np.zeros((4096, 2), dtype=np.float32)
    with pytest.raises(AudioPermissionError, match="Privacy & Security -> Microphone"):
        check_tcc_all_zero(zeros, "Studio 68c")

    dev = _mock_studio_68c()

    def _zero_gen(start: int, n: int, ch: int, sr: int) -> np.ndarray:
        del start, sr
        return np.zeros((n, ch), dtype=np.float32)

    engine = AudioCaptureEngine(
        device="Studio 68c",
        input_channels=(3, 4),
        sample_rate=24000,
        device_info=dev,
        stream_factory=lambda **kw: _FakeInputStream(_zero_gen, **kw),
    )
    with pytest.raises(AudioPermissionError):
        engine.record_duration(0.06)


def test_clipping_and_low_snr_guards() -> None:
    sr = 24000
    t = np.arange(sr // 2) / float(sr)
    pre = np.random.default_rng(0).normal(0.0, 1e-4, size=(2400, 2)).astype(np.float32)
    clipped_tone = np.column_stack([0.99 * np.sin(2 * np.pi * 220 * t)] * 2).astype(np.float32)
    stats_clip = compute_level_stats(np.concatenate([pre, clipped_tone], axis=0), pre_roll_frames=2400)
    assert stats_clip["clipping"] is True
    assert stats_clip["low_snr"] is False
    assert any("clipped" in w.lower() for w in stats_clip["warnings"])

    quiet = np.random.default_rng(1).normal(0.0, 1e-3, size=(12000, 2)).astype(np.float32)
    stats_snr = compute_level_stats(quiet, pre_roll_frames=2400)
    assert stats_snr["clipping"] is False
    assert stats_snr["low_snr"] is True
    assert any("signal-to-noise" in w.lower() for w in stats_snr["warnings"])


def test_record_with_midi_adaptive_tail_stop() -> None:
    dev = _mock_studio_68c()
    midi_fired = threading.Event()
    note_off_time = [float("inf")]

    def _gen(start: int, n: int, ch: int, sr: int) -> np.ndarray:
        rng = np.random.default_rng(start)
        buf = rng.normal(0.0, 1e-4, size=(n, ch)).astype(np.float32)
        now = time.monotonic()
        if midi_fired.is_set() and now < note_off_time[0]:
            t = (np.arange(start, start + n) / float(sr)).astype(np.float32)
            tone = 0.25 * np.sin(2.0 * np.pi * 261.63 * t)
            buf[:, 2] += tone
            buf[:, 3] += tone
        return buf

    def _trigger() -> None:
        midi_fired.set()
        note_off_time[0] = time.monotonic() + 0.08
        time.sleep(0.08)

    engine = AudioCaptureEngine(
        device="Studio 68c",
        input_channels=(3, 4),
        sample_rate=24000,
        device_info=dev,
        stream_factory=lambda **kw: _FakeInputStream(_gen, **kw),
    )
    t0 = time.monotonic()
    cap = engine.record_with_midi(
        _trigger,
        hold_s=0.08,
        pre_roll_s=0.06,
        max_tail_s=2.0,
        min_tail_s=0.08,
        silence_hold_s=0.06,
    )
    elapsed = time.monotonic() - t0
    # Adaptive stop should exit well before max_tail_s (2.0s)
    assert elapsed < 1.0
    assert cap.snr_db > 20.0
    assert not cap.clipping
    assert cap.midi_trigger_offset_s > 0.0


def test_probe_inputs_auto_detects_active_stereo_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = _mock_studio_68c()
    monkeypatch.setattr("kurzweil_control.audio.devices.resolve_device", lambda *a, **k: dev)

    note_active = threading.Event()

    class _FakeMidiPlayer:
        def play_note(self, **kwargs: Any) -> None:
            del kwargs
            note_active.set()
            time.sleep(0.08)
            note_active.clear()

    def _gen(start: int, n: int, ch: int, sr: int) -> np.ndarray:
        rng = np.random.default_rng(start)
        buf = rng.normal(0.0, 2e-4, size=(n, ch)).astype(np.float32)
        if note_active.is_set():
            t = (np.arange(start, start + n) / float(sr)).astype(np.float32)
            buf[:, 2] += 0.30 * np.sin(2 * np.pi * 261.63 * t)
            buf[:, 3] += 0.28 * np.sin(2 * np.pi * 261.63 * t)
        return buf

    result = probe_inputs(
        device="Studio 68c",
        midi_player=_FakeMidiPlayer(),
        duration_s=0.08,
        pre_roll_s=0.08,
        post_roll_s=0.06,
        sample_rate=24000,
        stream_factory=lambda **kw: _FakeInputStream(_gen, **kw),
    )
    assert result.recommended_channels == (3, 4)
    ch3 = next(c for c in result.channels if c.channel == 3)
    ch1 = next(c for c in result.channels if c.channel == 1)
    assert ch3.active is True
    assert ch3.label == "Mic/Line 3"
    assert ch1.active is False


# ---------------------------------------------------------------------------
# Onset detection & latency-shifted alignment
# ---------------------------------------------------------------------------


def test_detect_onset_and_align_recovers_latency_and_gain() -> None:
    sr = 48000
    dur = 0.6
    n = int(sr * dur)
    t = np.arange(n) / float(sr)

    # Create target starting at 25 ms with clean exponential decay
    target_start = int(0.025 * sr)
    env = np.zeros(n, dtype=np.float32)
    active_t = np.arange(n - target_start) / float(sr)
    env[target_start:] = (1.0 - np.exp(-active_t / 0.005)) * np.exp(-active_t / 0.22)
    wave = (env * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    target = np.column_stack([wave, wave])

    # Candidate delayed by +18 ms relative to target and attenuated by -6 dB
    delay_samples = int(0.018 * sr)
    gain_lin = 10.0 ** (-6.0 / 20.0)
    candidate = np.zeros((n + delay_samples, 2), dtype=np.float32)
    candidate[delay_samples : delay_samples + n] = target * gain_lin

    onset_t = detect_onset(target, sr)
    onset_c = detect_onset(candidate, sr)
    assert abs(onset_t.onset_time_s - 0.025) < 0.005
    assert abs((onset_c.onset_time_s - onset_t.onset_time_s) - 0.018) < 0.004

    aligned = align_to_reference(target, candidate, sr, max_lag_ms=30.0, normalize_loudness=True)
    assert abs(aligned.lag_ms - 18.0) < 2.0
    assert abs(aligned.gain_db - 6.0) < 0.5
    assert aligned.correlation > 0.98
    assert aligned.target.shape == aligned.candidate.shape

    scaled, g_db = match_loudness(target, target * 0.25, sr=sr, mode="lufs_approx")
    assert abs(g_db - 12.04) < 0.3
    assert np.allclose(scaled, target, atol=0.05)


# ---------------------------------------------------------------------------
# Edge-case guards: bool/float channels, trigger exception cleanup, short/silent/mono alignment
# ---------------------------------------------------------------------------


def test_bool_and_float_channel_and_device_rejected() -> None:
    devs = [_mock_studio_68c()]
    with pytest.raises(ValueError, match="boolean"):
        resolve_device(True, devices=devs)
    with pytest.raises(ValueError):
        parse_input_channels([True, 2], max_channels=6)
    with pytest.raises(ValueError):
        parse_input_channels([1.7, 2.3], max_channels=6)  # type: ignore[list-item]


def test_record_with_midi_closes_stream_cleanly_on_trigger_exception() -> None:
    dev = _mock_studio_68c()
    closed = threading.Event()

    class _TrackingStream(_FakeInputStream):
        def __exit__(self, *exc: Any) -> None:
            super().__exit__(*exc)
            closed.set()

    def _gen(start: int, n: int, ch: int, sr: int) -> np.ndarray:
        del start, sr
        return np.full((n, ch), 1e-3, dtype=np.float32)

    def _boom() -> None:
        raise RuntimeError("MIDI TX failed")

    engine = AudioCaptureEngine(
        device="Studio 68c",
        input_channels=(3, 4),
        sample_rate=24000,
        device_info=dev,
        stream_factory=lambda **kw: _TrackingStream(_gen, **kw),
    )
    with pytest.raises(RuntimeError, match="MIDI TX failed"):
        engine.record_with_midi(_boom, hold_s=0.1, pre_roll_s=0.03)
    assert closed.is_set()


@pytest.mark.parametrize("length", [0, 50, 1000])
def test_align_handles_empty_short_silent_and_mono_at_48khz(length: int) -> None:
    sr = 48000
    t = np.arange(length, dtype=np.float32) / float(sr)
    mono_tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    silent = np.zeros((length, 2), dtype=np.float32)

    for a, b in [(mono_tone, mono_tone), (silent, silent), (mono_tone, silent)]:
        onset = detect_onset(a, sr)
        assert np.isfinite(onset.onset_time_s)
        res = align_to_reference(a, b, sr, max_lag_ms=30.0)
        assert np.isfinite(res.lag_ms)
        assert np.isfinite(res.gain_db)
        assert np.isfinite(res.correlation)
        assert not np.any(np.isnan(res.candidate))
        assert not np.any(np.isinf(res.candidate))

