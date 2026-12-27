"""Closed-loop Hardware-in-the-Loop (HIL) tone-cloning session manager and 4-phase workflow helpers."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field

from kurzweil_control.audio.align import ensure_stereo
from kurzweil_control.cloning.features import TimbreProfile, extract_timbre_profile
from kurzweil_control.cloning.isolate import (
    MidiProbeStimulus,
    extract_midi_stimulus,
    load_audio,
    midi_to_note_name,
    prepare_target,
)
from kurzweil_control.cloning.metrics import (
    ComparisonReport,
    PrecomputedTarget,
    compute_fast_loss,
    precompute_target,
)
from kurzweil_control.cloning.optimizer import (
    OptimizationResult,
    ParameterSpec,
    optimize_continuous_params,
)
from kurzweil_control.cloning.visualize import (
    IterationArtifacts,
    generate_iteration_artifacts,
)

MAX_SESSION_JSON_BYTES = 16 * 1024 * 1024  # 16 MiB


class SessionConfig(BaseModel):
    """Persistent configuration and metadata for a tone-cloning session."""

    session_id: str
    created_at: str
    target_wav_path: str
    sample_rate: int
    audio_device: str = "Studio 68c"
    input_channels: tuple[int, ...] = (3, 4)
    scratch_slot: int | None = None
    stimulus: MidiProbeStimulus
    notes: str = ""


class IterationRecord(BaseModel):
    """Recorded state and scores for one closed-loop iteration (enables rollback)."""

    iteration: int
    timestamp: str
    phase: Literal["audition", "coarse", "optimize", "verify", "manual"] = "manual"
    label: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    similarity_score: float
    composite_loss: float
    diagnostics: list[str] = Field(default_factory=list)
    artifacts: IterationArtifacts


class FactoryAuditionCandidate(BaseModel):
    """One factory/preset program evaluated during Phase A batch auditioning."""

    program_id: int
    name: str
    similarity_score: float
    composite_loss: float
    iteration: int
    pc4_wav: str


class FactoryAuditionResult(BaseModel):
    """Ranked outcome of Phase A factory program batch audition."""

    ranked: list[FactoryAuditionCandidate]
    best_program_id: int | None = None
    best_similarity_score: float = 0.0


class VerificationCell(BaseModel):
    """Result of playing/recording one (note, velocity) point during Phase D sweep."""

    midi_note: int
    note_name: str
    velocity: int
    peak_dbfs: float
    rms_dbfs: float
    centroid_hz: float
    attack_ms: float
    wav_path: str


class VerificationSweepResult(BaseModel):
    """Multi-register and multi-velocity consistency verification summary."""

    cells: list[VerificationCell]
    velocity_brightness_monotonic: bool
    warnings: list[str] = Field(default_factory=list)


class AutoCloneResult(BaseModel):
    """End-to-end outcome of a unified one-shot closed-loop cloning run."""

    session_dir: str
    audition: FactoryAuditionResult | None = None
    optimization: OptimizationResult | None = None
    verification: VerificationSweepResult | None = None
    best_program_id: int | None = None
    best_source: Literal["program", "dx7_fm_ep"] = "program"
    best_params: dict[str, Any] = Field(default_factory=dict)
    best_similarity_score: float = 0.0
    best_loss: float = 0.0
    best_artifacts: IterationArtifacts | None = None
    elapsed_s: float = 0.0


class CloningSession:
    """Disk-backed state manager for closed-loop Kurzweil PC4 tone cloning."""

    def __init__(self, session_dir: str | Path) -> None:
        self.root = Path(session_dir)
        self.iterations_dir = self.root / "iterations"
        self.config_path = self.root / "session.json"
        self.history_path = self.root / "history.json"
        self.target_profile_path = self.root / "target_profile.json"

        self.config: SessionConfig
        self.target_profile: TimbreProfile
        self.history: list[IterationRecord] = []
        self._target_audio: np.ndarray | None = None
        self._precomputed_target: PrecomputedTarget | None = None

        if self.config_path.exists():
            self._load()

    @classmethod
    def create(
        cls,
        session_dir: str | Path,
        source_audio_path: str | Path,
        *,
        start_s: float | None = None,
        end_s: float | None = None,
        separate_backend: Literal["auto", "roformer", "htdemucs_6s", "none"] = "none",
        target_instrument: str = "synth",
        sample_rate: int = 48000,
        audio_device: str = "Studio 68c",
        input_channels: tuple[int, ...] = (3, 4),
        scratch_slot: int | None = None,
        notes: str = "",
        auto_slice_event: bool = True,
        max_probe_s: float = 1.8,
        max_event_s: float = 2.8,
    ) -> CloningSession:
        """Create and initialize a new cloning session from a song file or clean audio sample."""
        root = Path(session_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "iterations").mkdir(parents=True, exist_ok=True)

        iso = prepare_target(
            source_audio_path,
            root / "target",
            start_s=start_s,
            end_s=end_s,
            separate_backend=separate_backend,
            target_instrument=target_instrument,
            target_sr=sample_rate,
            auto_slice_event=auto_slice_event,
            max_probe_s=max_probe_s,
            max_event_s=max_event_s,
        )
        target_audio, sr = load_audio(iso.isolated_wav_path, target_sr=sample_rate)
        target_profile = extract_timbre_profile(target_audio, sr, hold_s=iso.stimulus.duration_s)

        cfg = SessionConfig(
            session_id=root.name,
            created_at=datetime.now(UTC).isoformat(),
            target_wav_path=iso.isolated_wav_path,
            sample_rate=sr,
            audio_device=audio_device,
            input_channels=input_channels,
            scratch_slot=scratch_slot,
            stimulus=iso.stimulus,
            notes=notes,
        )

        session = cls.__new__(cls)
        session.root = root
        session.iterations_dir = root / "iterations"
        session.config_path = root / "session.json"
        session.history_path = root / "history.json"
        session.target_profile_path = root / "target_profile.json"
        session.config = cfg
        session.target_profile = target_profile
        session.history = []
        session._target_audio = target_audio
        session._precomputed_target = None
        session._save()
        return session

    @classmethod
    def from_array(
        cls,
        session_dir: str | Path,
        target_audio: np.ndarray,
        sample_rate: int,
        *,
        audio_device: str = "Studio 68c",
        input_channels: tuple[int, ...] = (3, 4),
        scratch_slot: int | None = None,
        stimulus: MidiProbeStimulus | None = None,
    ) -> CloningSession:
        """Create a cloning session directly from an in-memory NumPy audio array."""
        root = Path(session_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / "iterations").mkdir(parents=True, exist_ok=True)
        stereo = ensure_stereo(target_audio)
        target_wav = root / "target_isolated.wav"
        sf.write(str(target_wav), stereo, sample_rate, subtype="FLOAT")

        stim = stimulus or extract_midi_stimulus(stereo, sample_rate)
        profile = extract_timbre_profile(stereo, sample_rate, hold_s=stim.duration_s)
        cfg = SessionConfig(
            session_id=root.name,
            created_at=datetime.now(UTC).isoformat(),
            target_wav_path=str(target_wav.resolve()),
            sample_rate=sample_rate,
            audio_device=audio_device,
            input_channels=input_channels,
            scratch_slot=scratch_slot,
            stimulus=stim,
        )

        session = cls.__new__(cls)
        session.root = root
        session.iterations_dir = root / "iterations"
        session.config_path = root / "session.json"
        session.history_path = root / "history.json"
        session.target_profile_path = root / "target_profile.json"
        session.config = cfg
        session.target_profile = profile
        session.history = []
        session._target_audio = stereo
        session._precomputed_target = None
        session._save()
        return session

    def _validate_session_target_path(self) -> Path:
        root_resolved = self.root.resolve()
        target_resolved = Path(self.config.target_wav_path).expanduser().resolve()
        if not target_resolved.is_relative_to(root_resolved):
            raise ValueError(
                f"Refusing to access target_wav_path {self.config.target_wav_path!r}: "
                f"resolves outside session directory {root_resolved}"
            )
        return target_resolved

    def _read_bounded_json_text(self, path: Path) -> str:
        root_resolved = self.root.resolve()
        resolved = path.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(
                f"Refusing to read session file outside session directory: {path}"
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"Session file not found: {path}")
        size = resolved.stat().st_size
        if size > MAX_SESSION_JSON_BYTES:
            raise ValueError(
                f"Session file {path.name} is too large ({size} bytes; max {MAX_SESSION_JSON_BYTES} bytes)."
            )
        return resolved.read_text(encoding="utf-8")

    def _load(self) -> None:
        self.config = SessionConfig.model_validate_json(
            self._read_bounded_json_text(self.config_path)
        )
        self._validate_session_target_path()
        self.target_profile = TimbreProfile.model_validate_json(
            self._read_bounded_json_text(self.target_profile_path)
        )
        if self.history_path.exists():
            raw = json.loads(self._read_bounded_json_text(self.history_path))
            self.history = [IterationRecord.model_validate(item) for item in raw]
        else:
            self.history = []

    @staticmethod
    def _atomic_write_text(path: Path, content: str) -> None:
        if path.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

    def _save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.iterations_dir.mkdir(parents=True, exist_ok=True)
        self._atomic_write_text(self.config_path, self.config.model_dump_json(indent=2))
        self._atomic_write_text(
            self.target_profile_path,
            self.target_profile.model_dump_json(indent=2),
        )
        self._atomic_write_text(
            self.history_path,
            json.dumps([h.model_dump() for h in self.history], indent=2),
        )

    @property
    def target_audio(self) -> np.ndarray:
        if self._target_audio is None:
            target_path = self._validate_session_target_path()
            audio, _ = load_audio(target_path, target_sr=self.config.sample_rate)
            self._target_audio = audio
        return self._target_audio

    @property
    def precomputed_target(self) -> PrecomputedTarget:
        """Lazily cached target STFTs, Log-Mel, MFCC, and TimbreProfile for fast trial scoring."""
        if self._precomputed_target is None:
            self._precomputed_target = precompute_target(
                self.target_audio,
                self.config.sample_rate,
                hold_s=self.config.stimulus.duration_s,
                include_full_profile=True,
            )
        return self._precomputed_target

    @property
    def next_iteration_number(self) -> int:
        return (self.history[-1].iteration + 1) if self.history else 1

    def best_iteration(self) -> IterationRecord | None:
        """Return the highest-similarity iteration checkpoint recorded so far."""
        if not self.history:
            return None
        return max(self.history, key=lambda r: r.similarity_score)

    def get_checkpoint(self, iteration: int) -> IterationRecord:
        """Retrieve a specific iteration record for inspection or parameter rollback."""
        for rec in self.history:
            if rec.iteration == iteration:
                return rec
        raise KeyError(f"Iteration {iteration} not found in session {self.config.session_id!r}.")

    def evaluate_candidate(
        self,
        candidate_audio: np.ndarray,
        sample_rate: int | None = None,
        *,
        params: dict[str, Any] | None = None,
        phase: Literal["audition", "coarse", "optimize", "verify", "manual"] = "coarse",
        label: str = "",
        max_lag_ms: float = 30.0,
    ) -> tuple[IterationRecord, ComparisonReport]:
        """Score a newly captured PC4 audio buffer, generate multimodal artifacts, and persist checkpoint."""
        sr = sample_rate or self.config.sample_rate
        if sr != self.config.sample_rate:
            from kurzweil_control.cloning.isolate import resample_audio

            candidate_audio = resample_audio(candidate_audio, sr, self.config.sample_rate)
            sr = self.config.sample_rate

        iter_num = self.next_iteration_number
        artifacts, report = generate_iteration_artifacts(
            self.target_audio,
            candidate_audio,
            sr,
            self.iterations_dir,
            iter_num,
            precomputed_target=self.precomputed_target,
            hold_s=self.config.stimulus.duration_s,
            max_lag_ms=max_lag_ms,
        )
        record = IterationRecord(
            iteration=iter_num,
            timestamp=datetime.now(UTC).isoformat(),
            phase=phase,
            label=label,
            params=dict(params or {}),
            similarity_score=report.similarity_score,
            composite_loss=report.losses.composite_loss,
            diagnostics=list(report.diagnostics),
            artifacts=artifacts,
        )
        self.history.append(record)
        self._save()
        return record, report

    # --- Phase A: Fast Factory Batch Audition ---
    def audition_factory_programs(
        self,
        candidates: Sequence[tuple[int, str]],
        select_and_record_fn: Callable[[int, MidiProbeStimulus], np.ndarray],
        *,
        generate_all_artifacts: bool = False,
    ) -> FactoryAuditionResult:
        """Batch-audition candidate PC4 Programs and rank them by objective similarity.

        When `generate_all_artifacts=False` (default, ~10x faster), scores all candidates using
        `compute_fast_loss()` (<80 ms each) and generates full PNG/A-B WAV artifacts only for the
        winning #1 candidate.
        """
        results: list[FactoryAuditionCandidate] = []
        best_audio: np.ndarray | None = None
        best_meta: tuple[int, str] | None = None
        best_sim = -1.0

        for prog_id, prog_name in candidates:
            audio = select_and_record_fn(prog_id, self.config.stimulus)
            if generate_all_artifacts:
                rec, _ = self.evaluate_candidate(
                    audio,
                    self.config.sample_rate,
                    params={"program_id": prog_id, "program_name": prog_name},
                    phase="audition",
                    label=f"factory_{prog_id}_{prog_name}",
                )
                results.append(
                    FactoryAuditionCandidate(
                        program_id=prog_id,
                        name=prog_name,
                        similarity_score=rec.similarity_score,
                        composite_loss=rec.composite_loss,
                        iteration=rec.iteration,
                        pc4_wav=rec.artifacts.pc4_wav,
                    )
                )
            else:
                loss, sim, _ = compute_fast_loss(
                    self.precomputed_target,
                    audio,
                    self.config.sample_rate,
                )
                if sim > best_sim:
                    best_sim = sim
                    best_audio = audio
                    best_meta = (prog_id, prog_name)
                results.append(
                    FactoryAuditionCandidate(
                        program_id=prog_id,
                        name=prog_name,
                        similarity_score=sim,
                        composite_loss=loss,
                        iteration=0,
                        pc4_wav="",
                    )
                )

        if not generate_all_artifacts and best_audio is not None and best_meta is not None:
            win_id, win_name = best_meta
            rec, _ = self.evaluate_candidate(
                best_audio,
                self.config.sample_rate,
                params={"program_id": win_id, "program_name": win_name},
                phase="audition",
                label=f"factory_{win_id}_{win_name}",
            )
            for item in results:
                if item.program_id == win_id:
                    item.iteration = rec.iteration
                    item.pc4_wav = rec.artifacts.pc4_wav
                    item.similarity_score = rec.similarity_score
                    item.composite_loss = rec.composite_loss
                    break

        ranked = sorted(results, key=lambda c: c.similarity_score, reverse=True)
        return FactoryAuditionResult(
            ranked=ranked,
            best_program_id=ranked[0].program_id if ranked else None,
            best_similarity_score=ranked[0].similarity_score if ranked else 0.0,
        )

    # --- Phase B: Single Closed-Loop Step ---
    def run_single_iteration(
        self,
        params: dict[str, Any],
        apply_and_record_fn: Callable[[dict[str, Any], MidiProbeStimulus], np.ndarray],
        *,
        label: str = "",
    ) -> tuple[IterationRecord, ComparisonReport]:
        """Apply parameter edits on PC4, capture audio, and generate full multimodal comparison."""
        audio = apply_and_record_fn(params, self.config.stimulus)
        return self.evaluate_candidate(
            audio,
            self.config.sample_rate,
            params=params,
            phase="coarse",
            label=label,
        )

    # --- Phase C: Continuous Parameter Optimization ---
    def optimize_parameters(
        self,
        param_specs: Sequence[ParameterSpec],
        apply_and_record_fn: Callable[[dict[str, float], MidiProbeStimulus], np.ndarray],
        *,
        method: Literal["auto", "powell", "nelder_mead", "coordinate", "adaptive_coordinate", "optuna"] = "auto",
        max_trials: int = 20,
        save_every_trial_artifacts: bool = False,
        prune_dead_knobs: bool = True,
        sensitivity_eps: float = 0.005,
        patience: int = 6,
        min_delta: float = 0.003,
    ) -> OptimizationResult:
        """Run automated derivative-free refinement over continuous knobs and archive the best result."""
        best_audio: list[np.ndarray] = []
        best_loss_ref = [float("inf")]
        best_params_ref: list[dict[str, float]] = [{}]
        precomp = self.precomputed_target

        def _eval(pdict: dict[str, float]) -> tuple[float, float]:
            audio = apply_and_record_fn(pdict, self.config.stimulus)
            if save_every_trial_artifacts:
                rec, rep = self.evaluate_candidate(
                    audio,
                    self.config.sample_rate,
                    params=pdict,
                    phase="optimize",
                    label=f"opt_{method}",
                )
                loss = rep.losses.composite_loss
                sim = rec.similarity_score
            else:
                loss, sim, _ = compute_fast_loss(
                    precomp,
                    audio,
                    self.config.sample_rate,
                )

            if loss < best_loss_ref[0]:
                best_loss_ref[0] = loss
                best_audio[:] = [audio]
                best_params_ref[0] = dict(pdict)
            return loss, sim

        opt_res = optimize_continuous_params(
            param_specs,
            _eval,
            method=method,
            max_trials=max_trials,
            prune_dead_knobs=prune_dead_knobs,
            sensitivity_eps=sensitivity_eps,
            patience=patience,
            min_delta=min_delta,
        )

        # Always save full multimodal artifacts for the winning optimized parameters
        if not save_every_trial_artifacts and best_audio:
            self.evaluate_candidate(
                best_audio[0],
                self.config.sample_rate,
                params=best_params_ref[0],
                phase="optimize",
                label=f"opt_best_{opt_res.method}",
            )

        return opt_res

    # --- Phase D: Multi-Register & Multi-Velocity Verification Sweep ---
    def verify_register_velocity(
        self,
        play_and_record_fn: Callable[[int, int, float], np.ndarray],
        *,
        notes: Sequence[int] = (48, 60, 72),
        velocities: Sequence[int] = (55, 110),
        duration_s: float = 0.8,
    ) -> VerificationSweepResult:
        """Play & record across registers (C3/C4/C5) and velocities (55/110) to validate tracking."""
        verify_dir = self.root / "verification"
        verify_dir.mkdir(parents=True, exist_ok=True)
        cells: list[VerificationCell] = []
        warnings: list[str] = []

        for note in notes:
            n_name = midi_to_note_name(note)
            for vel in velocities:
                audio = ensure_stereo(play_and_record_fn(int(note), int(vel), float(duration_s)))
                wav_path = verify_dir / f"verify_{n_name}_vel{vel}.wav"
                sf.write(str(wav_path), audio, self.config.sample_rate, subtype="FLOAT")
                prof = extract_timbre_profile(audio, self.config.sample_rate, hold_s=duration_s)
                cells.append(
                    VerificationCell(
                        midi_note=int(note),
                        note_name=n_name,
                        velocity=int(vel),
                        peak_dbfs=prof.adsr.peak_dbfs,
                        rms_dbfs=prof.adsr.rms_dbfs,
                        centroid_hz=prof.spectral.centroid_hz_mean,
                        attack_ms=prof.adsr.attack_ms,
                        wav_path=str(wav_path.resolve()),
                    )
                )

        # Check that higher velocity doesn't unexpectedly produce darker/quieter tone
        monotonic = True
        if len(velocities) >= 2:
            lo_v, hi_v = min(velocities), max(velocities)
            for note in notes:
                lo_cell = next((c for c in cells if c.midi_note == note and c.velocity == lo_v), None)
                hi_cell = next((c for c in cells if c.midi_note == note and c.velocity == hi_v), None)
                if lo_cell and hi_cell and hi_cell.rms_dbfs < lo_cell.rms_dbfs - 1.5:
                    monotonic = False
                    warnings.append(
                        f"{lo_cell.note_name}: velocity {hi_v} ({hi_cell.rms_dbfs:.1f} dBFS) "
                        f"is quieter than velocity {lo_v} ({lo_cell.rms_dbfs:.1f} dBFS)."
                    )

        return VerificationSweepResult(
            cells=cells,
            velocity_brightness_monotonic=monotonic,
            warnings=warnings,
        )
