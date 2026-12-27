"""Derivative-free continuous parameter optimizer (Powell / Nelder-Mead / Coordinate / Optuna TPE)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy import optimize


class ParameterSpec(BaseModel):
    """Definition and bounds of one tunable synthesizer parameter."""

    name: str
    min_val: float
    max_val: float
    initial: float
    step: float | None = None
    integer: bool = False

    @model_validator(mode="after")
    def _validate_bounds(self) -> ParameterSpec:
        if self.min_val > self.max_val:
            raise ValueError(
                f"Parameter {self.name!r}: min_val ({self.min_val}) must be <= max_val ({self.max_val})."
            )
        if self.step is not None and self.step <= 0:
            raise ValueError(f"Parameter {self.name!r}: step ({self.step}) must be positive.")
        return self

    def clamp(self, val: float) -> float:
        clamped = float(np.clip(val, self.min_val, self.max_val))
        return float(round(clamped)) if self.integer else round(clamped, 4)


class OptimizationTrial(BaseModel):
    """Record of one hardware or simulation probe evaluated during optimization."""

    trial_number: int
    params: dict[str, float]
    loss: float
    similarity_score: float


class OptimizationResult(BaseModel):
    """Summary of a continuous parameter optimization run."""

    method: str
    num_trials: int
    best_params: dict[str, float]
    best_loss: float
    best_similarity_score: float
    trials: list[OptimizationTrial] = Field(default_factory=list)
    pruned_params: list[str] = Field(default_factory=list)
    stopped_early: bool = False


def optimize_continuous_params(
    param_specs: Sequence[ParameterSpec],
    evaluate_fn: Callable[[dict[str, float]], tuple[float, float]],
    *,
    method: Literal["auto", "powell", "nelder_mead", "coordinate", "adaptive_coordinate", "optuna"] = "auto",
    max_trials: int = 25,
    seed: int = 42,
    prune_dead_knobs: bool = True,
    sensitivity_eps: float = 0.005,
    patience: int = 6,
    min_delta: float = 0.003,
) -> OptimizationResult:
    """Optimize 1..N continuous synthesizer knobs against live hardware audio loss.

    Features:
      - Automatic dead-knob sensitivity pruning (`prune_dead_knobs=True`): skips knobs whose
        perturbation produces `|Δloss| < sensitivity_eps` (common on unmapped MIDI CCs).
      - Early stopping (`patience`, `min_delta`): stops once objective plateaus.
      - Integer-aware `adaptive_coordinate` pattern search (step halving ordered by impact)
        and multivariate Optuna TPE (`method="auto"` picks Optuna if installed, else adaptive_coordinate).

    `evaluate_fn(params_dict)` must apply the parameters, capture/compare audio, and return
    `(composite_loss, similarity_score)`.
    """
    specs = list(param_specs)
    if not specs:
        raise ValueError("param_specs must contain at least one parameter.")
    if max_trials < 1:
        raise ValueError(f"max_trials must be >= 1, got {max_trials}")

    trials: list[OptimizationTrial] = []
    cache: dict[tuple[float, ...], tuple[float, float]] = {}
    pruned_params: list[str] = []
    best_seen_loss = float("inf")
    stale_count = 0
    stopped_early = False

    def _vec_to_dict(vec: Sequence[float] | np.ndarray, active_specs: Sequence[ParameterSpec], fixed: dict[str, float]) -> dict[str, float]:
        out = dict(fixed)
        for spec, v in zip(active_specs, vec, strict=True):
            out[spec.name] = spec.clamp(float(v))
        return out

    def _full_key(pdict: dict[str, float]) -> tuple[float, ...]:
        return tuple(pdict[s.name] for s in specs)

    def _eval_dict(pdict: dict[str, float], *, count_patience: bool = True) -> float:
        nonlocal best_seen_loss, stale_count, stopped_early
        key = _full_key(pdict)
        if key in cache:
            return cache[key][0]
        if len(trials) >= max_trials or stopped_early:
            return best_seen_loss if trials else 1e6
        loss, sim = evaluate_fn(dict(pdict))
        loss_f = float(loss)
        sim_f = float(sim)
        cache[key] = (loss_f, sim_f)
        trials.append(
            OptimizationTrial(
                trial_number=len(trials) + 1,
                params=dict(pdict),
                loss=round(loss_f, 5),
                similarity_score=round(sim_f, 2),
            )
        )
        if loss_f < best_seen_loss - min_delta:
            best_seen_loss = loss_f
            stale_count = 0
        else:
            if loss_f < best_seen_loss:
                best_seen_loss = loss_f
            if count_patience and patience > 0:
                stale_count += 1
                if stale_count >= patience:
                    stopped_early = True
        return loss_f

    # Always evaluate starting point first
    base_params = {s.name: s.clamp(s.initial) for s in specs}
    base_loss = _eval_dict(base_params, count_patience=False)

    # Optional 1-pass sensitivity screen to prune dead/unmapped knobs & rank active ones by impact
    active_specs: list[ParameterSpec] = list(specs)
    fixed_params: dict[str, float] = dict(base_params)
    impact_scores: dict[str, float] = {s.name: 0.0 for s in specs}

    if prune_dead_knobs and len(specs) > 1 and max_trials >= len(specs) + 3:
        best_so_far_params = dict(base_params)
        best_so_far_loss = base_loss
        kept: list[ParameterSpec] = []
        for s in specs:
            if len(trials) >= max_trials:
                kept.append(s)
                continue
            span = s.max_val - s.min_val
            if span <= 0:
                pruned_params.append(s.name)
                continue
            delta = max(s.step or 0.0, 0.25 * span)
            cand_val = s.clamp(base_params[s.name] + delta)
            if cand_val == base_params[s.name]:
                cand_val = s.clamp(base_params[s.name] - delta)
            if cand_val == base_params[s.name]:
                pruned_params.append(s.name)
                continue
            probe = dict(base_params)
            probe[s.name] = cand_val
            probe_loss = _eval_dict(probe, count_patience=False)
            impact = abs(probe_loss - base_loss)
            impact_scores[s.name] = impact
            if probe_loss < best_so_far_loss:
                best_so_far_loss = probe_loss
                best_so_far_params = dict(probe)
            if impact < sensitivity_eps:
                pruned_params.append(s.name)
            else:
                kept.append(s)
        if kept:
            # Order active knobs by descending impact so highest-leverage knobs optimize first
            active_specs = sorted(kept, key=lambda sp: impact_scores.get(sp.name, 0.0), reverse=True)
            fixed_params = dict(best_so_far_params)
        else:
            # All knobs had tiny impact — stop cleanly without wasting remaining budget
            stopped_early = True

    used_method: str = method
    if method == "auto":
        try:
            import optuna  # type: ignore[import-not-found]  # noqa: F401

            used_method = "optuna" if (max_trials - len(trials)) >= max(4, len(active_specs) + 1) else "adaptive_coordinate"
        except ImportError:
            used_method = "adaptive_coordinate"

    x0 = np.array([fixed_params[s.name] for s in active_specs], dtype=np.float64)

    if used_method == "optuna" and not stopped_early and len(trials) < max_trials:
        try:
            import optuna  # type: ignore[import-not-found]

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            n_startup = min(max(3, len(active_specs) + 1), max(1, (max_trials - len(trials)) // 2))
            sampler = optuna.samplers.TPESampler(
                seed=seed,
                n_startup_trials=n_startup,
                multivariate=True,
            )
            study = optuna.create_study(direction="minimize", sampler=sampler)
            # Warm-start study with best point found so far
            study.enqueue_trial({s.name: fixed_params[s.name] for s in active_specs})

            def _objective(trial: optuna.Trial) -> float:
                pdict = dict(fixed_params)
                for s in active_specs:
                    if s.integer:
                        pdict[s.name] = float(
                            trial.suggest_int(s.name, int(round(s.min_val)), int(round(s.max_val)))
                        )
                    else:
                        pdict[s.name] = float(trial.suggest_float(s.name, s.min_val, s.max_val))
                val = _eval_dict(pdict)
                if stopped_early or len(trials) >= max_trials:
                    study.stop()
                return val

            remaining = max(0, max_trials - len(trials))
            if remaining > 0:
                study.optimize(_objective, n_trials=remaining + 1)
        except ImportError:
            used_method = "adaptive_coordinate"

    if used_method in ("coordinate", "adaptive_coordinate") and not stopped_early and len(trials) < max_trials:
        current = x0.copy()
        best_loss = min(t.loss for t in trials)
        default_frac = 0.20 if used_method == "adaptive_coordinate" else 0.15
        steps = np.array(
            [
                s.step
                if s.step is not None
                else (max(1.0, round(default_frac * (s.max_val - s.min_val))) if s.integer else default_frac * (s.max_val - s.min_val))
                for s in active_specs
            ],
            dtype=np.float64,
        )
        while len(trials) < max_trials and not stopped_early and float(np.max(steps)) > 1e-4:
            improved = False
            for i, spec in enumerate(active_specs):
                if len(trials) >= max_trials or stopped_early:
                    break
                step_i = max(1.0, round(steps[i])) if spec.integer else float(steps[i])
                for direction in (1.0, -1.0):
                    if len(trials) >= max_trials or stopped_early:
                        break
                    cand = current.copy()
                    cand[i] = spec.clamp(cand[i] + direction * step_i)
                    if cand[i] == current[i]:
                        continue
                    loss = _eval_dict(_vec_to_dict(cand, active_specs, fixed_params))
                    if loss < best_loss:
                        best_loss = loss
                        current = cand
                        improved = True
                        break
            if not improved:
                if all(s.integer and steps[idx] <= 1.0 for idx, s in enumerate(active_specs)):
                    break
                steps = np.array(
                    [
                        max(1.0, round(steps[idx] * 0.5)) if s.integer and steps[idx] > 1.0 else (0.0 if s.integer else steps[idx] * 0.5)
                        for idx, s in enumerate(active_specs)
                    ],
                    dtype=np.float64,
                )

    elif used_method in ("powell", "nelder_mead") and not stopped_early and len(trials) < max_trials:
        bounds = [(s.min_val, s.max_val) for s in active_specs]
        scipy_method = "Powell" if used_method == "powell" else "Nelder-Mead"

        def _scipy_obj(vec: np.ndarray) -> float:
            penalty = 0.0
            for v, spec in zip(vec, active_specs, strict=True):
                if v < spec.min_val:
                    penalty += 5.0 * (spec.min_val - v) ** 2
                elif v > spec.max_val:
                    penalty += 5.0 * (v - spec.max_val) ** 2
            return _eval_dict(_vec_to_dict(vec, active_specs, fixed_params)) + penalty

        remaining = max(1, max_trials - len(trials))
        optimize.minimize(
            _scipy_obj,
            x0,
            method=scipy_method,
            bounds=bounds if scipy_method == "Powell" else None,
            options={"maxfev": remaining},
        )

    best_trial = min(trials, key=lambda t: t.loss)
    return OptimizationResult(
        method=used_method,
        num_trials=len(trials),
        best_params=best_trial.params,
        best_loss=best_trial.loss,
        best_similarity_score=best_trial.similarity_score,
        trials=trials,
        pruned_params=pruned_params,
        stopped_early=stopped_early,
    )
