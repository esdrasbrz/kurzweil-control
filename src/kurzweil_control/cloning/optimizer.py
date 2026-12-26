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


def optimize_continuous_params(
    param_specs: Sequence[ParameterSpec],
    evaluate_fn: Callable[[dict[str, float]], tuple[float, float]],
    *,
    method: Literal["powell", "nelder_mead", "coordinate", "optuna"] = "powell",
    max_trials: int = 25,
    seed: int = 42,
) -> OptimizationResult:
    """Optimize 1..N continuous synthesizer knobs against live hardware audio loss.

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

    def _vec_to_dict(vec: Sequence[float] | np.ndarray) -> dict[str, float]:
        return {spec.name: spec.clamp(float(v)) for spec, v in zip(specs, vec, strict=True)}

    def _eval_dict(pdict: dict[str, float]) -> float:
        key = tuple(pdict[s.name] for s in specs)
        if key in cache:
            return cache[key][0]
        if len(trials) >= max_trials:
            # Return best known loss once budget is exhausted so scipy terminates cleanly
            return min(t.loss for t in trials) if trials else 1e6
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
        return loss_f

    used_method = method

    # Always evaluate the starting point first
    x0 = np.array([s.clamp(s.initial) for s in specs], dtype=np.float64)
    _eval_dict(_vec_to_dict(x0))

    if method == "optuna":
        try:
            import optuna  # type: ignore[import-not-found]

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            sampler = optuna.samplers.TPESampler(seed=seed)
            study = optuna.create_study(direction="minimize", sampler=sampler)
            # Enqueue initial point
            study.enqueue_trial({s.name: s.clamp(s.initial) for s in specs})

            def _objective(trial: optuna.Trial) -> float:
                pdict: dict[str, float] = {}
                for s in specs:
                    if s.integer:
                        pdict[s.name] = float(trial.suggest_int(s.name, int(round(s.min_val)), int(round(s.max_val))))
                    else:
                        pdict[s.name] = float(trial.suggest_float(s.name, s.min_val, s.max_val))
                return _eval_dict(pdict)

            remaining = max(0, max_trials - len(trials))
            if remaining > 0:
                study.optimize(_objective, n_trials=remaining + 1)
        except ImportError:
            used_method = "powell"

    if used_method == "coordinate":
        current = x0.copy()
        best_loss = trials[0].loss
        steps = np.array(
            [s.step if s.step is not None else 0.15 * (s.max_val - s.min_val) for s in specs],
            dtype=np.float64,
        )
        while len(trials) < max_trials and float(np.max(steps)) > 1e-4:
            improved = False
            for i, spec in enumerate(specs):
                if len(trials) >= max_trials:
                    break
                for direction in (1.0, -1.0):
                    if len(trials) >= max_trials:
                        break
                    cand = current.copy()
                    cand[i] = spec.clamp(cand[i] + direction * steps[i])
                    if cand[i] == current[i]:
                        continue
                    loss = _eval_dict(_vec_to_dict(cand))
                    if loss < best_loss:
                        best_loss = loss
                        current = cand
                        improved = True
                        break
            if not improved:
                steps *= 0.5

    elif used_method in ("powell", "nelder_mead"):
        bounds = [(s.min_val, s.max_val) for s in specs]
        scipy_method = "Powell" if used_method == "powell" else "Nelder-Mead"

        def _scipy_obj(vec: np.ndarray) -> float:
            # Soft penalty if optimizer proposes out-of-bounds value
            penalty = 0.0
            for v, spec in zip(vec, specs, strict=True):
                if v < spec.min_val:
                    penalty += 5.0 * (spec.min_val - v) ** 2
                elif v > spec.max_val:
                    penalty += 5.0 * (v - spec.max_val) ** 2
            return _eval_dict(_vec_to_dict(vec)) + penalty

        if len(trials) < max_trials:
            optimize.minimize(
                _scipy_obj,
                x0,
                method=scipy_method,
                bounds=bounds if scipy_method == "Powell" else None,
                options={"maxfev": max_trials},
            )

    best_trial = min(trials, key=lambda t: t.loss)
    return OptimizationResult(
        method=used_method,
        num_trials=len(trials),
        best_params=best_trial.params,
        best_loss=best_trial.loss,
        best_similarity_score=best_trial.similarity_score,
        trials=trials,
    )
