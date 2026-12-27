"""Parametric Yamaha DX7 6-op FM Electric Piano template generator for closed-loop PC4 cloning.

Builds checksum-valid 163-byte DX7 VCED SysEx packets from high-level continuous synthesis knobs
so the optimizer can sculpt real, persisted 6-op FM operator parameters (tine level, tine decay,
body decay, detune, feedback, release, velocity sensitivity) instead of transient MIDI CCs.
"""

from __future__ import annotations

from collections.abc import Mapping

from kurzweil_control.cloning.optimizer import ParameterSpec
from kurzweil_control.models.fm import FmOperator, FmPatch, FmRateLevelEnv
from kurzweil_control.protocol.dx7_fm import encode_vced

FM_EP_PARAM_PREFIX = "fm_"

FM_EP_DEFAULTS: dict[str, float] = {
    "fm_tine_level": 76.0,
    "fm_tine_decay": 48.0,
    "fm_body_level": 68.0,
    "fm_body_decay": 26.0,
    "fm_detune": 2.0,
    "fm_release": 62.0,
    "fm_feedback": 5.0,
    "fm_vel_sens": 5.0,
}

FM_EP_PARAM_SPECS: tuple[ParameterSpec, ...] = (
    ParameterSpec(name="fm_tine_level", min_val=40.0, max_val=95.0, initial=76.0, step=10.0, integer=True),
    ParameterSpec(name="fm_tine_decay", min_val=20.0, max_val=80.0, initial=48.0, step=10.0, integer=True),
    ParameterSpec(name="fm_body_level", min_val=35.0, max_val=90.0, initial=68.0, step=10.0, integer=True),
    ParameterSpec(name="fm_body_decay", min_val=12.0, max_val=55.0, initial=26.0, step=8.0, integer=True),
    ParameterSpec(name="fm_detune", min_val=0.0, max_val=6.0, initial=2.0, step=1.0, integer=True),
    ParameterSpec(name="fm_release", min_val=30.0, max_val=82.0, initial=62.0, step=8.0, integer=True),
)


def is_fm_ep_param(name: str) -> bool:
    """Return True if parameter name targets the parametric DX7 6-op FM EP template."""
    return name.strip().lower() in FM_EP_DEFAULTS


def _clamp_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(float(val)))))


def build_fm_ep_patch(
    params: Mapping[str, float] | None = None,
    *,
    name: str = "CLONE FMEP",
) -> FmPatch:
    """Construct an Algorithm 5 DX7-style 6-op FM Electric Piano FmPatch from high-level knobs.

    Algorithm 5 pairs three independent 2-op stacks:
      - OP2 -> OP1: Warm Rhodes/EP body (1:14 subtle harmonic + fundamental carrier)
      - OP4 -> OP3: Detuned stereo/chorus body pair (1:1 warmth modulator + detuned carrier)
      - OP6 -> OP5: Glassy bell/tine transient chime (1:14 high modulator w/ feedback + carrier)
    """
    merged = dict(FM_EP_DEFAULTS)
    if params:
        for k, v in params.items():
            lk = k.strip().lower()
            if lk in merged:
                merged[lk] = float(v)

    tine_lvl = _clamp_int(merged["fm_tine_level"], 0, 99)
    tine_dec = _clamp_int(merged["fm_tine_decay"], 5, 95)
    body_lvl = _clamp_int(merged["fm_body_level"], 0, 99)
    body_dec = _clamp_int(merged["fm_body_decay"], 5, 90)
    det = _clamp_int(merged["fm_detune"], 0, 7)
    rel = _clamp_int(merged["fm_release"], 10, 95)
    fb = _clamp_int(merged["fm_feedback"], 0, 7)
    vel = _clamp_int(merged["fm_vel_sens"], 0, 7)

    # Higher DX7 EG rate = faster decay/release; keep carrier decay smooth and tine crisp
    tine_r3 = _clamp_int(tine_dec * 0.72, 10, 90)
    body_r3 = _clamp_int(body_dec * 0.85, 8, 85)
    mod_rel = _clamp_int(rel + 8, 15, 99)

    return FmPatch(
        name=name,
        algorithm=5,
        feedback=fb,
        osc_key_sync=True,
        operators=[
            # OP1: Primary warm body carrier
            FmOperator(
                index=1,
                output_level=99,
                freq_coarse=1,
                detune=7,
                key_velocity_sensitivity=min(vel, 3),
                eg=FmRateLevelEnv(rates=(96, body_dec, body_r3, rel), levels=(99, 78, 0, 0)),
            ),
            # OP2: Warm mid-body modulator (ratio 14 for subtle glassy overtone)
            FmOperator(
                index=2,
                output_level=_clamp_int(tine_lvl * 0.78, 0, 99),
                freq_coarse=14,
                detune=7,
                key_velocity_sensitivity=min(7, vel + 1),
                eg=FmRateLevelEnv(rates=(95, tine_dec, tine_r3, mod_rel), levels=(99, 72, 0, 0)),
            ),
            # OP3: Detuned body carrier (adds natural chorus beat against OP1)
            FmOperator(
                index=3,
                output_level=99,
                freq_coarse=1,
                detune=min(14, 7 + det),
                key_velocity_sensitivity=min(vel, 3),
                eg=FmRateLevelEnv(rates=(96, body_dec, body_r3, rel), levels=(99, 78, 0, 0)),
            ),
            # OP4: 1:1 fundamental warmth/bark modulator for OP3
            FmOperator(
                index=4,
                output_level=body_lvl,
                freq_coarse=1,
                detune=7,
                key_velocity_sensitivity=vel,
                eg=FmRateLevelEnv(rates=(95, _clamp_int(body_dec + 6, 10, 95), 22, mod_rel), levels=(99, 92, 0, 0)),
            ),
            # OP5: Bell/tine carrier (opposite detune for lush stereo-like chorus thickness)
            FmOperator(
                index=5,
                output_level=_clamp_int(74 + (tine_lvl - 60) * 0.45, 50, 99),
                freq_coarse=1,
                detune=max(0, 7 - det),
                key_velocity_sensitivity=min(vel + 1, 5),
                eg=FmRateLevelEnv(rates=(99, _clamp_int(body_dec + 4, 10, 95), body_r3, rel), levels=(99, 82, 0, 0)),
            ),
            # OP6: High glassy tine attack modulator (with feedback)
            FmOperator(
                index=6,
                output_level=tine_lvl,
                freq_coarse=14,
                detune=7,
                key_velocity_sensitivity=min(7, vel + 2),
                eg=FmRateLevelEnv(rates=(96, tine_dec, tine_r3, mod_rel), levels=(99, 55, 0, 0)),
            ),
        ],
    )


def build_fm_ep_vced(
    params: Mapping[str, float] | None = None,
    *,
    name: str = "CLONE FMEP",
    channel: int = 0,
) -> bytes:
    """Build a checksum-valid 163-byte Yamaha DX7 VCED SysEx frame from FM EP cloning knobs."""
    patch = build_fm_ep_patch(params, name=name)
    return encode_vced(patch, channel=channel)
