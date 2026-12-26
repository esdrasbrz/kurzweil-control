"""Pydantic v2 models for Kurzweil V.A.S.T. synthesis layers, DSP blocks, envelopes, LFOs, and FUNs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

OscillatorType = Literal[
    "keymap",
    "saw",
    "square",
    "pulse",
    "triangle",
    "sine",
    "super_saw",
    "noise",
    "sync_saw",
    "pw_saw",
]

DspBlockType = Literal[
    "lpf_2pole",
    "lpf_4pole",
    "hpf_2pole",
    "hpf_4pole",
    "bpf_2pole",
    "notch",
    "allpass",
    "shaper",
    "distortion",
    "para_eq",
    "gain",
    "mix",
    "pan",
    "amp",
    "bypass",
]

LfoShape = Literal["sine", "triangle", "saw_up", "saw_down", "square", "sample_hold"]
EnvMode = Literal["natural", "user"]
CascadeMode = Literal["off", "cascade"]


class EnvelopeSegment(BaseModel):
    """Single time/level segment in a Kurzweil multi-stage V.A.S.T. envelope."""

    time_s: float = Field(default=0.0, ge=0.0, le=60.0)
    level_pct: float = Field(default=100.0, ge=-100.0, le=100.0)


class VastEnvelope(BaseModel):
    """V.A.S.T. envelope generator (AMPENV, ENV2, ENV3, or ASR)."""

    name: str = "AMPENV"
    mode: EnvMode = "user"
    attack_s: float = Field(default=0.01, ge=0.0, le=60.0)
    decay_s: float = Field(default=0.35, ge=0.0, le=60.0)
    sustain_pct: float = Field(default=80.0, ge=0.0, le=100.0)
    release_s: float = Field(default=0.25, ge=0.0, le=60.0)
    attack_segments: list[EnvelopeSegment] = Field(default_factory=list)
    release_segments: list[EnvelopeSegment] = Field(default_factory=list)
    loop: bool = False


class VastLfo(BaseModel):
    """V.A.S.T. Low-Frequency Oscillator (LFO1 / LFO2)."""

    index: int = Field(default=1, ge=1, le=2)
    shape: LfoShape = "sine"
    rate_hz: float = Field(default=4.5, ge=0.01, le=50.0)
    sync_tempo: bool = False
    phase_deg: int = Field(default=0, ge=0, le=359)
    rate_mod_src: str = "OFF"
    rate_mod_depth: float = Field(default=0.0, ge=-50.0, le=50.0)


class VastFun(BaseModel):
    """V.A.S.T. Function Generator (FUN1..FUN4) combining two modulation sources."""

    index: int = Field(default=1, ge=1, le=4)
    input_a: str = "OFF"
    input_b: str = "OFF"
    equation: str = "a+b"
    output_scale: float = Field(default=1.0, ge=-4.0, le=4.0)


class VastDspBlock(BaseModel):
    """Single DSP function block inside a V.A.S.T. algorithm (filter, shaper, EQ, amp)."""

    slot: int = Field(default=1, ge=1, le=4)
    block_type: DspBlockType = "lpf_4pole"
    cutoff_hz: float | None = Field(default=None, ge=16.0, le=25088.0)
    resonance_db: float | None = Field(default=None, ge=0.0, le=48.0)
    drive_db: float | None = Field(default=None, ge=-24.0, le=48.0)
    keytrack_cents_per_key: float = Field(default=0.0, ge=-2400.0, le=2400.0)
    veltrack_hz: float = Field(default=0.0, ge=-20000.0, le=20000.0)
    mod_src1: str = "OFF"
    mod_depth1: float = 0.0
    mod_src2: str = "OFF"
    mod_depth2: float = 0.0
    extra_params: dict[str, float | int | str] = Field(default_factory=dict)


class VastLayer(BaseModel):
    """Single V.A.S.T. synthesis layer (PC4 supports up to 32 layers per Program)."""

    layer_number: int = Field(default=1, ge=1, le=32)
    name: str = ""
    enabled: bool = True
    source_type: Literal["keymap", "kva", "fm"] = "keymap"
    keymap_id: int | None = Field(default=None, ge=0, le=16383)
    oscillator: OscillatorType | None = None
    key_low: int = Field(default=0, ge=0, le=127)
    key_high: int = Field(default=127, ge=0, le=127)
    vel_low: int = Field(default=1, ge=1, le=127)
    vel_high: int = Field(default=127, ge=1, le=127)
    transpose_st: int = Field(default=0, ge=-128, le=127)
    detune_cents: float = Field(default=0.0, ge=-100.0, le=100.0)
    algorithm_id: int = Field(default=1, ge=1, le=137)
    cascade_mode: CascadeMode = "off"
    cascade_source_layer: int | None = Field(default=None, ge=1, le=32)
    dsp_blocks: list[VastDspBlock] = Field(default_factory=list)
    amp_env: VastEnvelope = Field(default_factory=lambda: VastEnvelope(name="AMPENV"))
    env2: VastEnvelope | None = None
    env3: VastEnvelope | None = None
    lfos: list[VastLfo] = Field(default_factory=list)
    funs: list[VastFun] = Field(default_factory=list)
    level_db: float = Field(default=0.0, ge=-96.0, le=24.0)
    pan: int = Field(default=64, ge=0, le=127)
    fx_chain_id: int | None = Field(default=None, ge=0, le=16383)

    @model_validator(mode="after")
    def _validate_ranges(self) -> VastLayer:
        if self.key_low > self.key_high:
            raise ValueError(f"key_low ({self.key_low}) must be <= key_high ({self.key_high})")
        if self.vel_low > self.vel_high:
            raise ValueError(f"vel_low ({self.vel_low}) must be <= vel_high ({self.vel_high})")
        if self.cascade_mode == "cascade" and self.cascade_source_layer == self.layer_number:
            raise ValueError("A layer cannot cascade from itself")
        return self
