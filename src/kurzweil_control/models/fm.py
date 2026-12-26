"""Pydantic v2 models for 6-Operator FM synthesis (Kurzweil PC4 FM engine & Yamaha DX7 compatible)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator


class FmRateLevelEnv(BaseModel):
    """4-stage DX7/PC4 FM Rate/Level envelope generator (R1..R4, L1..L4 in 0..99)."""

    rates: tuple[int, int, int, int] = (99, 75, 50, 50)
    levels: tuple[int, int, int, int] = (99, 80, 60, 0)

    @field_validator("rates", "levels")
    @classmethod
    def _check_range(cls, values: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        for v in values:
            if not 0 <= v <= 99:
                raise ValueError(f"FM envelope rate/level must be in 0..99, got {v}")
        return values


class FmOperator(BaseModel):
    """Single FM operator (OP1..OP6) matching DX7 VCED / VMEM and PC4 6-op FM layout."""

    index: int = Field(ge=1, le=6)
    enabled: bool = True
    eg: FmRateLevelEnv = Field(default_factory=FmRateLevelEnv)
    kbd_level_scale_break_point: int = Field(default=39, ge=0, le=99)
    kbd_level_scale_left_depth: int = Field(default=0, ge=0, le=99)
    kbd_level_scale_right_depth: int = Field(default=0, ge=0, le=99)
    kbd_level_scale_left_curve: int = Field(default=0, ge=0, le=3)
    kbd_level_scale_right_curve: int = Field(default=0, ge=0, le=3)
    kbd_rate_scaling: int = Field(default=0, ge=0, le=7)
    amp_mod_sensitivity: int = Field(default=0, ge=0, le=3)
    key_velocity_sensitivity: int = Field(default=0, ge=0, le=7)
    output_level: int = Field(default=0, ge=0, le=99)
    osc_mode: int = Field(default=0, ge=0, le=1)  # 0 = Ratio, 1 = Fixed Hz
    freq_coarse: int = Field(default=1, ge=0, le=31)
    freq_fine: int = Field(default=0, ge=0, le=99)
    detune: int = Field(default=7, ge=0, le=14)  # 7 == center (0), range -7..+7


class FmPatch(BaseModel):
    """Complete 6-operator FM voice compatible with PC4 6-op FM and Yamaha DX7 SysEx."""

    name: str = Field(default="INIT VOICE", max_length=32)
    algorithm: int = Field(default=1, ge=1, le=32)  # 1-indexed human algorithm 1..32
    feedback: int = Field(default=0, ge=0, le=7)
    osc_key_sync: bool = True
    pitch_eg: FmRateLevelEnv = Field(
        default_factory=lambda: FmRateLevelEnv(rates=(99, 99, 99, 99), levels=(50, 50, 50, 50))
    )
    lfo_speed: int = Field(default=35, ge=0, le=99)
    lfo_delay: int = Field(default=0, ge=0, le=99)
    lfo_pitch_mod_depth: int = Field(default=0, ge=0, le=99)
    lfo_amp_mod_depth: int = Field(default=0, ge=0, le=99)
    lfo_sync: bool = True
    lfo_wave: int = Field(default=0, ge=0, le=5)
    lfo_pitch_mod_sens: int = Field(default=3, ge=0, le=7)
    transpose: int = Field(default=24, ge=0, le=48)  # 24 == C3 (0 semitones)
    operators: list[FmOperator] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_six_operators(self) -> FmPatch:
        if not self.operators:
            self.operators = [
                FmOperator(index=i, output_level=99 if i == 1 else 0) for i in range(1, 7)
            ]
            return self
        if len(self.operators) != 6:
            raise ValueError(f"FmPatch requires exactly 6 operators, got {len(self.operators)}")
        indices = sorted(op.index for op in self.operators)
        if indices != [1, 2, 3, 4, 5, 6]:
            raise ValueError(f"FmPatch operator indices must be 1..6, got {indices}")
        self.operators.sort(key=lambda op: op.index)
        return self

    def operator(self, index: int) -> FmOperator:
        """Return operator 1..6 by 1-indexed number."""
        if not 1 <= index <= 6:
            raise ValueError(f"Operator index must be 1..6, got {index}")
        return self.operators[index - 1]

    @property
    def dx7_name(self) -> str:
        """Return 10-character ASCII name padded/truncated for Yamaha DX7 SysEx."""
        ascii_only = "".join(ch if 32 <= ord(ch) < 127 else " " for ch in self.name)
        return ascii_only[:10].ljust(10)

    @classmethod
    def init_sine(cls, name: str = "INIT SINE") -> FmPatch:
        """Clean single-carrier sine wave patch (Algorithm 1, OP1 active)."""
        return cls(
            name=name,
            algorithm=1,
            feedback=0,
            operators=[
                FmOperator(
                    index=1,
                    output_level=99,
                    eg=FmRateLevelEnv(rates=(99, 99, 99, 60), levels=(99, 99, 99, 0)),
                ),
                *(FmOperator(index=i, output_level=0) for i in range(2, 7)),
            ],
        )

    @classmethod
    def init_epiano(cls, name: str = "FM EPIANO") -> FmPatch:
        """Classic DX7-style Algorithm 5 tine electric piano starting point."""
        return cls(
            name=name,
            algorithm=5,
            feedback=6,
            operators=[
                # OP1: warm body carrier
                FmOperator(
                    index=1,
                    output_level=99,
                    freq_coarse=1,
                    key_velocity_sensitivity=2,
                    eg=FmRateLevelEnv(rates=(96, 25, 25, 67), levels=(99, 75, 0, 0)),
                ),
                # OP2: mellow harmonic modulator for OP1
                FmOperator(
                    index=2,
                    output_level=62,
                    freq_coarse=14,
                    key_velocity_sensitivity=6,
                    eg=FmRateLevelEnv(rates=(95, 50, 35, 78), levels=(99, 75, 0, 0)),
                ),
                # OP3: detuned body carrier
                FmOperator(
                    index=3,
                    output_level=99,
                    freq_coarse=1,
                    detune=9,
                    key_velocity_sensitivity=2,
                    eg=FmRateLevelEnv(rates=(96, 25, 25, 67), levels=(99, 75, 0, 0)),
                ),
                # OP4: tine modulator for OP3
                FmOperator(
                    index=4,
                    output_level=72,
                    freq_coarse=1,
                    key_velocity_sensitivity=5,
                    eg=FmRateLevelEnv(rates=(95, 29, 20, 50), levels=(99, 95, 0, 0)),
                ),
                # OP5: bell carrier
                FmOperator(
                    index=5,
                    output_level=86,
                    freq_coarse=1,
                    detune=5,
                    key_velocity_sensitivity=3,
                    eg=FmRateLevelEnv(rates=(99, 28, 22, 65), levels=(99, 80, 0, 0)),
                ),
                # OP6: high tine chime modulator (with feedback)
                FmOperator(
                    index=6,
                    output_level=78,
                    freq_coarse=14,
                    key_velocity_sensitivity=7,
                    eg=FmRateLevelEnv(rates=(95, 45, 30, 75), levels=(99, 55, 0, 0)),
                ),
            ],
        )
