"""Pydantic v2 models for Kurzweil KDFX / PC4 modular FX Chains and CC modulation routes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FxUnitType = Literal[
    "reverb",
    "delay",
    "chorus",
    "flanger",
    "phaser",
    "rotary",
    "eq",
    "compressor",
    "distortion",
    "tremolo",
    "autopan",
    "enhancer",
    "wah",
    "bypass",
]

FxBusRouting = Literal["insert", "aux1", "aux2", "master"]


class FxModRoute(BaseModel):
    """Real-time MIDI CC or synth modulation binding onto an FX parameter."""

    param: str
    source: str | int = "MWheel"
    depth: float = 0.0
    offset: float = 0.0


class FxUnit(BaseModel):
    """Single DSP effect box inside a Kurzweil FX Chain."""

    box_index: int = Field(default=1, ge=1, le=16)
    unit_type: FxUnitType = "reverb"
    name: str = ""
    enabled: bool = True
    wet_dry_pct: float = Field(default=25.0, ge=0.0, le=100.0)
    params: dict[str, float | int | str] = Field(default_factory=dict)
    mod_routes: list[FxModRoute] = Field(default_factory=list)


class FxChain(BaseModel):
    """Modular Kurzweil FX Chain assignable to Insert, Layer, Aux1, Aux2, or Master bus."""

    object_id: int | None = Field(default=None, ge=0, le=16383)
    name: str = "Init FX Chain"
    bus_routing: FxBusRouting = "insert"
    units: list[FxUnit] = Field(default_factory=list)
    wet_dry_pct: float = Field(default=100.0, ge=0.0, le=100.0)
    output_gain_db: float = Field(default=0.0, ge=-96.0, le=24.0)
    aux1_send_db: float = Field(default=-96.0, ge=-96.0, le=12.0)
    aux2_send_db: float = Field(default=-96.0, ge=-96.0, le=12.0)
