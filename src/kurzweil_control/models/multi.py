"""Pydantic v2 16-Zone Multi performance model for Kurzweil PC4."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from kurzweil_control.models.fx import FxChain
from kurzweil_control.models.program import _deep_diff, dump_yaml_lines

ZoneDestination = Literal["local", "usb", "midi", "local_usb", "local_midi", "all"]
ArpVelocityMode = Literal["played", "fixed", "pattern"]


class ZoneControllerRoute(BaseModel):
    """Per-zone physical controller assignment (sliders, knobs, switches, pedals)."""

    physical_control: str
    cc: int = Field(ge=0, le=127)
    destination_cc: int | None = Field(default=None, ge=0, le=127)
    enabled: bool = True
    entry_value: int | None = Field(default=None, ge=0, le=127)
    exit_value: int | None = Field(default=None, ge=0, le=127)
    scale_pct: int = Field(default=100, ge=-400, le=400)


class ZoneArpConfig(BaseModel):
    """Per-zone Arpeggiator / CC Step Sequencer configuration."""

    enabled: bool = False
    pattern_id: int = Field(default=0, ge=0, le=16383)
    latch: bool = False
    octave_range: int = Field(default=1, ge=1, le=4)
    velocity_mode: ArpVelocityMode = "played"


class MultiZone(BaseModel):
    """Single performance zone inside a Kurzweil 16-Zone Multi."""

    zone_number: int = Field(ge=1, le=16)
    enabled: bool = True
    muted: bool = False
    solo: bool = False
    program_id: int = Field(default=1, ge=0, le=16383)
    program_name: str = ""
    midi_channel: int = Field(default=0, ge=0, le=15)
    destination: ZoneDestination = "local"
    key_low: int = Field(default=0, ge=0, le=127)
    key_high: int = Field(default=127, ge=0, le=127)
    vel_low: int = Field(default=1, ge=1, le=127)
    vel_high: int = Field(default=127, ge=1, le=127)
    transpose_st: int = Field(default=0, ge=-128, le=127)
    volume: int = Field(default=127, ge=0, le=127)
    pan: int = Field(default=64, ge=0, le=127)
    aux1_send: int = Field(default=0, ge=0, le=127)
    aux2_send: int = Field(default=0, ge=0, le=127)
    controllers: list[ZoneControllerRoute] = Field(default_factory=list)
    arpeggiator: ZoneArpConfig = Field(default_factory=ZoneArpConfig)

    @model_validator(mode="after")
    def _validate_ranges(self) -> MultiZone:
        if self.key_low > self.key_high:
            raise ValueError(f"key_low ({self.key_low}) must be <= key_high ({self.key_high})")
        if self.vel_low > self.vel_high:
            raise ValueError(f"vel_low ({self.vel_low}) must be <= vel_high ({self.vel_high})")
        return self


class Multi(BaseModel):
    """Kurzweil PC4 16-Zone Multi performance setup."""

    object_id: int | None = Field(default=None, ge=0, le=16383)
    name: str = Field(default="Init Multi", max_length=64)
    tempo_bpm: float = Field(default=120.0, ge=20.0, le=300.0)
    zones: list[MultiZone] = Field(default_factory=list)
    aux1_fx: FxChain | None = None
    aux2_fx: FxChain | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_zones(self) -> Multi:
        if len(self.zones) > 16:
            raise ValueError(f"PC4 Multis support at most 16 zones, got {len(self.zones)}")
        nums = [z.zone_number for z in self.zones]
        if len(nums) != len(set(nums)):
            raise ValueError(f"Duplicate zone_number values in Multi: {nums}")
        self.zones.sort(key=lambda z: z.zone_number)
        return self

    def zone(self, zone_number: int) -> MultiZone | None:
        """Retrieve a zone by 1-indexed zone number (1..16)."""
        for z in self.zones:
            if z.zone_number == zone_number:
                return z
        return None

    def active_zones(self) -> list[MultiZone]:
        """Return all enabled, unmuted zones (respecting solo if any zone is soloed)."""
        any_solo = any(z.enabled and z.solo for z in self.zones)
        if any_solo:
            return [z for z in self.zones if z.enabled and z.solo]
        return [z for z in self.zones if z.enabled and not z.muted]

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self, *, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, data: str | bytes) -> Multi:
        return cls.model_validate_json(data)

    def to_yaml(self) -> str:
        return "\n".join(dump_yaml_lines(self.to_dict())) + "\n"

    def diff(self, other: Multi) -> dict[str, dict[str, Any]]:
        """Return a path-indexed diff between self (before) and other (after)."""
        return _deep_diff(self.to_dict(), other.to_dict())
