"""Pydantic v2 synthesis object models for Kurzweil V.A.S.T., 6-Op FM, FX Chains, Programs, and Multis."""

from kurzweil_control.models.fm import FmOperator, FmPatch, FmRateLevelEnv
from kurzweil_control.models.fx import FxBusRouting, FxChain, FxModRoute, FxUnit, FxUnitType
from kurzweil_control.models.multi import (
    ArpVelocityMode,
    Multi,
    MultiZone,
    ZoneArpConfig,
    ZoneControllerRoute,
    ZoneDestination,
)
from kurzweil_control.models.program import (
    ControllerBinding,
    PolyphonyMode,
    Program,
    ProgramEngine,
)
from kurzweil_control.models.vast import (
    CascadeMode,
    DspBlockType,
    EnvelopeSegment,
    EnvMode,
    LfoShape,
    OscillatorType,
    VastDspBlock,
    VastEnvelope,
    VastFun,
    VastLayer,
    VastLfo,
)

__all__ = [
    "ArpVelocityMode",
    "CascadeMode",
    "ControllerBinding",
    "DspBlockType",
    "EnvMode",
    "EnvelopeSegment",
    "FmOperator",
    "FmPatch",
    "FmRateLevelEnv",
    "FxBusRouting",
    "FxChain",
    "FxModRoute",
    "FxUnit",
    "FxUnitType",
    "LfoShape",
    "Multi",
    "MultiZone",
    "OscillatorType",
    "PolyphonyMode",
    "Program",
    "ProgramEngine",
    "VastDspBlock",
    "VastEnvelope",
    "VastFun",
    "VastLayer",
    "VastLfo",
    "ZoneArpConfig",
    "ZoneControllerRoute",
    "ZoneDestination",
]
