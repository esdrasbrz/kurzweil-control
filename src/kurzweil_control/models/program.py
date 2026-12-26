"""Pydantic v2 Program model combining V.A.S.T. layers, 6-op FM, FX Chains, and diff/YAML helpers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from kurzweil_control.models.fm import FmPatch
from kurzweil_control.models.fx import FxChain
from kurzweil_control.models.vast import VastLayer

ProgramEngine = Literal["vast", "fm", "kb3", "hybrid"]
PolyphonyMode = Literal["poly", "mono", "legato"]


def _deep_diff(
    before: Any,
    after: Any,
    prefix: str = "",
) -> dict[str, dict[str, Any]]:
    """Compute a deterministic leaf-level structural diff between two serialized structures."""
    diffs: dict[str, dict[str, Any]] = {}
    if type(before) is not type(after):
        diffs[prefix or "<root>"] = {"before": before, "after": after}
        return diffs
    if isinstance(before, dict):
        all_keys = sorted(set(before.keys()) | set(after.keys()))
        for key in all_keys:
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in before:
                diffs[path] = {"before": None, "after": after[key]}
            elif key not in after:
                diffs[path] = {"before": before[key], "after": None}
            else:
                diffs.update(_deep_diff(before[key], after[key], path))
        return diffs
    if isinstance(before, list):
        max_len = max(len(before), len(after))
        for i in range(max_len):
            path = f"{prefix}[{i}]"
            if i >= len(before):
                diffs[path] = {"before": None, "after": after[i]}
            elif i >= len(after):
                diffs[path] = {"before": before[i], "after": None}
            else:
                diffs.update(_deep_diff(before[i], after[i], path))
        return diffs
    if before != after:
        diffs[prefix or "<root>"] = {"before": before, "after": after}
    return diffs


_YAML_RESERVED_TOKENS: frozenset[str] = frozenset(
    {
        "true",
        "false",
        "null",
        "yes",
        "no",
        "on",
        "off",
        "~",
        ".nan",
        ".inf",
        "+.inf",
        "-.inf",
    }
)
_YAML_INDICATOR_PREFIXES: tuple[str, ...] = (
    "-",
    "?",
    ":",
    ",",
    "[",
    "]",
    "{",
    "}",
    "#",
    "&",
    "*",
    "!",
    "|",
    ">",
    "'",
    '"',
    "%",
    "@",
    "`",
)


def _quote_yaml_str(text: str) -> str:
    out: list[str] = ['"']
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _format_yaml_key(key: Any) -> str:
    k_str = str(key)
    if not k_str.isidentifier() or k_str.lower() in _YAML_RESERVED_TOKENS:
        return _quote_yaml_str(k_str)
    return k_str


def dump_yaml_lines(value: Any, indent: int = 0) -> list[str]:
    """Render JSON-compatible dicts/lists/scalars to clean, readable YAML without extra deps."""
    pad = " " * indent
    if isinstance(value, dict):
        if not value:
            return [f"{pad}{{}}"]
        lines: list[str] = []
        for k, v in value.items():
            key_str = _format_yaml_key(k)
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{key_str}:")
                lines.extend(dump_yaml_lines(v, indent + 2))
            else:
                lines.append(f"{pad}{key_str}: {_format_yaml_scalar(v)}")
        return lines
    if isinstance(value, list):
        if not value:
            return [f"{pad}[]"]
        lines = []
        for item in value:
            if isinstance(item, dict) and item:
                sub = dump_yaml_lines(item, indent + 2)
                first = sub[0].lstrip()
                lines.append(f"{pad}- {first}")
                lines.extend(sub[1:])
            elif isinstance(item, list) and item:
                lines.append(f"{pad}-")
                lines.extend(dump_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{pad}- {_format_yaml_scalar(item)}")
        return lines
    return [f"{pad}{_format_yaml_scalar(value)}"]


def _format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list) and not value:
        return "[]"
    if isinstance(value, dict) and not value:
        return "{}"
    text = str(value)
    needs_quote = (
        text == ""
        or text != text.strip()
        or text.lower() in _YAML_RESERVED_TOKENS
        or text.startswith(_YAML_INDICATOR_PREFIXES)
        or any(
            ch in (":", "#", "\n", "\r", "\t", '"', "'") or ord(ch) < 0x20 or ord(ch) == 0x7F
            for ch in text
        )
    )
    if needs_quote:
        return _quote_yaml_str(text)
    return text


class ControllerBinding(BaseModel):
    """Assignable real-time controller mapping on a PC4 Program."""

    controller: str
    cc: int = Field(ge=0, le=127)
    destination: str
    min_value: int = Field(default=0, ge=0, le=127)
    max_value: int = Field(default=127, ge=0, le=127)


class Program(BaseModel):
    """Complete Kurzweil PC4 Program model (V.A.S.T. / 6-op FM / KB3 + FX Chains)."""

    object_id: int | None = Field(default=None, ge=0, le=16383)
    name: str = Field(default="Init Program", max_length=64)
    category: str = "Synth"
    engine: ProgramEngine = "vast"
    polyphony_mode: PolyphonyMode = "poly"
    portamento_ms: float = Field(default=0.0, ge=0.0, le=10000.0)
    pitch_bend_up_st: int = Field(default=2, ge=0, le=48)
    pitch_bend_down_st: int = Field(default=2, ge=0, le=48)
    layers: list[VastLayer] = Field(default_factory=list)
    fm_patch: FmPatch | None = None
    insert_fx: FxChain | None = None
    aux1_fx: FxChain | None = None
    aux2_fx: FxChain | None = None
    controllers: list[ControllerBinding] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_layers(self) -> Program:
        if len(self.layers) > 32:
            raise ValueError(f"PC4 Programs support at most 32 layers, got {len(self.layers)}")
        nums = [layer.layer_number for layer in self.layers]
        if len(nums) != len(set(nums)):
            raise ValueError(f"Duplicate layer_number values in Program: {nums}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self, *, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)

    @classmethod
    def from_json(cls, data: str | bytes) -> Program:
        return cls.model_validate_json(data)

    def to_yaml(self) -> str:
        return "\n".join(dump_yaml_lines(self.to_dict())) + "\n"

    def diff(self, other: Program) -> dict[str, dict[str, Any]]:
        """Return a path-indexed diff between self (before) and other (after)."""
        return _deep_diff(self.to_dict(), other.to_dict())
