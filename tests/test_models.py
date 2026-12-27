"""Tests for Pydantic v2 synthesis object models (V.A.S.T., 6-op FM, FX Chains, Program, Multi)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from kurzweil_control.models import (
    FmPatch,
    FxChain,
    FxModRoute,
    FxUnit,
    Multi,
    MultiZone,
    Program,
    VastDspBlock,
    VastEnvelope,
    VastFun,
    VastLayer,
    VastLfo,
    ZoneArpConfig,
    ZoneControllerRoute,
)
from kurzweil_control.models.program import _format_yaml_scalar, dump_yaml_lines


def test_vast_layer_validation() -> None:
    layer = VastLayer(
        layer_number=1,
        name="Warm Saw",
        source_type="kva",
        oscillator="saw",
        algorithm_id=12,
        dsp_blocks=[
            VastDspBlock(
                slot=1,
                block_type="lpf_4pole",
                cutoff_hz=1200.0,
                resonance_db=6.5,
                mod_src1="ENV2",
                mod_depth1=3600.0,
            )
        ],
        amp_env=VastEnvelope(name="AMPENV", attack_s=0.02, decay_s=0.4, sustain_pct=75.0, release_s=0.5),
        env2=VastEnvelope(name="ENV2", attack_s=0.01, decay_s=0.3, sustain_pct=20.0, release_s=0.2),
        lfos=[VastLfo(index=1, shape="sine", rate_hz=5.2)],
        funs=[VastFun(index=1, input_a="LFO1", input_b="MWheel", equation="a*b")],
    )
    assert layer.dsp_blocks[0].cutoff_hz == 1200.0

    with pytest.raises(ValidationError):
        VastLayer(layer_number=1, key_low=72, key_high=60)
    with pytest.raises(ValidationError):
        VastLayer(layer_number=1, vel_low=100, vel_high=50)
    with pytest.raises(ValidationError):
        VastLayer(layer_number=2, cascade_mode="cascade", cascade_source_layer=2)


def test_program_json_yaml_and_diff() -> None:
    fx = FxChain(
        name="Lush Hall",
        units=[
            FxUnit(
                box_index=1,
                unit_type="chorus",
                name="Stereo Chorus",
                wet_dry_pct=30.0,
                params={"rate_hz": 0.8, "depth_ms": 4.2},
            ),
            FxUnit(
                box_index=2,
                unit_type="reverb",
                name="Concert Hall",
                wet_dry_pct=22.0,
                params={"decay_s": 2.4},
                mod_routes=[FxModRoute(param="wet_dry_pct", source="Slider9", depth=40.0)],
            ),
        ],
    )
    prog_a = Program(
        object_id=4900,
        name="Analog Brass",
        engine="vast",
        layers=[
            VastLayer(
                layer_number=1,
                source_type="kva",
                oscillator="saw",
                dsp_blocks=[VastDspBlock(slot=1, block_type="lpf_4pole", cutoff_hz=1100.0)],
            )
        ],
        insert_fx=fx,
    )

    json_str = prog_a.to_json()
    restored = Program.from_json(json_str)
    assert restored == prog_a

    yaml_str = prog_a.to_yaml()
    assert "name: Analog Brass" in yaml_str
    assert "cutoff_hz: 1100.0" in yaml_str

    prog_b = prog_a.model_copy(deep=True)
    prog_b.layers[0].dsp_blocks[0].cutoff_hz = 2400.0
    prog_b.name = "Bright Brass"

    diff = prog_a.diff(prog_b)
    assert diff["name"] == {"before": "Analog Brass", "after": "Bright Brass"}
    assert diff["layers[0].dsp_blocks[0].cutoff_hz"] == {"before": 1100.0, "after": 2400.0}


def test_program_duplicate_layer_rejected() -> None:
    with pytest.raises(ValidationError):
        Program(layers=[VastLayer(layer_number=1), VastLayer(layer_number=1)])


def test_fm_patch_validation() -> None:
    ep = FmPatch.init_epiano()
    assert len(ep.operators) == 6
    assert ep.algorithm == 5
    assert len(ep.dx7_name) == 10

    with pytest.raises(ValidationError):
        FmPatch(algorithm=33)
    with pytest.raises(ValidationError):
        FmPatch(operators=ep.operators[:5])


def test_multi_zones_solo_mute_and_diff() -> None:
    m1 = Multi(
        object_id=4905,
        name="Live Split",
        tempo_bpm=118.0,
        zones=[
            MultiZone(
                zone_number=2,
                program_id=43,
                program_name="Classic E.Piano",
                midi_channel=1,
                key_low=60,
                key_high=127,
                controllers=[ZoneControllerRoute(physical_control="Slider1", cc=7)],
            ),
            MultiZone(
                zone_number=1,
                program_id=102,
                program_name="Synth Bass",
                midi_channel=0,
                key_low=0,
                key_high=59,
                arpeggiator=ZoneArpConfig(enabled=True, pattern_id=4, octave_range=2),
            ),
        ],
    )
    # Zones automatically sorted by zone_number
    assert [z.zone_number for z in m1.zones] == [1, 2]
    assert m1.zone(1) is not None and m1.zone(1).program_id == 102
    assert len(m1.active_zones()) == 2

    m2 = m1.model_copy(deep=True)
    m2.zones[0].solo = True
    assert [z.zone_number for z in m2.active_zones()] == [1]

    diff = m1.diff(m2)
    assert diff["zones[0].solo"] == {"before": False, "after": True}

    restored = Multi.from_json(m1.to_json())
    assert restored == m1
    assert "tempo_bpm: 118.0" in m1.to_yaml()

    with pytest.raises(ValidationError):
        Multi(zones=[MultiZone(zone_number=1), MultiZone(zone_number=1)])


def test_yaml_serializer_quotes_non_identifier_keys_and_special_scalars() -> None:
    """L-05: Quote non-identifier dict keys, escape \\r, and quote reserved/indicator YAML values."""
    data = {
        "normal_key": "Analog Brass",
        "bad: key": "val\r\nline2",
        "true": "true",
        "123": "null",
        "- dash": "- item",
        "a\nb": "*alias",
        "nested": {
            "bracket": "[1, 2]",
            "brace": "{a: 1}",
            "anchor": "&ref",
            "tag": "!custom",
            "bool_str": "false",
            "tilde": "~",
        },
    }
    yaml_text = "\n".join(dump_yaml_lines(data))
    assert "normal_key: Analog Brass" in yaml_text
    assert '"bad: key": "val\\r\\nline2"' in yaml_text
    assert '"true": "true"' in yaml_text
    assert '"123": "null"' in yaml_text
    assert '"- dash": "- item"' in yaml_text
    assert '"a\\nb": "*alias"' in yaml_text
    assert 'bracket: "[1, 2]"' in yaml_text
    assert 'brace: "{a: 1}"' in yaml_text
    assert 'anchor: "&ref"' in yaml_text
    assert 'tag: "!custom"' in yaml_text
    assert 'bool_str: "false"' in yaml_text
    assert 'tilde: "~"' in yaml_text

    # Direct scalar checks
    assert _format_yaml_scalar("a\rb") == '"a\\rb"'
    assert _format_yaml_scalar("yes") == '"yes"'
    assert _format_yaml_scalar(True) == "true"
    assert _format_yaml_scalar(None) == "null"
