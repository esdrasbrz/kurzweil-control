"""Tests for SafetyGuard hardware protection rules and config persistence/overrides."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from kurzweil_control.config import (
    AppConfig,
    SafetyConfig,
    load_config,
    parse_channel_spec,
    save_config,
)
from kurzweil_control.protocol.safety import (
    FactoryOverwriteError,
    OccupiedSlotError,
    OutOfBoundsError,
    SafetyGuard,
    ScratchSlotExhaustedError,
)


def test_channel_bounds_validation() -> None:
    guard = SafetyGuard()
    for ch in range(16):
        assert guard.validate_channel(ch) == ch

    for bad in (-1, 16, 17, 127, True):
        with pytest.raises(OutOfBoundsError):
            guard.validate_channel(bad)  # type: ignore[arg-type]


def test_factory_ids_always_protected_against_write_and_delete() -> None:
    guard = SafetyGuard(allow_overwrite_occupied=True)
    for factory_id in (0, 1, 43, 1024, 4095):
        with pytest.raises(FactoryOverwriteError):
            guard.check_write_allowed(factory_id, allow_overwrite_id=factory_id)
        with pytest.raises(FactoryOverwriteError):
            guard.check_delete_allowed(factory_id, allow_delete_id=factory_id)


def test_occupied_user_ids_protected_by_default() -> None:
    guard = SafetyGuard(initial_occupied_ids={4121, 4151})

    # Pre-existing user slots 4121 and 4151 are strictly blocked
    with pytest.raises(OccupiedSlotError):
        guard.check_write_allowed(4121)
    with pytest.raises(OccupiedSlotError):
        guard.check_delete_allowed(4151)

    # Empty User ID is allowed
    assert guard.check_write_allowed(4900) == 4900

    # Explicit single-ID override permits only that exact ID
    assert guard.check_write_allowed(4121, allow_overwrite_id=4121) == 4121
    with pytest.raises(OccupiedSlotError):
        guard.check_write_allowed(4151, allow_overwrite_id=4121)

    # Global allow_overwrite_occupied=True allows writing occupied user slots
    permissive = SafetyGuard(initial_occupied_ids={4121}, allow_overwrite_occupied=True)
    assert permissive.check_write_allowed(4121) == 4121


def test_scratch_slot_session_allocates_empty_and_cleans_up_on_exit() -> None:
    guard = SafetyGuard(
        config=SafetyConfig(scratch_id_min=4900, scratch_id_max=4902),
        initial_occupied_ids={4900},
    )
    deleted: list[int] = []

    with guard.scratch_slot_session(
        occupied_ids_provider=lambda: {4121, 4151, 4900},
        delete_fn=deleted.append,
    ) as slot_id:
        assert slot_id == 4901
        assert 4901 in guard.active_scratch_ids
        assert 4121 in guard.occupied_ids

    assert deleted == [4901]
    assert 4901 not in guard.active_scratch_ids


def test_scratch_slot_session_cleans_up_even_after_exception() -> None:
    guard = SafetyGuard(config=SafetyConfig(scratch_id_min=4900, scratch_id_max=4905))
    deleted: list[int] = []

    with (
        pytest.raises(RuntimeError, match="boom"),
        guard.scratch_slot_session(delete_fn=deleted.append) as slot_id,
    ):
        assert slot_id == 4900
        raise RuntimeError("boom")

    assert deleted == [4900]
    assert guard.active_scratch_ids == frozenset()


def test_scratch_slot_session_keep_and_exhaustion() -> None:
    guard = SafetyGuard(config=SafetyConfig(scratch_id_min=4900, scratch_id_max=4901))
    deleted: list[int] = []

    with guard.scratch_slot_session(delete_fn=deleted.append, keep=True) as slot_a:
        assert slot_a == 4900
    assert deleted == []
    assert 4900 in guard.occupied_ids

    with guard.scratch_slot_session(delete_fn=deleted.append, keep=True) as slot_b:
        assert slot_b == 4901

    with pytest.raises(ScratchSlotExhaustedError):
        guard.allocate_scratch_slot()


def test_factory_id_floor_cannot_be_lowered_below_4096() -> None:
    with pytest.raises(ValidationError):
        SafetyConfig(factory_id_limit=100)
    with pytest.raises(ValidationError):
        SafetyGuard(factory_id_limit=4095)


def test_scratch_slot_session_frees_occupied_mark_after_delete() -> None:
    guard = SafetyGuard(config=SafetyConfig(scratch_id_min=4900, scratch_id_max=4900))
    deleted: list[int] = []

    with guard.scratch_slot_session(delete_fn=deleted.append) as slot_id:
        assert slot_id == 4900
        # Simulate write_object marking the scratch slot occupied
        guard.mark_slot_occupied(slot_id)
        assert 4900 in guard.occupied_ids

    assert deleted == [4900]
    assert 4900 not in guard.occupied_ids
    # Slot is cleanly reusable after successful deletion
    with guard.scratch_slot_session(delete_fn=deleted.append) as slot_id_2:
        assert slot_id_2 == 4900

    # If delete_fn raises, occupied mark is conservatively preserved
    def _failing_delete(_slot: int) -> None:
        raise RuntimeError("hardware busy")

    with (
        pytest.raises(RuntimeError, match="hardware busy"),
        guard.scratch_slot_session(delete_fn=_failing_delete) as slot_id_3,
    ):
        guard.mark_slot_occupied(slot_id_3)

    assert 4900 in guard.occupied_ids


def test_config_defaults_toml_roundtrip_and_env_overrides(tmp_path: Path) -> None:
    cfg = load_config(path=tmp_path / "nonexistent.toml", env={})
    assert cfg.midi.port == "PC4"
    assert cfg.midi.sysex_device_id == 0
    assert cfg.midi.model == "pc4"
    assert cfg.audio.device == "Studio 68c"
    assert cfg.audio.input_channels == (3, 4)
    assert cfg.audio.sample_rate == "auto"
    assert cfg.safety.scratch_id_min == 4900
    assert cfg.safety.scratch_id_max == 4999
    assert cfg.safety.allow_overwrite_occupied is False

    toml_path = save_config(cfg, tmp_path / "config.toml")
    reloaded = load_config(path=toml_path, env={})
    assert reloaded == cfg

    overridden = load_config(
        path=toml_path,
        env={
            "KURZWEIL_MIDI_PORT": "PC4 USB",
            "KURZWEIL_SYSEX_DEVICE_ID": "2",
            "KURZWEIL_AUDIO_DEVICE": "BlackHole 2ch",
            "KURZWEIL_INPUT_CHANNELS": "1,2",
            "KURZWEIL_SAMPLE_RATE": "48000",
            "KURZWEIL_SCRATCH_RANGE": "4950-4980",
            "KURZWEIL_ALLOW_OVERWRITE_OCCUPIED": "true",
        },
    )
    assert overridden.midi.port == "PC4 USB"
    assert overridden.midi.sysex_device_id == 2
    assert overridden.audio.device == "BlackHole 2ch"
    assert overridden.audio.input_channels == (1, 2)
    assert overridden.audio.sample_rate == 48000
    assert overridden.safety.scratch_id_min == 4950
    assert overridden.safety.scratch_id_max == 4980
    assert overridden.safety.allow_overwrite_occupied is True

    assert parse_channel_spec("3") == (3,)
    assert parse_channel_spec("3,4") == (3, 4)
    with pytest.raises(ValueError):
        parse_channel_spec("0,1")
    with pytest.raises(ValueError):
        parse_channel_spec("3,3")
    assert isinstance(AppConfig(), AppConfig)
