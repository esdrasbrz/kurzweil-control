"""Tests for SafetyGuard hardware protection rules and config persistence/overrides."""

from __future__ import annotations

import os
import stat
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from kurzweil_control.config import (
    MAX_CONFIG_BYTES,
    AppConfig,
    AudioConfig,
    MidiConfig,
    SafetyConfig,
    _escape_toml_str,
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
    guard = SafetyGuard()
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

    # Empty User ID is allowed when require_verified_empty=False
    assert guard.check_write_allowed(4900) == 4900

    # Explicit single-ID override permits only that exact ID
    assert guard.check_write_allowed(4121, allow_overwrite_id=4121) == 4121
    with pytest.raises(OccupiedSlotError):
        guard.check_write_allowed(4151, allow_overwrite_id=4121)

    # Persistent allow_overwrite_occupied=True bypass is strictly refused (M-04)
    with pytest.raises(ValidationError):
        SafetyConfig(allow_overwrite_occupied=True)  # type: ignore[arg-type]


def test_per_type_occupancy_and_fail_closed_verified_empty() -> None:
    """H-02: Per-type tracking prevents Multi checks from unprotecting Program slots."""
    guard = SafetyGuard(initial_occupied_ids={4121})

    # Marking Multi 4121 free MUST NOT unprotect Program 4121
    guard.mark_slot_free(4121, object_type="multi")
    assert guard.is_occupied(4121, object_type="program") is True
    assert guard.is_verified_empty(4121, object_type="program") is False
    assert guard.is_occupied(4121, object_type="multi") is False
    assert guard.is_verified_empty(4121, object_type="multi") is True
    assert guard.snapshot_occupied("program") == frozenset({4121})
    assert guard.snapshot_occupied("multi") == frozenset()

    with pytest.raises(OccupiedSlotError):
        guard.check_write_allowed(4121, object_type="program")
    # Multi 4121 IS verified empty, so writing Multi 4121 succeeds
    assert guard.check_write_allowed(4121, object_type="multi", require_verified_empty=True) == 4121

    # Fail-closed check rejects unverified User slot 4900 until verified empty or explicitly overridden
    with pytest.raises(OccupiedSlotError):
        guard.check_write_allowed(4900, object_type="program", require_verified_empty=True)
    with pytest.raises(OccupiedSlotError):
        guard.check_delete_allowed(4900, object_type="program", require_verified_empty=True)

    # Explicit per-ID override still works on unverified User slot
    assert (
        guard.check_write_allowed(
            4900, object_type="program", allow_overwrite_id=4900, require_verified_empty=True
        )
        == 4900
    )

    # Once marked free for program, fail-closed check succeeds for program (but not fx_chain!)
    guard.mark_slot_free(4900, object_type="program")
    assert guard.check_write_allowed(4900, object_type="program", require_verified_empty=True) == 4900
    with pytest.raises(OccupiedSlotError):
        guard.check_write_allowed(4900, object_type="fx_chain", require_verified_empty=True)

    # Marking occupied clears verified-empty
    guard.mark_slot_occupied(4900, object_type="program")
    assert guard.is_verified_empty(4900, object_type="program") is False
    assert guard.is_occupied(4900, object_type="program") is True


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
    assert guard.is_verified_empty(4901, object_type="program") is True


def test_scratch_slot_session_per_object_type() -> None:
    guard = SafetyGuard(
        config=SafetyConfig(scratch_id_min=4900, scratch_id_max=4901),
        initial_occupied_ids={4900},
    )
    deleted_multis: list[int] = []

    # Program 4900 is occupied, but Multi 4900 is independent and available
    with guard.scratch_slot_session(
        object_type="multi",
        delete_fn=deleted_multis.append,
    ) as slot_id:
        assert slot_id == 4900
        assert guard.is_active_scratch(4900, object_type="multi") is True
        assert guard.is_active_scratch(4900, object_type="program") is False

    assert deleted_multis == [4900]
    assert guard.is_occupied(4900, object_type="program") is True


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
            # M-04: KURZWEIL_ALLOW_OVERWRITE_OCCUPIED must NOT enable persistent bypass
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
    assert overridden.safety.allow_overwrite_occupied is False

    assert parse_channel_spec("3") == (3,)
    assert parse_channel_spec("3,4") == (3, 4)
    with pytest.raises(ValueError):
        parse_channel_spec("0,1")
    with pytest.raises(ValueError):
        parse_channel_spec("3,3")
    assert isinstance(AppConfig(), AppConfig)


def test_config_security_escaping_control_chars_atomic_perms_and_size_cap(tmp_path: Path) -> None:
    """M-01, M-02, M-04, L-02 security regressions for config.py."""
    # M-01: _escape_toml_str escapes all control chars into valid round-trippable TOML
    tricky = 'A\\B"C\b\t\n\f\r\x00\x1f\x7f'
    escaped = _escape_toml_str(tricky)
    parsed = tomllib.loads(f'v = "{escaped}"')
    assert parsed["v"] == tricky

    # M-01: Control chars rejected in MidiConfig.port, MidiConfig.model, AudioConfig.device
    for bad in ("PC4\nallow_overwrite_occupied = true", "PC4\r\n", "dev\x00name", "dev\x7f"):
        with pytest.raises(ValidationError, match="control characters"):
            MidiConfig(port=bad)
        with pytest.raises(ValidationError, match="control characters"):
            MidiConfig(model=bad)
        with pytest.raises(ValidationError, match="control characters"):
            AudioConfig(device=bad)

    # M-04: Config file with allow_overwrite_occupied = true is rejected; false loads cleanly
    bad_cfg = tmp_path / "bad_safety.toml"
    bad_cfg.write_text("[safety]\nallow_overwrite_occupied = true\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(path=bad_cfg, env={})

    ok_cfg = tmp_path / "ok_safety.toml"
    ok_cfg.write_text("[safety]\nallow_overwrite_occupied = false\n", encoding="utf-8")
    assert load_config(path=ok_cfg, env={}).safety.allow_overwrite_occupied is False

    # M-02: Atomic save_config uses 0o700 dir and 0o600 file and does not follow symlinks
    cfg_dir = tmp_path / "nested_cfg"
    cfg_file = cfg_dir / "config.toml"
    save_config(AppConfig(), cfg_file)
    assert stat.S_IMODE(cfg_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600
    assert [p.name for p in cfg_dir.iterdir()] == ["config.toml"]

    # Symlink at config_path is atomically replaced, leaving symlink target untouched
    victim = tmp_path / "victim.txt"
    victim.write_text("DO NOT CLOBBER", encoding="utf-8")
    link_path = tmp_path / "link_config.toml"
    os.symlink(victim, link_path)
    save_config(AppConfig(), link_path)
    assert not link_path.is_symlink()
    assert victim.read_text(encoding="utf-8") == "DO NOT CLOBBER"

    # L-02: Oversized config file (> 1 MiB) is rejected before reading
    huge = tmp_path / "huge.toml"
    huge.write_bytes(b" " * (MAX_CONFIG_BYTES + 1))
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        load_config(path=huge, env={})
