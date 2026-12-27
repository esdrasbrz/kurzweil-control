"""Offline unit tests for Typer CLI (`kurzweil`) and MCP Server (`kurzweil-mcp`)."""

from __future__ import annotations

import asyncio
import json
import struct
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

import kurzweil_control.cli as cli_mod
import kurzweil_control.mcp_server as mcp_mod
from kurzweil_control.audio.capture import AudioCaptureEngine, AudioPermissionError, CapturedAudio
from kurzweil_control.audio.devices import AudioDeviceInfo, ChannelMeterResult, InputProbeResult
from kurzweil_control.cloning.isolate import CloningDependencyError
from kurzweil_control.config import AppConfig
from kurzweil_control.midi.transport import MockMidiTransport
from kurzweil_control.models.fm import FmPatch
from kurzweil_control.protocol.bitstream import build_pc4_frame, pack_7bit_lsb
from kurzweil_control.protocol.dx7_fm import encode_vced, encode_vmem
from kurzweil_control.protocol.pc4 import PC4Adapter
from kurzweil_control.protocol.pc4_opcodes import (
    PC4_SYSEX_PREFIX,
    PC4ControlCommand,
    PC4MasterSection,
    PC4MultiSection,
    PC4ObjectManagerCommand,
    PC4ProgramSection,
    PC4SectionCommand,
    PC4Status,
    decode_u14_be,
    encode_ascii_name,
    encode_u14_be,
)
from kurzweil_control.protocol.safety import (
    FactoryOverwriteError,
    OccupiedSlotError,
    SafetyGuard,
    SafetyViolationError,
)

runner = CliRunner()

UDI_PC4_REPLY = bytes(
    [0xF0, 0x7E, 0x00, 0x06, 0x02, 0x07, 0x46, 0x00, 0x01, 0x00, 0x34, 0x2E, 0x34, 0x36, 0xF7]
)


def _make_tone(freq_hz: float = 261.6256, sr: int = 48000, dur_s: float = 0.45, amp: float = 0.25) -> np.ndarray:
    """Generate a deterministic stereo float32 tone with short onset margin and envelope."""
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    env = np.minimum(1.0, t / 0.015) * np.exp(-2.0 * np.maximum(0.0, t - 0.05))
    sig = amp * env * (
        np.sin(2.0 * np.pi * freq_hz * t)
        + 0.35 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
        + 0.15 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t)
    )
    # Prepend 20 ms of tiny noise floor so onset detector & SNR behave cleanly
    pre = np.random.default_rng(7).normal(0.0, 1e-4, size=(int(sr * 0.02), 2)).astype(np.float32)
    stereo = np.column_stack([sig, sig * 0.95]).astype(np.float32)
    return np.concatenate([pre, stereo], axis=0)


def _make_section_reply(
    cmd: int,
    obj_id: int,
    mode_or_ch: int,
    section: int,
    sub_idx: int,
    status: int,
    *,
    name: str | None = None,
    payload_8bit: bytes = b"",
    device_id: int = 0,
) -> bytes:
    id_hi, id_lo = encode_u14_be(obj_id)
    body = bytearray([id_hi, id_lo, mode_or_ch, section, sub_idx, status])
    if status == PC4Status.OK:
        if name is not None:
            body.extend(encode_ascii_name(name))
        if payload_8bit:
            body.extend(pack_7bit_lsb(payload_8bit))
    return build_pc4_frame(device_id, cmd, bytes(body))


def _make_channel_table_payload() -> bytes:
    buf = bytearray(130)
    progs = [1, 4121, 4151] + [43] * 13
    for ch, pid in enumerate(progs):
        off = 2 + ch * 8
        struct.pack_into(">H", buf, off, pid)
        buf[off + 3] = 64  # pan
        buf[off + 4] = 100  # vol
    return bytes(buf)


class FakePC4Hardware:
    """In-memory deterministic PC4 responder wired to MockMidiTransport."""

    def __init__(self) -> None:
        self.transport = MockMidiTransport()
        self.programs: dict[int, tuple[str, bytes]] = {
            1: ("Concert Grand", b"\x01\x02\x03\x04" * 8),
            43: ("Classic EP", b"\x05\x06\x07\x08" * 8),
            128: ("Warm Saw Pad", b"\x09\x0a\x0b\x0c" * 8),
            4121: ("Funkensteinz'AHP", b"\x11\x22\x33\x44" * 8),
            4151: ("Hybrid Synbrass", b"\x55\x66\x77\x88" * 8),
        }
        self.multis: dict[int, tuple[str, bytes]] = {
            1: ("Stage Split", b"\x21\x22\x23\x24" * 8),
            4096: ("Live Rig", b"\x31\x32\x33\x34" * 8),
        }
        self.fx_chains: dict[int, tuple[str, bytes]] = {
            1: ("Warm Hall", b"\x41\x42\x43\x44" * 6),
        }
        self.active_channel = 0
        self.transport.add_responder(self._respond)

    def _respond(self, raw: bytes) -> bytes | None:
        # Universal Device Inquiry
        if raw == bytes([0xF0, 0x7E, 0x7F, 0x06, 0x01, 0xF7]):
            return UDI_PC4_REPLY

        if not raw.startswith(PC4_SYSEX_PREFIX) or len(raw) < 7:
            return None

        dev_id = raw[4]
        cmd = raw[5]

        # GET_CHANNEL
        if cmd == int(PC4ControlCommand.GET_CHANNEL):
            return build_pc4_frame(dev_id, cmd, bytes([0, 0, 0, 0, 0, self.active_channel]))

        # Dump_Send (commit_edit_buffer_program: cmd=0x02, flag=0x11, 20-byte ASCII name)
        if len(raw) > 13 and cmd == int(PC4SectionCommand.PROGRAM):
            obj_id = decode_u14_be(raw[6], raw[7])
            flag = raw[11]
            if flag == int(PC4ProgramSection.WRITE_COMMIT):
                name_bytes = raw[12:32] if len(raw) >= 33 else b"SAVED"
                pname = name_bytes.decode("ascii", errors="ignore").rstrip("\x00 ")
                self.programs[obj_id] = (pname or "SAVED", b"\xCC" * 32)
            return None

        # Dump_Request (13-byte frames)
        if len(raw) == 13 and cmd in (
            int(PC4SectionCommand.MASTER),
            int(PC4SectionCommand.PROGRAM),
            int(PC4SectionCommand.MULTI),
            int(PC4SectionCommand.FX_CHAIN),
        ):
            obj_id = decode_u14_be(raw[6], raw[7])
            moc = raw[8]
            section = raw[9]
            sub_idx = raw[10]

            if cmd == int(PC4SectionCommand.MASTER):
                if section == int(PC4MasterSection.CHANNEL_VOL_PAN_PROG):
                    return _make_section_reply(
                        cmd, obj_id, moc, section, sub_idx, PC4Status.OK,
                        payload_8bit=_make_channel_table_payload(), device_id=dev_id,
                    )
                return _make_section_reply(
                    cmd, obj_id, moc, section, sub_idx, PC4Status.OK,
                    payload_8bit=b"\x00" * 66, device_id=dev_id,
                )

            if cmd == int(PC4SectionCommand.PROGRAM):
                # Edit Buffer read (moc in 0..15)
                if moc <= 15:
                    return _make_section_reply(
                        cmd, 1, moc, section, sub_idx, PC4Status.OK,
                        name="Concert Grand" if section == int(PC4ProgramSection.COMMON) else None,
                        payload_8bit=b"\xAA" * 16, device_id=dev_id,
                    )
                if obj_id not in self.programs:
                    return _make_section_reply(
                        cmd, obj_id, moc, section, sub_idx, PC4Status.NOT_FOUND, device_id=dev_id
                    )
                pname, pdata = self.programs[obj_id]
                return _make_section_reply(
                    cmd, obj_id, moc, section, sub_idx, PC4Status.OK,
                    name=pname if section == int(PC4ProgramSection.COMMON) else None,
                    payload_8bit=pdata, device_id=dev_id,
                )

            if cmd == int(PC4SectionCommand.MULTI):
                if obj_id not in self.multis:
                    return _make_section_reply(
                        cmd, obj_id, moc, section, sub_idx, PC4Status.NOT_FOUND, device_id=dev_id
                    )
                mname, mdata = self.multis[obj_id]
                return _make_section_reply(
                    cmd, obj_id, moc, section, sub_idx, PC4Status.OK,
                    name=mname if section == int(PC4MultiSection.BASE) else None,
                    payload_8bit=mdata, device_id=dev_id,
                )

            if cmd == int(PC4SectionCommand.FX_CHAIN):
                if obj_id not in self.fx_chains:
                    return _make_section_reply(
                        cmd, obj_id, moc, section, sub_idx, PC4Status.NOT_FOUND, device_id=dev_id
                    )
                fname, fdata = self.fx_chains[obj_id]
                return _make_section_reply(
                    cmd, obj_id, moc, section, sub_idx, PC4Status.OK,
                    name=fname if section == 0 else None,
                    payload_8bit=fdata, device_id=dev_id,
                )

        return None

    def object_manager_frames(self) -> list[bytes]:
        return [
            m for m in self.transport.sent_messages
            if m.startswith(PC4_SYSEX_PREFIX) and len(m) > 5 and m[5] == int(PC4ObjectManagerCommand.TX)
        ]


class FakeCaptureEngine:
    """Drop-in mock for AudioCaptureEngine capturing calls and returning deterministic stereo audio."""

    def __init__(
        self,
        device: str | int | None,
        input_channels: Any,
        sample_rate: Any = "auto",
        *,
        recorder_log: list[dict[str, Any]],
        tone_freq: float = 261.6256,
    ) -> None:
        self.device = device
        self.input_channels = tuple(input_channels) if not isinstance(input_channels, str) else tuple(
            int(x) for x in input_channels.split(",")
        )
        self.sample_rate = 48000 if sample_rate == "auto" else int(sample_rate)
        self._log = recorder_log
        self._tone_freq = tone_freq

    def _make_captured(self, hold_s: float, metadata: dict[str, Any] | None = None) -> CapturedAudio:
        samples = _make_tone(freq_hz=self._tone_freq, sr=self.sample_rate, dur_s=0.45)
        return CapturedAudio(
            samples=samples,
            sample_rate=self.sample_rate,
            device_name=str(self.device or "Studio 68c"),
            input_channels=self.input_channels,
            noise_floor_dbfs=-78.0,
            peak_dbfs=-8.5,
            rms_dbfs=-15.2,
            snr_db=62.8,
            clipping=False,
            low_snr=False,
            warnings=[],
            midi_trigger_offset_s=0.02,
            hold_s=hold_s,
            metadata=dict(metadata or {}),
        )

    def record_duration(self, duration_s: float, **kwargs: Any) -> CapturedAudio:
        self._log.append(
            {
                "kind": "record_duration",
                "device": self.device,
                "input_channels": self.input_channels,
                "sample_rate": self.sample_rate,
                "duration_s": duration_s,
            }
        )
        return self._make_captured(duration_s, kwargs.get("metadata"))

    def record_with_midi(self, midi_trigger_fn: Any, hold_s: float, **kwargs: Any) -> CapturedAudio:
        self._log.append(
            {
                "kind": "record_with_midi",
                "device": self.device,
                "input_channels": self.input_channels,
                "sample_rate": self.sample_rate,
                "hold_s": hold_s,
            }
        )
        midi_trigger_fn()
        return self._make_captured(hold_s, kwargs.get("metadata"))


@pytest.fixture()
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Isolate config file, MCP workspace root, and patch MIDI adapter & CoreAudio hooks."""
    cfg_file = tmp_path / "config.toml"
    monkeypatch.setenv("KURZWEIL_CONFIG", str(cfg_file))
    monkeypatch.setenv("KURZWEIL_MCP_ROOT", str(tmp_path))

    hw = FakePC4Hardware()
    capture_log: list[dict[str, Any]] = []
    adapter_calls: list[dict[str, Any]] = []

    @contextmanager
    def _fake_open_adapter(
        midi_port: str | None = None,
        *,
        sysex_id: int | None = None,
        config: AppConfig | None = None,
    ) -> Iterator[PC4Adapter]:
        cfg = config or AppConfig()
        dev_id = cfg.midi.sysex_device_id if sysex_id is None else sysex_id
        adapter_calls.append({"midi_port": midi_port or cfg.midi.port, "sysex_id": dev_id})
        safety = SafetyGuard(config=cfg.safety)
        yield PC4Adapter(hw.transport, device_id=dev_id, safety=safety)

    def _fake_capture_engine(
        device: str | int | None,
        input_channels: Any,
        sample_rate: Any = "auto",
    ) -> AudioCaptureEngine:
        return FakeCaptureEngine(
            device, input_channels, sample_rate, recorder_log=capture_log
        )  # type: ignore[return-value]

    fake_devices = [
        AudioDeviceInfo(
            index=2,
            name="Studio 68c",
            hostapi="Core Audio",
            max_input_channels=6,
            max_output_channels=6,
            default_samplerate=48000.0,
            is_default_input=True,
            input_channel_labels={
                1: "Mic/Inst/Line 1",
                2: "Mic/Inst/Line 2",
                3: "Mic/Line 3",
                4: "Mic/Line 4",
                5: "S/PDIF In Left",
                6: "S/PDIF In Right",
            },
        )
    ]

    fake_probe = InputProbeResult(
        device_name="Studio 68c",
        sample_rate=48000,
        channels=[
            ChannelMeterResult(channel=1, label="Mic/Inst/Line 1", noise_floor_dbfs=-80.0, peak_dbfs=-76.0, rms_dbfs=-79.0, snr_db=1.0, active=False),
            ChannelMeterResult(channel=2, label="Mic/Inst/Line 2", noise_floor_dbfs=-80.0, peak_dbfs=-77.0, rms_dbfs=-79.5, snr_db=0.5, active=False),
            ChannelMeterResult(channel=3, label="Mic/Line 3", noise_floor_dbfs=-79.0, peak_dbfs=-10.0, rms_dbfs=-18.0, snr_db=61.0, active=True),
            ChannelMeterResult(channel=4, label="Mic/Line 4", noise_floor_dbfs=-79.0, peak_dbfs=-10.5, rms_dbfs=-18.5, snr_db=60.5, active=True),
        ],
        recommended_channels=(3, 4),
        warnings=[],
    )

    # Patch CLI hooks
    monkeypatch.setattr(cli_mod, "open_adapter", _fake_open_adapter)
    monkeypatch.setattr(cli_mod, "create_capture_engine", _fake_capture_engine)
    monkeypatch.setattr(cli_mod, "_list_audio_devices_hook", lambda input_only=False: fake_devices)
    monkeypatch.setattr(cli_mod, "_probe_inputs_hook", lambda *a, **kw: fake_probe)

    # Patch MCP hooks
    monkeypatch.setattr(mcp_mod, "_open_adapter", _fake_open_adapter)
    monkeypatch.setattr(mcp_mod, "_create_capture_engine", _fake_capture_engine)
    monkeypatch.setattr(mcp_mod, "_list_audio_devices", lambda input_only=False: fake_devices)
    monkeypatch.setattr(mcp_mod, "_probe_inputs", lambda *a, **kw: fake_probe)

    # Eliminate real wall-clock sleep in MidiPlayer during unit tests
    orig_player_init = cli_mod.MidiPlayer.__init__

    def _fast_player_init(self: Any, transport: Any, *, sleep_fn: Any = None) -> None:
        orig_player_init(self, transport, sleep_fn=lambda _s: None)

    monkeypatch.setattr(cli_mod.MidiPlayer, "__init__", _fast_player_init)

    return {
        "hw": hw,
        "capture_log": capture_log,
        "adapter_calls": adapter_calls,
        "config_file": cfg_file,
        "tmp_path": tmp_path,
    }


# ---------------------------------------------------------------------------
# CLI Help & Config Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["config", "--help"],
        ["mode", "--help"],
        ["program", "--help"],
        ["multi", "--help"],
        ["fx", "--help"],
        ["edit", "--help"],
        ["scratch", "--help"],
        ["fm", "--help"],
        ["play", "--help"],
        ["audio", "--help"],
        ["clone", "--help"],
        ["protocol", "--help"],
    ],
)
def test_cli_help_commands(args: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("KURZWEIL_CONFIG", str(tmp_path / "config.toml"))
    result = runner.invoke(cli_mod.app, args)
    assert result.exit_code == 0, result.output


def test_cli_config_set_and_show(isolated_env: dict[str, Any]) -> None:
    res = runner.invoke(
        cli_mod.app,
        [
            "config",
            "set",
            "--audio-device",
            "Studio 68c",
            "--input-channels",
            "3,4",
            "--midi-port",
            "PC4",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["config"]["audio"]["device"] == "Studio 68c"
    assert data["config"]["audio"]["input_channels"] == [3, 4]
    assert data["config"]["midi"]["port"] == "PC4"
    assert isolated_env["config_file"].is_file()

    show_res = runner.invoke(cli_mod.app, ["config", "show", "--json"])
    assert show_res.exit_code == 0, show_res.output
    shown = json.loads(show_res.stdout)
    assert shown["config"]["audio"]["input_channels"] == [3, 4]


# ---------------------------------------------------------------------------
# CLI Status, Mode, Program, Multi, FX, Edit, FM Tests
# ---------------------------------------------------------------------------


def test_cli_status_json_and_rich(isolated_env: dict[str, Any]) -> None:
    res = runner.invoke(cli_mod.app, ["status", "--json"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["identity"]["model"] == "PC4"
    assert data["identity"]["firmware"] == "4.46"
    assert data["active_channel"] == 0
    assert len(data["channels"]) == 16
    assert data["channels"][1]["program_id"] == 4121
    assert data["channels"][1]["is_user"] is True

    rich_res = runner.invoke(cli_mod.app, ["status"])
    assert rich_res.exit_code == 0, rich_res.output
    assert "PC4" in rich_res.stdout
    assert "4121" in rich_res.stdout


def test_cli_mode_program_multi_fx(isolated_env: dict[str, Any]) -> None:
    hw: FakePC4Hardware = isolated_env["hw"]

    r1 = runner.invoke(cli_mod.app, ["mode", "program", "--json"])
    assert r1.exit_code == 0, r1.output
    assert json.loads(r1.stdout)["mode"] == "program"

    r2 = runner.invoke(cli_mod.app, ["mode", "multi", "--json"])
    assert r2.exit_code == 0, r2.output
    assert json.loads(r2.stdout)["mode"] == "multi"

    r3 = runner.invoke(cli_mod.app, ["program", "select", "43", "--channel", "2", "--json"])
    assert r3.exit_code == 0, r3.output
    assert bytes([0xB2, 32, 0]) in hw.transport.sent_messages
    assert bytes([0xC2, 43]) in hw.transport.sent_messages

    r4 = runner.invoke(cli_mod.app, ["program", "read", "4121", "--json"])
    assert r4.exit_code == 0, r4.output
    assert json.loads(r4.stdout)["name"] == "Funkensteinz'AHP"

    r5 = runner.invoke(cli_mod.app, ["program", "list", "--start", "4120", "--end", "4152", "--user-only", "--json"])
    assert r5.exit_code == 0, r5.output
    listed = json.loads(r5.stdout)
    assert [item["id"] for item in listed] == [4121, 4151]

    r6 = runner.invoke(cli_mod.app, ["multi", "select", "4096", "--json"])
    assert r6.exit_code == 0, r6.output

    r7 = runner.invoke(cli_mod.app, ["multi", "read", "1", "--json"])
    assert r7.exit_code == 0, r7.output
    assert json.loads(r7.stdout)["name"] == "Stage Split"

    r8 = runner.invoke(cli_mod.app, ["multi", "list", "--start", "1", "--end", "2", "--json"])
    assert r8.exit_code == 0, r8.output
    assert json.loads(r8.stdout)[0]["id"] == 1

    r9 = runner.invoke(cli_mod.app, ["fx", "read", "1", "--json"])
    assert r9.exit_code == 0, r9.output
    assert json.loads(r9.stdout)["name"] == "Warm Hall"


def test_cli_edit_and_fm_import(isolated_env: dict[str, Any]) -> None:
    hw: FakePC4Hardware = isolated_env["hw"]

    # Dotted space.sub.page.param format -> 7 NRPN CC messages
    hw.transport.clear_history()
    r1 = runner.invoke(cli_mod.app, ["edit", "set", "--path", "11.0.0.6", "--value", "1", "--channel", "0", "--json"])
    assert r1.exit_code == 0, r1.output
    assert len(hw.transport.sent_messages) == 7
    assert hw.transport.sent_messages[0] == bytes([0xB0, 110, 11])

    # CC command
    r2 = runner.invoke(cli_mod.app, ["edit", "cc", "74", "96", "--channel", "1", "--json"])
    assert r2.exit_code == 0, r2.output
    assert bytes([0xB1, 74, 96]) in hw.transport.sent_messages

    # Read volatile Edit Buffer
    r3 = runner.invoke(cli_mod.app, ["edit", "read", "--channel", "0", "--json"])
    assert r3.exit_code == 0, r3.output
    assert json.loads(r3.stdout)["name"] == "Concert Grand"

    # Import valid DX7 VCED .syx
    syx_path = isolated_env["tmp_path"] / "test_ep.syx"
    patch = FmPatch.init_sine(name="TEST EP")
    syx_path.write_bytes(encode_vced(patch))
    r4 = runner.invoke(cli_mod.app, ["fm", "import-dx7", str(syx_path), "--json"])
    assert r4.exit_code == 0, r4.output
    info = json.loads(r4.stdout)
    assert info["format"] == "VCED"
    assert info["voice_count"] == 1
    assert info["voices"][0]["name"] == "TEST EP"


# ---------------------------------------------------------------------------
# CLI Play + Synchronized Studio 68c L/R Audio Recording & Audio Discovery
# ---------------------------------------------------------------------------


def test_cli_play_and_record_with_studio_68c_channels(isolated_env: dict[str, Any]) -> None:
    out_wav = isolated_env["tmp_path"] / "c4_take.wav"
    res = runner.invoke(
        cli_mod.app,
        [
            "play",
            "note",
            "C4",
            "--velocity",
            "90",
            "--duration",
            "0.4",
            "--audio-device",
            "Studio 68c",
            "--input-channels",
            "3,4",
            "--record",
            str(out_wav),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert out_wav.is_file()
    assert data["recording"]["device_name"] == "Studio 68c"
    assert data["recording"]["input_channels"] == [3, 4]
    assert data["recording"]["snr_db"] > 50.0
    assert isolated_env["capture_log"][-1]["device"] == "Studio 68c"
    assert isolated_env["capture_log"][-1]["input_channels"] == (3, 4)

    # Chord + record
    chord_wav = isolated_env["tmp_path"] / "chord.wav"
    res_chord = runner.invoke(
        cli_mod.app,
        [
            "play",
            "chord",
            "C4",
            "E4",
            "G4",
            "--audio-device",
            "Studio 68c",
            "--input-channels",
            "3,4",
            "--record",
            str(chord_wav),
            "--json",
        ],
    )
    assert res_chord.exit_code == 0, res_chord.output
    assert chord_wav.is_file()

    # Sweep (MIDI-only)
    res_sweep = runner.invoke(
        cli_mod.app,
        ["play", "sweep", "--kind", "cc", "--cc", "74", "--steps", "4", "--duration", "0.2", "--json"],
    )
    assert res_sweep.exit_code == 0, res_sweep.output


def test_cli_audio_devices_probe_and_record(isolated_env: dict[str, Any]) -> None:
    r1 = runner.invoke(cli_mod.app, ["audio", "devices", "--json"])
    assert r1.exit_code == 0, r1.output
    devs = json.loads(r1.stdout)
    assert devs[0]["name"] == "Studio 68c"
    assert devs[0]["input_channel_labels"]["3"] == "Mic/Line 3"

    r2 = runner.invoke(cli_mod.app, ["audio", "probe-inputs", "--audio-device", "Studio 68c", "--json"])
    assert r2.exit_code == 0, r2.output
    probe = json.loads(r2.stdout)
    assert probe["recommended_channels"] == [3, 4]

    rec_wav = isolated_env["tmp_path"] / "direct.wav"
    r3 = runner.invoke(
        cli_mod.app,
        [
            "audio",
            "record",
            str(rec_wav),
            "--duration",
            "0.2",
            "--audio-device",
            "Studio 68c",
            "--input-channels",
            "3,4",
            "--json",
        ],
    )
    assert r3.exit_code == 0, r3.output
    assert rec_wav.is_file()


# ---------------------------------------------------------------------------
# Mandatory Hardware Safety Refusal Tests (CLI)
# ---------------------------------------------------------------------------


def test_cli_safety_refuses_factory_and_occupied_user_slots(isolated_env: dict[str, Any]) -> None:
    hw: FakePC4Hardware = isolated_env["hw"]

    # 1. Refuse saving to Factory ID (< 4096) — zero 0x5A write frames sent!
    hw.transport.clear_history()
    r_fac = runner.invoke(cli_mod.app, ["scratch", "save-as", "program", "BAD", "--slot", "100"])
    assert r_fac.exit_code != 0
    assert hw.object_manager_frames() == []

    # 2. Refuse overwriting occupied User slot 4121 without --allow-overwrite-id
    hw.transport.clear_history()
    r_occ = runner.invoke(cli_mod.app, ["scratch", "save-as", "program", "BAD", "--slot", "4121"])
    assert r_occ.exit_code != 0
    assert hw.object_manager_frames() == []

    # 3. Refuse deleting Factory ID (< 4096)
    hw.transport.clear_history()
    r_del_fac = runner.invoke(cli_mod.app, ["scratch", "delete", "program", "43"])
    assert r_del_fac.exit_code != 0
    assert hw.object_manager_frames() == []

    # 4. Refuse deleting occupied User slot 4151 without --allow-overwrite-id
    hw.transport.clear_history()
    r_del_occ = runner.invoke(cli_mod.app, ["scratch", "delete", "program", "4151"])
    assert r_del_occ.exit_code != 0
    assert hw.object_manager_frames() == []

    # 5. Auto-allocate verified-empty scratch slot in 4900..4999 (commits via cmd=0x02 flag=0x11)
    hw.transport.clear_history()
    r_auto = runner.invoke(cli_mod.app, ["scratch", "save-as", "program", "SCRATCH_OK", "--json"])
    assert r_auto.exit_code == 0, r_auto.output
    saved = json.loads(r_auto.stdout)
    assert saved["slot"] == 4900
    assert saved["verified"] is True
    assert saved["selected"] is True
    assert hw.programs[4900][0] == "SCRATCH_OK"

    # 6. Explicit --allow-overwrite-id matching occupied User slot 4121 succeeds
    hw.transport.clear_history()
    r_allow = runner.invoke(
        cli_mod.app,
        ["scratch", "save-as", "program", "OVERRIDE", "--slot", "4121", "--allow-overwrite-id", "4121", "--json"],
    )
    assert r_allow.exit_code == 0, r_allow.output
    assert hw.programs[4121][0] == "OVERRIDE"


# ---------------------------------------------------------------------------
# CLI Closed-Loop Cloning Workflow Tests
# ---------------------------------------------------------------------------


def test_cli_clone_full_workflow(isolated_env: dict[str, Any]) -> None:
    tmp = isolated_env["tmp_path"]
    target_wav = tmp / "target_synth.wav"
    sf.write(str(target_wav), _make_tone(261.6256, 48000, 0.45), 48000, subtype="FLOAT")
    session_dir = tmp / "session_cli"

    # clone start
    r_start = runner.invoke(
        cli_mod.app,
        [
            "clone",
            "start",
            str(target_wav),
            "--start",
            "0:00",
            "--end",
            "0:00.45",
            "--instrument",
            "synth",
            "--session-dir",
            str(session_dir),
            "--audio-device",
            "Studio 68c",
            "--input-channels",
            "3,4",
            "--json",
        ],
    )
    assert r_start.exit_code == 0, r_start.output
    assert (session_dir / "session.json").is_file()

    # clone audition
    r_aud = runner.invoke(
        cli_mod.app,
        ["clone", "audition", "--session", str(session_dir), "--programs", "1,43", "--json"],
    )
    assert r_aud.exit_code == 0, r_aud.output
    aud = json.loads(r_aud.stdout)
    assert len(aud["ranked"]) == 2

    # clone iterate
    r_iter = runner.invoke(
        cli_mod.app,
        [
            "clone",
            "iterate",
            "--session",
            str(session_dir),
            "--param",
            "cutoff=80",
            "--param",
            "reverb_mix=20",
            "--json",
        ],
    )
    assert r_iter.exit_code == 0, r_iter.output
    it = json.loads(r_iter.stdout)
    assert Path(it["artifacts"]["ab_wav"]).is_file()
    assert Path(it["artifacts"]["compare_png"]).is_file()
    assert Path(it["artifacts"]["metrics_json"]).is_file()

    # clone optimize
    r_opt = runner.invoke(
        cli_mod.app,
        [
            "clone",
            "optimize",
            "--session",
            str(session_dir),
            "--params",
            "cutoff:40:100:70",
            "--method",
            "coordinate",
            "--trials",
            "3",
            "--json",
        ],
    )
    assert r_opt.exit_code == 0, r_opt.output
    opt = json.loads(r_opt.stdout)
    assert opt["optimization"]["num_trials"] <= 3
    assert Path(opt["best_artifacts"]["ab_wav"]).is_file()

    # clone verify
    r_ver = runner.invoke(
        cli_mod.app,
        [
            "clone",
            "verify",
            "--session",
            str(session_dir),
            "--notes",
            "C4",
            "--velocities",
            "55,110",
            "--duration",
            "0.2",
            "--json",
        ],
    )
    assert r_ver.exit_code == 0, r_ver.output
    ver = json.loads(r_ver.stdout)
    assert len(ver["cells"]) == 2


# ---------------------------------------------------------------------------
# MCP Server Tool Registration & Invocation Tests
# ---------------------------------------------------------------------------


EXPECTED_MCP_TOOLS = {
    "kurzweil_status",
    "kurzweil_list_audio_devices",
    "kurzweil_probe_audio_inputs",
    "kurzweil_set_mode",
    "kurzweil_select_program",
    "kurzweil_select_multi",
    "kurzweil_read_object",
    "kurzweil_list_objects",
    "kurzweil_edit_param",
    "kurzweil_send_cc",
    "kurzweil_import_dx7",
    "kurzweil_scratch_save_as",
    "kurzweil_scratch_delete",
    "kurzweil_play_and_record",
    "kurzweil_clone_start",
    "kurzweil_clone_iterate",
    "kurzweil_clone_compare",
    "kurzweil_clone_optimize",
    "kurzweil_clone_auto",
}


def test_mcp_tool_registration() -> None:
    tools = asyncio.run(mcp_mod.mcp.list_tools())
    registered = {t.name for t in tools}
    assert EXPECTED_MCP_TOOLS.issubset(registered), f"Missing MCP tools: {EXPECTED_MCP_TOOLS - registered}"


def test_mcp_core_tools_and_protocol_call(isolated_env: dict[str, Any]) -> None:
    hw: FakePC4Hardware = isolated_env["hw"]

    # Invoke through MCP protocol dispatcher (call_tool)
    status_res = asyncio.run(mcp_mod.mcp.call_tool("kurzweil_status", {}))
    assert not status_res.is_error
    payload = status_res.structured_content
    assert payload is not None
    assert payload["identity"]["model"] == "PC4"
    assert payload["identity"]["firmware"] == "4.46"

    # Audio device listing & probing
    devs = mcp_mod.kurzweil_list_audio_devices(input_only=True)
    assert devs["count"] == 1
    assert devs["devices"][0]["name"] == "Studio 68c"

    probe = mcp_mod.kurzweil_probe_audio_inputs(audio_device="Studio 68c")
    assert probe["recommended_channels"] == [3, 4]

    # Mode, selection, read, list
    assert mcp_mod.kurzweil_set_mode("program")["mode"] == "program"
    assert mcp_mod.kurzweil_select_program(43, channel=0)["program_id"] == 43
    assert mcp_mod.kurzweil_select_multi(1)["multi_id"] == 1
    assert mcp_mod.kurzweil_read_object("program", 4121)["name"] == "Funkensteinz'AHP"
    assert mcp_mod.kurzweil_read_object("multi", 1)["name"] == "Stage Split"
    assert mcp_mod.kurzweil_read_object("fx_chain", 1)["name"] == "Warm Hall"
    listed = mcp_mod.kurzweil_list_objects("program", id_start=4120, id_end=4155, user_only=True)
    assert [o["object_id"] for o in listed["objects"]] == [4121, 4151]

    # Live Edit Buffer NRPN & CC & DX7 import
    hw.transport.clear_history()
    edit_out = mcp_mod.kurzweil_edit_param("11.0.0.6", 1, channel=0)
    assert edit_out["mode"] == "nrpn"
    assert len(hw.transport.sent_messages) == 7

    cc_out = mcp_mod.kurzweil_send_cc(74, 100, channel=0)
    assert cc_out == {"cc": 74, "value": 100, "channel": 0}
    assert bytes([0xB0, 74, 100]) in hw.transport.sent_messages

    syx_path = isolated_env["tmp_path"] / "mcp_dx7.syx"
    syx_path.write_bytes(encode_vced(FmPatch.init_sine(name="MCP FM")))
    dx7_out = mcp_mod.kurzweil_import_dx7(str(syx_path))
    assert dx7_out["format"] == "VCED"
    assert dx7_out["voices"][0]["name"] == "MCP FM"


def test_mcp_safety_refusals_and_scratch_slots(isolated_env: dict[str, Any]) -> None:
    hw: FakePC4Hardware = isolated_env["hw"]

    # Factory ID unconditionally refused
    hw.transport.clear_history()
    with pytest.raises(FactoryOverwriteError):
        mcp_mod.kurzweil_scratch_save_as("program", "NOPE", slot=10)
    with pytest.raises(FactoryOverwriteError):
        mcp_mod.kurzweil_scratch_delete("program", 10)
    assert hw.object_manager_frames() == []

    # Occupied User slot 4121 / 4151 refused without allow_overwrite_id
    with pytest.raises(OccupiedSlotError):
        mcp_mod.kurzweil_scratch_save_as("program", "NOPE", slot=4121)
    with pytest.raises(OccupiedSlotError):
        mcp_mod.kurzweil_scratch_delete("program", 4151)
    assert hw.object_manager_frames() == []

    # Auto-allocation in scratch range 4900..4999 works (and commits + verifies + selects)
    saved = mcp_mod.kurzweil_scratch_save_as("program", "AI_TMP")
    assert saved["slot"] == 4900
    assert saved["saved"] is True
    assert saved["verified"] is True
    assert saved["selected"] is True
    assert 4900 in hw.programs

    # Delete verified-empty / scratch slot works (allow_overwrite_id required since 4900 now exists)
    deleted = mcp_mod.kurzweil_scratch_delete("program", 4900, allow_overwrite_id=4900)
    assert deleted["deleted"] is True


def test_mcp_play_and_record_and_cloning_tools(isolated_env: dict[str, Any]) -> None:
    tmp = isolated_env["tmp_path"]
    out_wav = tmp / "mcp_audition.wav"
    rec = mcp_mod.kurzweil_play_and_record(
        notes=["C4", "E4", "G4"],
        velocity=88,
        duration_s=0.4,
        output_wav=str(out_wav),
        audio_device="Studio 68c",
        input_channels="3,4",
    )
    assert Path(rec["audio_path"]).is_file()
    assert rec["device_name"] == "Studio 68c"
    assert rec["input_channels"] == [3, 4]
    assert rec["snr_db"] > 50.0
    assert rec["clipping"] is False

    # Cloning pipeline through MCP returning exact multimodal artifact paths
    target_wav = tmp / "mcp_target.wav"
    sf.write(str(target_wav), _make_tone(261.6256, 48000, 0.45), 48000, subtype="FLOAT")
    sdir = tmp / "mcp_session"

    started = mcp_mod.kurzweil_clone_start(
        str(target_wav),
        session_dir=str(sdir),
        audio_device="Studio 68c",
        input_channels=[3, 4],
    )
    assert Path(started["target_wav_path"]).is_file()
    assert started["input_channels"] == [3, 4]

    iterated = mcp_mod.kurzweil_clone_iterate(
        str(sdir),
        params={"cutoff": 72, "resonance": 40},
        label="coarse_1",
    )
    assert Path(iterated["pc4_wav"]).is_file()
    assert Path(iterated["ab_wav"]).is_file()
    assert Path(iterated["compare_png"]).is_file()
    assert Path(iterated["metrics_json"]).is_file()
    assert iterated["similarity_score"] > 0.0

    compared = mcp_mod.kurzweil_clone_compare(str(sdir), str(out_wav), label="manual_cmp")
    assert Path(compared["ab_wav"]).is_file()
    assert Path(compared["compare_png"]).is_file()
    assert Path(compared["metrics_json"]).is_file()

    optimized = mcp_mod.kurzweil_clone_optimize(
        str(sdir),
        param_specs=[{"name": "cutoff", "min_val": 40, "max_val": 100, "initial": 70, "integer": True}],
        method="coordinate",
        max_trials=3,
    )
    assert optimized["num_trials"] <= 3
    assert Path(optimized["ab_wav"]).is_file()
    assert Path(optimized["compare_png"]).is_file()
    assert Path(optimized["metrics_json"]).is_file()

    # One-shot clone auto (with DX7 FM EP template + verified Flash save to first empty User slot)
    auto_dir = tmp / "mcp_auto_session"
    auto_res = mcp_mod.kurzweil_clone_auto(
        str(target_wav),
        session_dir=str(auto_dir),
        instrument="ep",
        programs=[1, 43],
        include_dx7_ep=True,
        method="adaptive_coordinate",
        max_trials=4,
        verify=True,
        save_name="AUTO FM EP",
        audio_device="Studio 68c",
        input_channels=[3, 4],
    )
    assert auto_res["best_source"] in ("program", "dx7_fm_ep")
    assert auto_res["saved_program"] is not None
    assert auto_res["saved_program"]["slot"] == 4096
    assert auto_res["saved_program"]["verified"] is True
    assert auto_res["saved_program"]["selected"] is True
    assert 4096 in isolated_env["hw"].programs
    assert Path(auto_res["ab_wav"]).is_file()

    # CLI clone auto smoke test
    cli_auto_dir = tmp / "cli_auto_session"
    r_auto = runner.invoke(
        cli_mod.app,
        [
            "clone",
            "auto",
            str(target_wav),
            "--session-dir",
            str(cli_auto_dir),
            "--programs",
            "1,43",
            "--trials",
            "3",
            "--no-verify",
            "--save-name",
            "CLI AUTO EP",
            "--json",
        ],
    )
    assert r_auto.exit_code == 0, r_auto.output
    cli_payload = json.loads(r_auto.output)
    assert cli_payload["saved_program"]["slot"] == 4097
    assert cli_payload["saved_program"]["verified"] is True
    assert 4097 in isolated_env["hw"].programs


# ---------------------------------------------------------------------------
# Negative Error-Handling, Unprobeable-Type Safety & Global Override Tests
# ---------------------------------------------------------------------------


def test_cli_clean_errors_for_invalid_channels_tcc_deps_and_missing_session(
    isolated_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tmp = isolated_env["tmp_path"]

    # 1. Invalid --input-channels must exit cleanly via _fail (no raw ValueError traceback)
    r_ch = runner.invoke(cli_mod.app, ["play", "note", "C4", "--input-channels", "0,1"])
    assert r_ch.exit_code == 2
    assert isinstance(r_ch.exception, SystemExit)

    # 2. Missing cloning session exits cleanly with actionable message (no AttributeError)
    missing_dir = tmp / "does_not_exist"
    r_sess = runner.invoke(cli_mod.app, ["clone", "iterate", "--session", str(missing_dir)])
    assert r_sess.exit_code == 1
    assert isinstance(r_sess.exception, SystemExit)
    with pytest.raises(FileNotFoundError, match="session.json"):
        mcp_mod.kurzweil_clone_iterate(str(missing_dir))

    # 3. AudioPermissionError (macOS Microphone TCC) exits cleanly with no raw traceback
    def _raise_tcc(*_a: Any, **_kw: Any) -> Any:
        raise AudioPermissionError("Exact all-zero digital silence; grant Microphone permission.")

    monkeypatch.setattr(cli_mod, "create_capture_engine", _raise_tcc)
    r_tcc = runner.invoke(cli_mod.app, ["audio", "record", str(tmp / "tcc.wav"), "--duration", "0.2"])
    assert r_tcc.exit_code == 1
    assert isinstance(r_tcc.exception, SystemExit)

    # 4. CloningDependencyError exits cleanly with no raw traceback
    target_wav = tmp / "dep_target.wav"
    sf.write(str(target_wav), _make_tone(261.6256, 48000, 0.35), 48000, subtype="FLOAT")

    def _raise_dep(*_a: Any, **_kw: Any) -> Any:
        raise CloningDependencyError("Install optional cloning extra: uv sync --extra cloning")

    monkeypatch.setattr(cli_mod.CloningSession, "create", _raise_dep)
    r_dep = runner.invoke(
        cli_mod.app,
        ["clone", "start", str(target_wav), "--separate", "roformer", "--session-dir", str(tmp / "dep_sess")],
    )
    assert r_dep.exit_code == 1
    assert isinstance(r_dep.exception, SystemExit)


def test_unprobeable_types_keymap_song_safety_guard(isolated_env: dict[str, Any]) -> None:
    hw: FakePC4Hardware = isolated_env["hw"]

    # CLI: refuse auto-allocate and unverified User slots for keymap/song without explicit override
    hw.transport.clear_history()
    assert runner.invoke(cli_mod.app, ["scratch", "save-as", "keymap", "KM_TEST"]).exit_code == 1
    assert runner.invoke(cli_mod.app, ["scratch", "save-as", "keymap", "KM_TEST", "--slot", "4121"]).exit_code == 1
    assert runner.invoke(cli_mod.app, ["scratch", "delete", "song", "4121"]).exit_code == 1
    assert runner.invoke(
        cli_mod.app, ["scratch", "save-as", "keymap", "FAC", "--slot", "100", "--allow-overwrite-id", "100"]
    ).exit_code == 1
    assert hw.object_manager_frames() == []

    # Explicit --allow-overwrite-id matching User slot succeeds
    r_ok = runner.invoke(
        cli_mod.app,
        ["scratch", "save-as", "keymap", "KM_OK", "--slot", "4950", "--allow-overwrite-id", "4950", "--json"],
    )
    assert r_ok.exit_code == 0, r_ok.output
    assert len(hw.object_manager_frames()) == 1

    # MCP: same strict invariants
    hw.transport.clear_history()
    with pytest.raises(SafetyViolationError):
        mcp_mod.kurzweil_scratch_save_as("keymap", "KM_TEST")
    with pytest.raises(OccupiedSlotError):
        mcp_mod.kurzweil_scratch_save_as("keymap", "KM_TEST", slot=4121)
    with pytest.raises(OccupiedSlotError):
        mcp_mod.kurzweil_scratch_delete("song", 4121)
    with pytest.raises(FactoryOverwriteError):
        mcp_mod.kurzweil_scratch_save_as("keymap", "FAC", slot=100, allow_overwrite_id=100)
    assert hw.object_manager_frames() == []

    res_mcp = mcp_mod.kurzweil_scratch_delete("song", 4950, allow_overwrite_id=4950)
    assert res_mcp["deleted"] is True
    assert len(hw.object_manager_frames()) == 1


def test_global_audio_overrides_propagate_to_clone_commands(isolated_env: dict[str, Any]) -> None:
    tmp = isolated_env["tmp_path"]
    target_wav = tmp / "global_override_target.wav"
    sf.write(str(target_wav), _make_tone(261.6256, 48000, 0.45), 48000, subtype="FLOAT")
    sdir = tmp / "session_global_override"

    r_start = runner.invoke(
        cli_mod.app,
        [
            "clone",
            "start",
            str(target_wav),
            "--session-dir",
            str(sdir),
            "--audio-device",
            "Studio 68c",
            "--input-channels",
            "3,4",
            "--json",
        ],
    )
    assert r_start.exit_code == 0, r_start.output

    # Root-level --audio-device and --input-channels must override session.config defaults
    r_iter = runner.invoke(
        cli_mod.app,
        [
            "--audio-device",
            "BlackHole 2ch",
            "--input-channels",
            "1,2",
            "clone",
            "iterate",
            "--session",
            str(sdir),
            "--json",
        ],
    )
    assert r_iter.exit_code == 0, r_iter.output
    last_cap = isolated_env["capture_log"][-1]
    assert last_cap["device"] == "BlackHole 2ch"
    assert last_cap["input_channels"] == (1, 2)


# ---------------------------------------------------------------------------
# Security Regression Tests (H-01, H-04, H-06, M-05)
# ---------------------------------------------------------------------------


def test_mcp_path_confinement_and_overwrite_protection(
    isolated_env: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = isolated_env["tmp_path"] / "mcp_workspace"
    root.mkdir()
    outside = isolated_env["tmp_path"] / "outside"
    outside.mkdir()
    monkeypatch.setenv("KURZWEIL_MCP_ROOT", str(root))

    outside_syx = outside / "secret.syx"
    outside_syx.write_bytes(encode_vced(FmPatch.init_sine(name="SECRET")))
    outside_wav = outside / "secret.wav"
    sf.write(str(outside_wav), _make_tone(261.6256, 48000, 0.2), 48000, subtype="FLOAT")

    # 1. kurzweil_import_dx7 rejects outside path, traversal, escaping symlink, and non-.syx
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_import_dx7(str(outside_syx))
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_import_dx7("../outside/secret.syx")

    esc_syx_link = root / "escape.syx"
    esc_syx_link.symlink_to(outside_syx)
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_import_dx7(str(esc_syx_link))

    not_syx = root / "notes.txt"
    not_syx.write_text("not sysex", encoding="utf-8")
    with pytest.raises(ValueError, match="suffix"):
        mcp_mod.kurzweil_import_dx7(str(not_syx))

    # 2. kurzweil_play_and_record rejects outside output_wav, non-.wav, symlink target, and existing non-WAV
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_play_and_record(output_wav=str(outside / "pwn.wav"))
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_play_and_record(output_wav="../outside/pwn.wav")
    with pytest.raises(ValueError, match="suffix"):
        mcp_mod.kurzweil_play_and_record(output_wav=str(root / ".zshrc"))

    victim = root / "victim.wav"
    victim.write_text("NOT A WAV FILE", encoding="utf-8")
    with pytest.raises(ValueError, match="non-WAV"):
        mcp_mod.kurzweil_play_and_record(output_wav=str(victim))
    assert victim.read_text(encoding="utf-8") == "NOT A WAV FILE"

    # Escaping symlink and external symlink must both fail with containment error (no symlink oracle)
    sym_wav = root / "link.wav"
    sym_wav.symlink_to(outside_wav)
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_play_and_record(output_wav=str(sym_wav))

    ext_sym = outside / "ext_link.wav"
    ext_sym.symlink_to(outside_wav)
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_play_and_record(output_wav=str(ext_sym))

    # Overwriting an existing VALID WAV inside root succeeds
    valid_wav = root / "existing_valid.wav"
    sf.write(str(valid_wav), _make_tone(261.6256, 48000, 0.2), 48000, subtype="FLOAT")
    ok = mcp_mod.kurzweil_play_and_record(duration_s=0.1, output_wav=str(valid_wav))
    assert Path(ok["audio_path"]) == valid_wav.resolve()

    # In-root symlink pointing to an in-root valid WAV is still refused as symlink target
    in_root_sym = root / "in_root_link.wav"
    in_root_sym.symlink_to(valid_wav)
    with pytest.raises(ValueError, match="symlink"):
        mcp_mod.kurzweil_play_and_record(output_wav=str(in_root_sym))

    # 3. Clone tools reject paths outside MCP root and escaping symlinks
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_clone_start(str(outside_wav), session_dir=str(root / "s1"))
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_clone_start(str(valid_wav), session_dir=str(outside / "s_bad"))
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_clone_iterate(str(outside / "s_bad"))
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_clone_compare(str(root / "s1"), str(outside_wav))
    with pytest.raises(ValueError, match="outside allowed MCP workspace root"):
        mcp_mod.kurzweil_clone_optimize(
            str(outside / "s_bad"),
            param_specs=[{"name": "cutoff", "min_val": 0, "max_val": 127, "initial": 64}],
        )


def test_dx7_size_cap_checksum_enforcement_and_bulk_vmem_gate(
    isolated_env: dict[str, Any],
) -> None:
    tmp = isolated_env["tmp_path"]
    hw: FakePC4Hardware = isolated_env["hw"]

    # 1. Oversized .syx file (> 4104B) rejected BEFORE .read_bytes()
    oversized = tmp / "huge.syx"
    oversized.write_bytes(b"\x00" * 5000)

    with pytest.raises(ValueError, match="too large"):
        mcp_mod.kurzweil_import_dx7(str(oversized))
    r_big = runner.invoke(cli_mod.app, ["fm", "import-dx7", str(oversized)])
    assert r_big.exit_code != 0

    # 2. MCP rejects verify_checksum=False
    vced_path = tmp / "single.syx"
    vced_path.write_bytes(encode_vced(FmPatch.init_sine(name="SINGLE")))
    with pytest.raises(ValueError, match="verify_checksum"):
        mcp_mod.kurzweil_import_dx7(str(vced_path), verify_checksum=False)

    # 3. 4104-byte VMEM bulk bank refused by default in MCP and CLI, allowed with explicit opt-in
    vmem_path = tmp / "bank32.syx"
    vmem_path.write_bytes(encode_vmem([FmPatch.init_sine(name=f"V{i:02d}") for i in range(32)]))

    hw.transport.clear_history()
    with pytest.raises(SafetyViolationError, match="allow_bulk_vmem"):
        mcp_mod.kurzweil_import_dx7(str(vmem_path))
    assert hw.transport.sent_messages == []

    res_mcp = mcp_mod.kurzweil_import_dx7(str(vmem_path), allow_bulk_vmem=True)
    assert res_mcp["format"] == "VMEM"
    assert res_mcp["voice_count"] == 32
    assert len(hw.transport.sent_messages) == 1

    hw.transport.clear_history()
    r_vmem_refused = runner.invoke(cli_mod.app, ["fm", "import-dx7", str(vmem_path)])
    assert r_vmem_refused.exit_code != 0
    assert hw.transport.sent_messages == []

    r_vmem_ok = runner.invoke(
        cli_mod.app, ["fm", "import-dx7", str(vmem_path), "--allow-bulk-vmem", "--json"]
    )
    assert r_vmem_ok.exit_code == 0, r_vmem_ok.output
    assert json.loads(r_vmem_ok.stdout)["format"] == "VMEM"


def test_mcp_and_cli_resource_and_finite_bounds(isolated_env: dict[str, Any]) -> None:
    tmp = isolated_env["tmp_path"]

    # parse_time_seconds rejects NaN/inf/bool
    for bad_t in ("nan", "inf", "-inf", float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            cli_mod.parse_time_seconds(bad_t)  # type: ignore[arg-type]

    # MCP probe duration_s
    with pytest.raises(ValueError, match="duration_s"):
        mcp_mod.kurzweil_probe_audio_inputs(duration_s=61.0)
    with pytest.raises(ValueError, match="duration_s"):
        mcp_mod.kurzweil_probe_audio_inputs(duration_s=float("nan"))

    # MCP list_objects span cap <= 512
    with pytest.raises(ValueError, match="512"):
        mcp_mod.kurzweil_list_objects("program", id_start=0, id_end=16383)
    with pytest.raises(ValueError, match="512"):
        mcp_mod.kurzweil_list_objects("program", id_start=1, id_end=514)

    # CLI program/multi list span cap <= 512 unless --allow-large-scan
    r_prog_big = runner.invoke(cli_mod.app, ["program", "list", "--start", "1", "--end", "1000"])
    assert r_prog_big.exit_code != 0
    r_multi_big = runner.invoke(cli_mod.app, ["multi", "list", "--start", "1", "--end", "1000"])
    assert r_multi_big.exit_code != 0
    r_prog_override = runner.invoke(
        cli_mod.app, ["program", "list", "--start", "1", "--end", "520", "--allow-large-scan", "--json"]
    )
    assert r_prog_override.exit_code == 0, r_prog_override.output

    # MCP play_and_record bounds
    with pytest.raises(ValueError, match="duration_s"):
        mcp_mod.kurzweil_play_and_record(duration_s=65.0)
    with pytest.raises(ValueError, match="strum_ms"):
        mcp_mod.kurzweil_play_and_record(strum_ms=5001.0)
    with pytest.raises(ValueError, match="notes"):
        mcp_mod.kurzweil_play_and_record(notes=["C4"] * 33)
    with pytest.raises(ValueError, match="Sequence too long"):
        mcp_mod.kurzweil_play_and_record(
            sequence=[{"time_s": 0.0, "kind": "note_on", "data1": 60, "data2": 90}] * 2049
        )
    with pytest.raises(ValueError, match="time_s"):
        mcp_mod.kurzweil_play_and_record(
            sequence=[{"time_s": 121.0, "kind": "note_on", "data1": 60, "data2": 90}]
        )
    with pytest.raises(ValueError, match="Unsupported sequence event kind"):
        mcp_mod.kurzweil_play_and_record(
            sequence=[{"time_s": 0.0, "kind": "raw", "data1": 0, "data2": 0}]
        )

    # MCP clone_start & clone_optimize bounds
    target_wav = tmp / "bounds_target.wav"
    sf.write(str(target_wav), _make_tone(261.6256, 48000, 0.25), 48000, subtype="FLOAT")
    with pytest.raises(ValueError, match="sample_rate"):
        mcp_mod.kurzweil_clone_start(str(target_wav), sample_rate=0)
    with pytest.raises(ValueError, match="sample_rate"):
        mcp_mod.kurzweil_clone_start(str(target_wav), sample_rate=10_000_000)

    sdir = tmp / "bounds_sess"
    mcp_mod.kurzweil_clone_start(str(target_wav), session_dir=str(sdir))
    with pytest.raises(ValueError, match="max_trials"):
        mcp_mod.kurzweil_clone_optimize(
            str(sdir),
            param_specs=[{"name": "cutoff", "min_val": 0, "max_val": 127, "initial": 64}],
            max_trials=201,
        )
    with pytest.raises(ValueError, match="param_specs"):
        mcp_mod.kurzweil_clone_optimize(
            str(sdir),
            param_specs=[{"name": "cutoff", "min_val": 0, "max_val": 127, "initial": 64}] * 33,
            max_trials=2,
        )

    # CLI duration/strum/sample_rate bounds
    assert runner.invoke(cli_mod.app, ["play", "note", "C4", "--duration", "65"]).exit_code != 0
    assert runner.invoke(cli_mod.app, ["play", "chord", "C4", "E4", "--strum-ms", "6000"]).exit_code != 0
    assert (
        runner.invoke(
            cli_mod.app, ["audio", "record", str(tmp / "bad.wav"), "--sample-rate", "999999"]
        ).exit_code
        != 0
    )


def test_mcp_edit_param_volatile_guard_and_allow_raw(isolated_env: dict[str, Any]) -> None:
    hw: FakePC4Hardware = isolated_env["hw"]
    tmp = isolated_env["tmp_path"]

    # Verified volatile aliases & volatile spaces work without allow_raw
    hw.transport.clear_history()
    assert mcp_mod.kurzweil_edit_param("vast.alg.enter", 1)["mode"] == "nrpn"
    assert mcp_mod.kurzweil_edit_param("system.mode", 0)["mode"] == "nrpn"
    assert mcp_mod.kurzweil_edit_param("11.0.0.6", 1)["mode"] == "nrpn"
    assert len(hw.transport.sent_messages) == 21

    # Flash-committing vast.alg.save (alias & numeric), raw KSA, and unverified spaces are refused by default
    hw.transport.clear_history()
    with pytest.raises(SafetyViolationError, match="vast.alg.save"):
        mcp_mod.kurzweil_edit_param("vast.alg.save", 1)
    with pytest.raises(SafetyViolationError, match="vast.alg.save"):
        mcp_mod.kurzweil_edit_param("11.0.0.7", 1)
    with pytest.raises(SafetyViolationError, match="vast.alg.save"):
        mcp_mod.kurzweil_edit_param("nrpn:11:0:0:0:7", 1)
    with pytest.raises(SafetyViolationError, match="verified volatile spaces"):
        mcp_mod.kurzweil_edit_param("nrpn:99:0:0:0:1", 1)
    with pytest.raises(SafetyViolationError, match="allow_raw"):
        mcp_mod.kurzweil_edit_param("11.0.0.6", 1, use_ksa=True)
    assert hw.transport.sent_messages == []

    # Raw NRPN/KSA remains available when allow_raw=True
    assert mcp_mod.kurzweil_edit_param("nrpn:99:0:0:0:1", 5, allow_raw=True)["mode"] == "nrpn"
    assert mcp_mod.kurzweil_edit_param("11.0.0.6", 5, use_ksa=True, allow_raw=True)["mode"] == "ksa"
    assert mcp_mod.kurzweil_edit_param("vast.alg.save", 1, allow_raw=True)["mode"] == "nrpn"
    assert len(hw.transport.sent_messages) == 7 + 9 + 7

    # Cloning iterate also refuses flash-committing vast.alg.save
    target_wav = tmp / "m05_target.wav"
    sf.write(str(target_wav), _make_tone(261.6256, 48000, 0.25), 48000, subtype="FLOAT")
    sdir = tmp / "m05_sess"
    mcp_mod.kurzweil_clone_start(str(target_wav), session_dir=str(sdir))
    with pytest.raises(SafetyViolationError, match="vast.alg.save"):
        mcp_mod.kurzweil_clone_iterate(str(sdir), params={"vast.alg.save": 1})


