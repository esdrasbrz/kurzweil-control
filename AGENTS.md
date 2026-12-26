# AGENTS.md — Contributor & Agent Guide for `kurzweil-control`

This guide defines mandatory hardware safety rules, repository architecture, development workflows, and Git/PR conventions for human contributors and AI agents working on `kurzweil-control`.

---

## 1. Mandatory Hardware Safety Rules (Non-Negotiable)

A connected Kurzweil synthesizer (e.g., **Kurzweil PC4 OS 4.46**) stores irreplaceable user Programs, Multis, FX Chains, and Keymaps in flash memory. All code, tests, CLI commands, and MCP tools MUST obey these invariants:

1. **Zero-Overwrite of Factory & Occupied User Slots:**
   - **Factory IDs (`0–4095`)** are unconditionally read-only. Never write to or delete any ID `< 4096`.
   - **Occupied User IDs (`4096+`)** — including pre-existing user objects such as `4121` and `4151` — MUST NEVER be overwritten or deleted unless the user explicitly passes `--allow-overwrite-id <ID>` (or `allow_overwrite_id=<ID>`).
   - Every write/delete path must route through `kurzweil_control.protocol.safety.SafetyGuard` (`check_write_allowed`, `check_delete_allowed`) after snapshotting occupied User IDs from the Object Directory.
2. **Volatile Edit Buffer First:**
   - Iterative sound design, prompt edits, and closed-loop tone cloning modify the active **Edit Buffer** in real time without touching flash memory until the user explicitly requests saving.
3. **Dedicated Scratch Range (`4900–4999`) with Auto-Cleanup:**
   - Temporary test objects MUST be allocated through `SafetyGuard.scratch_slot_session()` inside the configured scratch range (`4900–4999` by default) after verifying the slot is empty.
   - Temporary scratch objects MUST be deleted automatically in `finally` teardown unless explicitly promoted (`keep=True`).
4. **Strict Ban on Blind-Fuzzing `F0 07 46 01` & Out-of-Range Indices:**
   - PC4 OS 4.46 does **not** bounds-check all SysEx handlers. Probing out-of-range indices (such as channel `ch >= 16` on `cmd 05`) causes the firmware to emit an unterminated SysEx frame (missing `0xF7`) and stall its SysEx responder until USB reconnect / power-cycle.
   - **Never** send undocumented/unverified `F0 07 46 01` opcodes or out-of-range channel/parameter indices to live hardware. Always validate channels (`0..15`), 7-bit data (`0..127`), and object IDs (`0..16383`) via `SafetyGuard` before transmitting.
   - Protocol discovery must be done **passively** (e.g., via `kurzweil_control.protocol.sniffer` and `PC4 SoundEditor.app`), never by blind fuzzing.
5. **Guaranteed MIDI Panic Cleanup:**
   - Any note/chord/sequence playback via `MidiPlayer` MUST clean up active notes and send Sustain Off (`CC 64=0`), All Notes Off (`CC 123=0`), and All Sound Off (`CC 120=0`) in `finally` blocks so notes never stick on exceptions or Ctrl+C.

---

## 2. Repository Architecture

```text
kurzweil-control/
├── pyproject.toml                       # uv-managed Python 3.12+ package, extras ([cloning], [dev])
├── src/kurzweil_control/
│   ├── config.py                        # ~/.config/kurzweil-control/config.toml + KURZWEIL_* overrides
│   ├── midi/
│   │   ├── transport.py                 # MidiTransport ABC, RtMidiTransport (SysEx enabled + watchdog), MockMidiTransport
│   │   ├── player.py                    # MidiPlayer (notes, chords, sequences, sweeps, guaranteed panic)
│   │   └── coremidi_info.py             # Zero-dep ctypes macOS CoreMIDI endpoint metadata helper
│   ├── protocol/
│   │   ├── base.py                      # Abstract KurzweilAdapter interface (multi-model extension point)
│   │   ├── bitstream.py                 # PC4 7-bit LSB-first codec + legacy K2x00 MSB-first & nibblized codecs
│   │   ├── safety.py                    # SafetyGuard (bounds, Factory/User protection, scratch_slot_session)
│   │   ├── dx7_fm.py                    # Complete Yamaha DX7 .syx VCED (163B) & VMEM (4104B) codec
│   │   ├── sniffer.py                   # Passive MIDI bridge & JSONL logger/differ for F0 07 46 01
│   │   ├── pc4.py                       # PC4Adapter(KurzweilAdapter) [PR 2]
│   │   └── pc4_opcodes.py               # Verified PC4 SysEx opcode/address definitions [PR 2]
│   ├── models/                          # Pydantic v2 models: vast.py, fm.py, fx.py, program.py, multi.py
│   ├── audio/                           # CoreAudio device labels, L/R capture, TCC/clip/SNR guards, onset align [PR 3]
│   ├── cloning/                         # Stem isolation, timbre DSP profiler, MR-STFT loss, HIL optimizer [PR 3]
│   ├── cli.py                           # Typer CLI (`kurzweil`) [PR 4]
│   └── mcp_server.py                    # MCP Server (`kurzweil-mcp`) [PR 4]
└── tests/
    ├── fixtures/                        # Verified read-only PC4 .syx captures (UDI, cmd 04/05, directory)
    └── test_*.py                        # Offline unit tests + `@pytest.mark.hardware` opt-in tests
```

### Multi-Model Extension Pattern (`KurzweilAdapter`)
Upper layers (models, CLI, MCP server, cloning loop) program against `kurzweil_control.protocol.base.KurzweilAdapter`, never directly against raw PC4 opcodes. Adding support for **K2700**, **Forte**, **PC3**, or **K2x00** means implementing a new subclass of `KurzweilAdapter` reusing `MidiTransport`, `SafetyGuard`, and the appropriate codec from `protocol/bitstream.py` (7-bit LSB-first for PC4/K2700/Forte, MSB-first/nibblized for legacy K2x00).

### macOS CoreMIDI & CoreAudio Permissions
- **CoreMIDI (`python-rtmidi`):** `RtMidiTransport` explicitly calls `ignore_types(sysex=False, timing=True, active_sense=True)` so SysEx replies are never silently dropped while filtering clock/active-sensing chatter.
- **CoreAudio (`sounddevice` / PortAudio):** Always open the interface with `channels=max_input_channels` at its native sample rate and slice `indata[:, [L-1, R-1]]` in Python (avoids PortAudio macOS `channel_map` `-9998` errors).
- **Microphone TCC Guard:** On macOS, terminal/IDE processes without Microphone permission receive streams of exact `0.0` samples. Audio capture must detect all-zero buffers and raise an actionable permission error rather than silently scoring silence.

---

## 3. Python 3.12 / `uv` Workflow & Verification Commands

This project targets **Python 3.12** (`requires-python = ">=3.12,<3.14"`) managed via `uv`:

```bash
# Sync core + dev dependencies into .venv (Python 3.12)
uv sync --python 3.12 --extra dev

# Optional: install stem-separation & optimization extras for tone cloning
uv sync --python 3.12 --extra dev --extra cloning

# Run offline unit tests (excludes live hardware tests)
uv run pytest -m "not hardware"

# Run lint and static type checks
uv run ruff check src tests
uv run mypy src

# Opt-in live hardware verification (ONLY when PC4 is connected & healthy)
uv run pytest -m hardware
```

> **Note on `basic-pitch`:** `basic-pitch==0.4.0` pins `tensorflow-macos<2.15.1` (which lacks `cp312` wheels on PyPI), so it is gated with `; python_version < '3.12'` in `pyproject.toml`. On Python 3.12+, pitch/onset extraction uses `librosa.pyin` cleanly with zero TensorFlow dependency.

---

## 4. Incremental Git & PR Workflow

All changes must land via clean, reviewable, incremental GitHub Pull Requests:

- **NEVER commit directly to `main` or force-push.**
- Organize changes into focused PR branches matching architectural boundaries:
  - **PR 1:** Project scaffold, `config.py`, `midi/`, `protocol/` core (`base`, `bitstream`, `safety`, `dx7_fm`, `sniffer`), `models/`, verified `.syx` fixtures, `AGENTS.md`, and unit tests.
  - **PR 2:** Verified PC4 SysEx protocol (`protocol/pc4_opcodes.py`, `protocol/pc4.py`) and protocol tests.
  - **PR 3:** Multi-channel CoreAudio capture (`audio/`) and closed-loop tone cloning (`cloning/`) + tests.
  - **PR 4:** Typer CLI (`cli.py`), MCP server (`mcp_server.py`), workspace skill, and `README.md`.
- Every PR must pass `uv run pytest -m "not hardware"`, `uv run ruff check`, and `uv run mypy` before review.
