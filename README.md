# `kurzweil-control`

Programmatic **USB-MIDI / SysEx control**, **V.A.S.T. / 6-Op FM / FX Chain / 16-Zone Multi synthesis**, **multi-channel CoreAudio loopback feedback**, and **closed-loop song tone cloning** for **Kurzweil synthesizers** (verified against **Kurzweil PC4 OS 4.46**, architected via `KurzweilAdapter` to extend cleanly to K2700, Forte, PC3, and K2x00).

Includes:
- **Python 3.12 SDK** (`kurzweil_control`)
- **Typer + Rich CLI** (`kurzweil`)
- **MCP Server** (`kurzweil-mcp`) + **Antigravity Workspace Skill** (`.agent/skills/kurzweil-control/SKILL.md`) for natural-language AI sound design and multimodal tone cloning

---

## Architecture

```mermaid
flowchart TD
    User["Natural-Language Prompt / CLI / Reference Song"] --> Interface["CLI (kurzweil) + MCP Server (kurzweil-mcp) + Skill"]

    subgraph Control["MIDI & Kurzweil Synthesis Layer"]
        Interface --> Models["Typed Models: V.A.S.T., 6-Op FM (+ DX7 .syx), FX Chain, 16-Zone Multi"]
        Models --> Safety["SafetyGuard: Factory Read-Only (<4096), Occupied-Slot Lock, Scratch Auto-Cleanup"]
        Safety --> Adapter["KurzweilAdapter ABC -> PC4Adapter (extensible to K2700/Forte/PC3/K2x00)"]
        Adapter --> MidiIO["RtMidiTransport (CoreMIDI SysEx + Watchdog) & MidiPlayer (Guaranteed Panic)"]
    end

    MidiIO -- "USB MIDI (Notes, CC 110-119 NRPN/KSA, F0 07 46 01 SysEx)" --> PC4["Kurzweil PC4 (OS 4.46)"]
    PC4 -- "Audio Out L/R" --> AudioIF["CoreAudio Interface (e.g. PreSonus Studio 68c, ch 3,4)"]

    subgraph Feedback["CoreAudio Loopback & Closed-Loop Tone Cloning"]
        AudioIF --> Capture["AudioCaptureEngine (All-Ch Stream + L/R Slice, TCC/Clip/SNR Guards, Sub-ms Align)"]
        Song["Song Excerpt / Clean Sample / BlackHole"] --> Isolate["Stage 0: Stem Isolation (BS-RoFormer / htdemucs_6s) + MIDI Stimulus"]
        Isolate --> DSP["Stage 1: Timbre Profiler + MR-STFT / Log-Mel / MFCC / ADSR / Stereo Loss"]
        Capture --> DSP
        DSP --> Multimodal["Multimodal Artifacts: iter_NNN_ab.wav, iter_NNN_compare.png, iter_NNN_metrics.json"]
        Multimodal --> Loop["4-Phase HIL Loop: Audition -> AI Coarse Edits -> Powell/Optuna Optimize -> Verify"]
    end
```

---

## Hardware Prerequisites

1. **Kurzweil PC4** connected via **USB** (class-compliant USB MIDI Input/Output `"PC4"`).
2. **Audio Interface** (e.g. **PreSonus Studio 68c** or any multi-channel CoreAudio/PortAudio interface) receiving the Kurzweil's stereo L/R audio outputs — configurable via `--audio-device` and 1-indexed `--input-channels L,R` (e.g., `3,4` for `Mic/Line 3` + `Mic/Line 4`).
3. **macOS Permissions:**
   - Grant **Microphone** permission to your terminal/IDE in **System Settings → Privacy & Security → Microphone**. `AudioCaptureEngine` automatically detects exact all-zero TCC buffers and raises an actionable `AudioPermissionError` rather than silently scoring silence.
4. **Optional for MP3/M4A target songs:** `ffmpeg` on `PATH` (WAV/FLAC/OGG work natively via `soundfile`).

---

## Installation (`uv` + Python 3.12)

`kurzweil-control` targets **Python 3.12** (`>=3.12,<3.14`) managed with [`uv`](https://docs.astral.sh/uv/):

```bash
# Core package + dev tools (pytest, ruff, mypy)
uv sync --python 3.12 --extra dev

# Optional: install stem-separation & Optuna extras for song tone cloning
uv sync --python 3.12 --extra dev --extra cloning
```

> **Note on Python 3.12 & `basic-pitch`:** `basic-pitch` pins legacy `tensorflow-macos` (`<3.12` only), so it is environment-gated in `pyproject.toml`. On Python 3.12+, pitch and onset extraction run cleanly via `librosa.pyin` with zero TensorFlow dependency.

---

## Configuration

Persistent preferences live at `~/.config/kurzweil-control/config.toml` (overridable via `KURZWEIL_CONFIG`, `KURZWEIL_*` environment variables, or CLI flags):

```bash
# Save your MIDI port, CoreAudio interface, and 1-indexed L/R input pair
uv run kurzweil config set \
  --midi-port "PC4" \
  --audio-device "Studio 68c" \
  --input-channels 3,4

# Inspect active config
uv run kurzweil config show
```

Example `config.toml`:

```toml
[midi]
port = "PC4"
sysex_device_id = 0
model = "pc4"

[audio]
device = "Studio 68c"
input_channels = [3, 4]
sample_rate = "auto"

[safety]
factory_id_limit = 4096
scratch_id_min = 4900
scratch_id_max = 4999
allow_overwrite_occupied = false
```

Supported environment overrides:
`KURZWEIL_CONFIG`, `KURZWEIL_MIDI_PORT`, `KURZWEIL_SYSEX_DEVICE_ID`, `KURZWEIL_MODEL`, `KURZWEIL_AUDIO_DEVICE`, `KURZWEIL_INPUT_CHANNELS`, `KURZWEIL_SAMPLE_RATE`, `KURZWEIL_SCRATCH_RANGE` (e.g. `4900-4999`).

---

## CLI Reference (`kurzweil`)

All commands support global or per-command `--midi-port`, `--sysex-id`, `--audio-device`, `--input-channels`, and `--json`.

### Status & Hardware Discovery
```bash
# UDI firmware identity, active channel, live 16-ch Program table, and config defaults
uv run kurzweil status

# List CoreAudio devices with exact 1-indexed macOS channel labels
uv run kurzweil audio devices

# Auto-detect which L/R jacks carry the Kurzweil by playing a gentle C4 note
uv run kurzweil audio probe-inputs --audio-device "Studio 68c"
```

### Modes, Programs, Multis & FX Chains
```bash
uv run kurzweil mode program
uv run kurzweil mode multi

uv run kurzweil program select 43 --channel 0
uv run kurzweil program read 1 --summary --layers 0,1
uv run kurzweil program list --start 4096 --end 4200 --user-only

uv run kurzweil multi select 1
uv run kurzweil multi read 1 --zones 0,1
uv run kurzweil multi list --start 1 --end 20

uv run kurzweil fx read 1
```

### Live Volatile Edit Buffer & 6-Op FM (DX7 `.syx`)
```bash
# Modify live Edit Buffer via Kurzweil CC 110-119 NRPN (zero flash wear)
uv run kurzweil edit set --path 11.0.0.6 --value 1 --channel 0
uv run kurzweil edit cc 74 96 --channel 0
uv run kurzweil edit read --channel 0

# Import a Yamaha DX7 VCED (163B) or VMEM (4104B) .syx file into PC4's 6-op FM engine
uv run kurzweil fm import-dx7 epiano.syx
```

### MIDI Validation Playback + Synchronized L/R Audio Recording
```bash
# Play a note and record synchronized stereo audio from Studio 68c inputs 3 & 4
uv run kurzweil play note C4 --velocity 90 --duration 1.5 \
  --audio-device "Studio 68c" --input-channels 3,4 --record captures/c4.wav

# Play a strummed chord and record loopback audio
uv run kurzweil play chord C4 E4 G4 B4 --strum-ms 25 --duration 2.0 \
  --audio-device "Studio 68c" --input-channels 3,4 --record captures/cmaj7.wav

# Run velocity matrix, keyboard register, or MIDI CC sweeps
uv run kurzweil play sweep --kind velocity --notes C3,C4,C5 --velocities 50,90,120 --record captures/vel.wav
uv run kurzweil play sweep --kind cc --cc 74 --start 20 --end 120 --hold-note C4 --record captures/filter.wav

# Direct audio capture (no MIDI)
uv run kurzweil audio record captures/room.wav --duration 3.0 --audio-device "Studio 68c" --input-channels 3,4
```

### Safety-Guarded Scratch / User Flash Operations
```bash
# Auto-allocate a verified-empty scratch slot in 4900-4999 and save the Edit Buffer
uv run kurzweil scratch save-as program "WARM PAD"

# Save to a specific empty User slot (refuses Factory <4096 or occupied User slots!)
uv run kurzweil scratch save-as program "WARM PAD" --slot 4905

# Delete a populated slot from a separate CLI invocation (requires explicit --allow-overwrite-id <ID>;
# Factory IDs < 4096 are ALWAYS refused)
uv run kurzweil scratch delete program 4905 --allow-overwrite-id 4905
```

### Closed-Loop Song Tone Cloning
```bash
# Stage 0: Trim song excerpt, isolate stem (optional), extract MIDI stimulus & TimbreProfile
uv run kurzweil clone start song.mp3 --start 0:32 --end 0:42 --instrument synth \
  --separate auto --session-dir sessions/lead_01 \
  --audio-device "Studio 68c" --input-channels 3,4

# Phase A: Batch-audition candidate Factory Programs
uv run kurzweil clone audition --session sessions/lead_01 --programs 1,43,128,256

# Phase B: Apply Edit Buffer tweaks, record PC4, emit iter_NNN_ab.wav + iter_NNN_compare.png + metrics JSON
uv run kurzweil clone iterate --session sessions/lead_01 \
  --param cutoff=76 --param resonance=42 --param attack=18 --param reverb_mix=30

# Phase C: Derivative-free fine optimization (powell / nelder_mead / coordinate / optuna)
uv run kurzweil clone optimize --session sessions/lead_01 \
  --params cutoff:20:115:76,resonance:0:100:42,reverb_mix:0:90:30 \
  --method powell --trials 25

# Phase D: Multi-register & multi-velocity tracking check
uv run kurzweil clone verify --session sessions/lead_01 --notes C3,C4,C5 --velocities 55,110
```

### Passive Protocol Sniffer
```bash
# Transparently bridge PC4 SoundEditor (via IAC bus) <-> physical PC4 and log decoded JSONL
uv run kurzweil protocol sniff --editor-port "IAC Driver Bus 1" --synth-port "PC4" --log captures/sniff.jsonl
```

---

## MCP Server (`kurzweil-mcp`) & Antigravity Integration

Start the stdio MCP server directly:

```bash
uv run kurzweil-mcp
```

Example MCP client configuration:

```json
{
  "mcpServers": {
    "kurzweil-control": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/kurzweil-control", "kurzweil-mcp"]
    }
  }
}
```

### Exposed MCP Tools
| Category | Tools |
| :--- | :--- |
| **Status & Audio** | `kurzweil_status`, `kurzweil_list_audio_devices`, `kurzweil_probe_audio_inputs` |
| **Navigation & Read** | `kurzweil_set_mode`, `kurzweil_select_program`, `kurzweil_select_multi`, `kurzweil_read_object`, `kurzweil_list_objects` |
| **Volatile Editing & FM** | `kurzweil_edit_param`, `kurzweil_send_cc`, `kurzweil_import_dx7` |
| **Safety-Guarded Flash** | `kurzweil_scratch_save_as`, `kurzweil_scratch_delete` |
| **Audition + Loopback** | `kurzweil_play_and_record` |
| **Closed-Loop Cloning** | `kurzweil_clone_start`, `kurzweil_clone_iterate`, `kurzweil_clone_compare`, `kurzweil_clone_optimize` |

All cloning tools return exact paths to `iter_NNN_ab.wav`, `iter_NNN_compare.png`, `iter_NNN_metrics.json`, and `iter_NNN_pc4.wav` so multimodal AI assistants can listen to A/B comparisons and inspect spectrogram diffs directly.

---

## Mandatory Hardware Safety Guarantees

1. **Zero-Overwrite of Factory & Occupied User Slots:** `SafetyGuard` unconditionally blocks writes/deletes on Factory IDs (`0–4095`) and blocks overwriting/deleting occupied User slots (`4096+`) unless an explicit `allow_overwrite_id` matching that exact ID is supplied.
2. **Volatile Edit Buffer First:** All iterative sound design and optimization uses live CC 110–119 NRPN/KSA and MIDI CCs without flash writes.
3. **Auto-Allocated Scratch Range (`4900–4999`):** Temporary objects verify slot vacancy before allocation and clean up automatically via `SafetyGuard.scratch_slot_session()`.
4. **Firmware Bounds Protection:** Strictly validates channels (`0..15`), 7-bit data (`0..127`), and 14-bit object IDs (`0..16383`) before transmitting, preventing PC4 OS 4.46 out-of-range SysEx stalls.
5. **Guaranteed MIDI Panic Cleanup:** `MidiPlayer` sends Note-Off, Sustain Off (`CC 64=0`), All Notes Off (`CC 123=0`), and All Sound Off (`CC 120=0`) in `finally` blocks.

---

## Adding Support for Other Kurzweil Models

Upper layers (models, CLI, MCP server, cloning engine) target `kurzweil_control.protocol.base.KurzweilAdapter`. To add **K2700**, **Forte**, **PC3**, or **K2x00**:

1. Create `src/kurzweil_control/protocol/<model>.py` subclassing `KurzweilAdapter`.
2. Reuse `MidiTransport`, `SafetyGuard`, and the matching codec in `protocol/bitstream.py` (7-bit LSB-first for PC4/K2700/Forte; MSB-first / nibblized for legacy K2x00).
3. Register the new adapter in CLI/MCP model selection.

---

## Development & Verification

```bash
# Offline unit tests (no live hardware required)
uv run pytest -m "not hardware"

# Lint & static type checks
uv run ruff check src tests
uv run mypy src

# Opt-in live hardware verification (only when PC4 is connected)
uv run pytest -m hardware
```
