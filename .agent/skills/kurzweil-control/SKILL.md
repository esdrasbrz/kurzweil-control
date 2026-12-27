---
name: kurzweil-control
description: Control a USB-connected Kurzweil PC4 (Programs, V.A.S.T., 6-op FM, FX Chains, 16-Zone Multis), audition via MIDI playback with configurable CoreAudio L/R loopback recording, and run closed-loop song tone cloning with multimodal A/B listening.
---

# Kurzweil Control Skill (`kurzweil-control`)

Use this skill whenever the user asks to inspect, play, record, design sounds on, create Multis on, or clone tones from songs onto a connected **Kurzweil PC4** (or compatible Kurzweil synthesizer).

---

## 1. Mandatory Hardware Safety Rules (Non-Negotiable)

Every operation MUST uphold these invariants (enforced by `SafetyGuard`):

1. **Factory IDs (`0–4095`) are strictly read-only.** Never write to or delete any ID `< 4096`.
2. **Occupied User IDs (`4096+`) are protected by default** (including pre-existing user patches such as `4121` and `4151`). Never overwrite or delete an occupied User slot unless the user explicitly names the ID and confirms `--allow-overwrite-id <ID>` / `allow_overwrite_id=<ID>`.
3. **Edit Buffer First (Zero Flash Wear):** Perform iterative sound design, prompt tweaks, and tone cloning in the volatile **Edit Buffer** (`kurzweil_edit_param` / `kurzweil edit set` / `kurzweil_send_cc`). Only save to flash when the user asks, or use an auto-allocated empty slot in the scratch range (`4900–4999`) and delete scratch objects on cleanup.
4. **Never Blind-Fuzz SysEx:** Never transmit undocumented `F0 07 46 01` opcodes or out-of-range channel indices (`ch >= 16` stalls PC4 OS 4.46 SysEx until USB replug). Always use `kurzweil` CLI or `kurzweil-mcp` tools.
5. **Guaranteed MIDI Panic:** Always audition through `MidiPlayer` / `kurzweil play` / `kurzweil_play_and_record` so Note-Off, Sustain Off (`CC 64=0`), All Notes Off (`CC 123=0`), and All Sound Off (`CC 120=0`) fire cleanly in `finally`.

---

## 2. Standard Workflows

### A. Hardware Check & Audio Input Discovery
1. Check MIDI identity, active channel, and the live 16-channel program table:
   - MCP: `kurzweil_status()`
   - CLI: `uv run kurzweil status`
2. Inspect CoreAudio devices and 1-indexed channel names (e.g. PreSonus `Studio 68c`, channels `3,4`):
   - MCP: `kurzweil_list_audio_devices()` / `kurzweil_probe_audio_inputs(audio_device="Studio 68c")`
   - CLI: `uv run kurzweil audio devices` / `uv run kurzweil audio probe-inputs --audio-device "Studio 68c"`
3. Persist defaults once confirmed:
   - CLI: `uv run kurzweil config set --midi-port PC4 --audio-device "Studio 68c" --input-channels 3,4`

> **macOS Hardware Note:** Accessing live CoreMIDI USB ports and CoreAudio inputs requires running commands outside the sandbox, and the terminal/IDE must have macOS **Microphone** permission (`System Settings -> Privacy & Security -> Microphone`). An all-zero buffer error indicates missing Microphone TCC permission.

### B. Prompt-Driven Sound Design & Multi Control
- **Mode & Selection:**
  - `kurzweil_set_mode("program")` / `kurzweil_set_mode("multi")`
  - `kurzweil_select_program(program_id, channel=0)` / `kurzweil_select_multi(multi_id)`
  - `kurzweil_read_object("program" | "multi" | "fx_chain", object_id)`
  - `kurzweil_list_objects("program", id_start=4096, id_end=4200, user_only=True)`
- **Cached FX Chain Catalog (Avoid Full USB-MIDI Sweeps):**
  - Search `data/pc4_fx_catalog.json` first (**2,727** PC4 OS 4.46 FX Chains: 2,719 Factory + 8 User, with `tags`, `mod_header_hex`, and `virtual_params` CC/label pairs for 394 piano/compressor/dynamics chains) instead of scanning IDs `1..4095` over SysEx.
  - Only call `read_fx_chain` / `list_objects("fx_chain", ...)` when inspecting full box bytes of a specific chain ID or refreshing newly saved User FX Chains (`4096+`).
  - See `docs/pc4_protocol_reference.md` for verified `Dump_Send` flags (`0x01`/`0x03`/`0x11`), `FX_CHAIN` `BOX_0..BOX_15` (`0x10..0x1F`) & 384B `BASE_AND_BOXES` offsets, Program `common[0x54:0x56]` Insert FX ID, Compressor `FX_PRESET` IDs (`330..348`), and `vast.alg.*` NRPN aliases.
- **Live Volatile Editing:**
  - `kurzweil_edit_param(param_path="space.sub.page.param", value=..., channel=0)` (CC 110–119 NRPN/KSA)
  - `kurzweil_send_cc(cc=74, value=96, channel=0)` (real-time timbre/FX controllers)
  - `kurzweil_import_dx7(syx_path="patch.syx")` (validates and sends 163B VCED or 4104B VMEM to PC4's 6-op FM engine)
- **Audition + Hear Back:**
  - `kurzweil_play_and_record(notes=["C4", "E4", "G4", "B4"], velocity=90, duration_s=1.5, audio_device="Studio 68c", input_channels="3,4", output_wav="captures/audition.wav")`
  - Inspect the returned `peak_dbfs`, `snr_db`, `clipping`, and `warnings`, then listen directly to `audio_path` via `read_file`.
- **Save Only When Ready:**
  - `kurzweil_scratch_save_as("program", "MY PATCH", first_empty_user=True)` (or CLI `uv run kurzweil scratch save-as program "MY PATCH" --first-empty-user`) automatically detects the PC4's active channel, finds the first empty User slot in `O(log N)` probes, commits via verified `cmd=0x02, flag=0x11` (`commit_edit_buffer_program`), verifies Flash persistence via readback, and selects the new Program directly on the PC4 front-panel screen.
  - Leave `first_empty_user=False` (default) for temporary scratch tests in `4900–4999`, and clean up scratch slots when finished.

### C. Fast Closed-Loop Song Tone Cloning (Preferred One-Shot Workflow)
> **Speed & Convergence Best Practices:**
> - **Use a single agent** (avoid `/swarm` for live single-PC4 cloning — the keyboard is a single physical resource and multi-agent turns add 10–30× latency).
> - **Persist config once** (`uv run kurzweil config set --midi-port PC4 --audio-device "Studio 68c" --input-channels 3,4`) so hardware discovery isn't repeated.
> - **Prefer `kurzweil clone auto` / `kurzweil_clone_auto`** to run Stage 0 → Phase A → Phase C → Phase D inside **one persistent process** with a single open CoreAudio stream, cached `<80 ms` fast loss, dead-knob pruning, early stopping, and built-in parametric DX7 6-op FM EP optimization — then do **at most 1–2 targeted multimodal `read_file` A/B checks** on the winning `ab_wav` + `compare_png`.

1. **One-Shot Fast Pipeline (`clone auto`):**
   - CLI: `uv run kurzweil clone auto "stem.mp3" --start 0:10 --end 0:20 --separate none --instrument ep --programs 4166,4189,4192 --include-dx7-ep --trials 15 --save-name "MY FM EP"`
   - MCP: `kurzweil_clone_auto(audio_file="stem.mp3", start="0:10", end="0:20", instrument="ep", separate_backend="none", programs=[4166, 4189, 4192], include_dx7_ep=True, max_trials=15, save_name="MY FM EP")`
   - Automatically auto-slices the cleanest single chord/note event (`1.2–2.8 s`) so target & PC4 match in length and envelope, auditions candidate PC4 Programs + parametric DX7 6-op FM EP (`fm_tine_level`, `fm_tine_decay`, `fm_body_level`, `fm_body_decay`, `fm_detune`, `fm_release`), optimizes with `optuna` TPE / `adaptive_coordinate` + dead-knob pruning, runs fast multi-register verification, and (if `save_name` is set) commits, verifies readback, and selects the new Program on the PC4.
2. **Optional Multimodal Polish (1–2 turns max):**
   - Inspect ONLY the winning `ab_wav`, `compare_png`, and `metrics_json` via `read_file`.
   - If fine polish is needed, call `kurzweil_clone_iterate(session_dir=..., params=...)` (active channel is auto-detected) and save with `kurzweil_scratch_save_as("program", "MY FM EP", first_empty_user=True)`.
