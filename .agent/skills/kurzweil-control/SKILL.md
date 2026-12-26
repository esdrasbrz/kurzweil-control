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
- **Live Volatile Editing:**
  - `kurzweil_edit_param(param_path="space.sub.page.param", value=..., channel=0)` (CC 110–119 NRPN/KSA)
  - `kurzweil_send_cc(cc=74, value=96, channel=0)` (real-time timbre/FX controllers)
  - `kurzweil_import_dx7(syx_path="patch.syx")` (validates and sends 163B VCED or 4104B VMEM to PC4's 6-op FM engine)
- **Audition + Hear Back:**
  - `kurzweil_play_and_record(notes=["C4", "E4", "G4", "B4"], velocity=90, duration_s=1.5, audio_device="Studio 68c", input_channels="3,4", output_wav="captures/audition.wav")`
  - Inspect the returned `peak_dbfs`, `snr_db`, `clipping`, and `warnings`, then listen directly to `audio_path` via `read_file`.
- **Save Only When Ready:**
  - `kurzweil_scratch_save_as("program", "MY PATCH")` (auto-allocates empty slot in `4900–4999`) or pass an explicit empty User slot `>= 4096`.
  - Clean up temporary scratch tests with `kurzweil_scratch_delete("program", slot)`.

### C. Closed-Loop Song Tone Cloning (4-Phase HIL Workflow)
1. **Stage 0 — Target Isolation & Timbre Profiling:**
   - Call `kurzweil_clone_start(audio_file="song.mp3", start="0:32", end="0:42", instrument="synth", separate_backend="auto", audio_device="Studio 68c", input_channels="3,4")` (use `separate_backend="none"` for already-isolated samples).
   - Inspect the returned `target_profile` (predicted PC4 engine: `vast_va` / `fm_6op` / `rompler_keymap` / `kb3_organ`, ADSR, filter slope/poles, centroid, stereo width, reverb RT60) and extracted `stimulus`.
2. **Phase A — Fast Factory Audition (Optional):**
   - Run `uv run kurzweil clone audition --session <dir> --programs 1,43,128` to find the closest starting Program.
3. **Phase B — Coarse Multimodal AI-Guided Refinement:**
   - Call `kurzweil_clone_iterate(session_dir=..., params={"cutoff": 72, "resonance": 45, "attack": 20, "reverb_mix": 35})`.
   - **Listen and look directly** using `read_file` on:
     - `ab_wav` (`iter_NNN_ab.wav`: `[Target] -> 300ms silence -> [PC4]`)
     - `compare_png` (`iter_NNN_compare.png`: 4-panel spectrograms, signed diff, ADSR & centroid overlay)
     - `metrics_json` (`iter_NNN_metrics.json`: MR-STFT, Log-Mel, MFCC, feature deltas, synthesis advice)
   - Adjust parameters in acoustic dependency order: **Engine/Source/FM -> ADSR -> Filter/EQ -> LFO/Chorus/Reverb**.
4. **Phase C — Automated Fine Optimization:**
   - Call `kurzweil_clone_optimize(session_dir=..., param_specs=[{"name": "cutoff", "min_val": 20, "max_val": 115, "initial": 72, "integer": True}, ...], method="powell", max_trials=20)`.
   - Inspect the winning `ab_wav` and `compare_png` via `read_file`.
5. **Phase D — Multi-Register & Multi-Velocity Verification:**
   - Run `uv run kurzweil clone verify --session <dir> --notes C3,C4,C5 --velocities 55,110` to confirm keytracking and velocity response before asking the user which empty User slot to save into.
