# Kurzweil PC4 OS 4.46 Native SysEx & Binary Protocol Reference

Passively extracted from `PC4 SoundEditor.app` (unstripped symbols) and verified on live Kurzweil PC4 OS 4.46 hardware (`F0 07 46 01 <dev> <cmd> ... F7`).

---

## 1. `Dump_Request` / `Dump_Send` Framing (`_Model_Module.Dump_Send`)

```text
F0 07 46 01 <dev> <cmd> <id_hi> <id_lo> <mode_or_ch> <section> <sub_idx> <flag> [20B ASCII name] [7-bit LSB payload] F7
```

| Byte | Field | Verified Values |
| --- | --- | --- |
| `5` | `cmd` | `0x02` Program, `0x04` Master (read-only), `0x05` V.A.S.T. Alg, `0x0B` Multi/Setup, `0x0C` FX Preset, `0x0D` FX Chain |
| `6..7` | `object_id` | 14-bit big-endian (`(id >> 7) & 0x7F`, `id & 0x7F`) |
| `8` | `mode_or_ch` | `0x00..0x0F` = volatile Edit Buffer on MIDI channel `0..15`; `0x20` = ROM/User Flash by `object_id` |
| `9` | `section` | Command-specific section selector (see tables below) |
| `10` | `sub_idx` | Sub-index (layer index, zone index, etc.) |
| `11` | `flag` | **`0x00`** = Dump Request (read)<br>**`0x01`** = Dump Send section data write (`Write_ProgCom`, `Write_SetupBase`, `FXChainClass.Spool`)<br>**`0x03`** = Dump Send metadata write (`Write_Prog_Info`, `Write_Prog_VPS`)<br>**`0x11`** = Write Commit (`Write_Prog_Obj`, `Write_FXChain_Obj`, `Write_Setup_Obj`) |

> **Hardware Safety:** On PC4 OS 4.46, sending `mode_or_ch >= 0x10` (other than `0x20`) on `cmd=0x05` stalls the SysEx responder until USB replug. Always validate via `SafetyGuard`.

---

## 2. Section Tables by Command

### Program (`cmd = 0x02`)
| Section | Name | Notes |
| --- | --- | --- |
| `0x00` | `COMMON` | 20B ASCII name + 133B payload. **Offset `0x54..0x55` (`uint16` BE) = Insert FX Chain ID** (verified live: Program `5` = `0x099F` / `2463`). |
| `0x01` | `VAST_LAYER` | `sub_idx` = `0..31` |
| `0x02` | `KB3` | KB3 organ parameters |
| `0x03` | `SUMMARY` | Layer/controller summary |
| `0x04` | `INFO` | Controller parameter labels (written with `flag=0x03`) |
| `0x05` | `VPT` | Virtual parameter table (written with `flag=0x03`) |
| `0x06` | `ARP` | Arpeggiator |
| `0x07` | `EXTRA` | Extra program metadata |
| `0x09` | `FM_LAYER` | 6-op FM layer (`sub_idx` = `0..31`) |
| `0x0A` | `CC_SEQ` | CC Sequencer |
| `0x0B` | `PAD` | Pad assignments |

### FX Chain (`cmd = 0x0D`)
| Section | Name | Notes |
| --- | --- | --- |
| `0x00` | `BASE_AND_BOXES` | 20B ASCII name + **384B** payload (see binary layout below) |
| `0x04` | `VIRTUAL_PARAMS` | Length-prefixed ASCII controller labels; MIDI CC sits at `label_start - 5` |
| `0x10..0x1F` | `BOX_0..BOX_15` | Individual FX box parameter payloads (`_DumpReq_Module.ASK_FX_CHAINBOX`, `section = 0x10 + box_idx`). Payload starts with `>HHH`: `(magic=3, alg_id, param_count)` followed by `param_count` signed `int16` BE parameter words. |

#### `FX_CHAIN` `BASE_AND_BOXES` (384 B) Binary Layout
| Offset | Size | Encoding | Meaning |
| --- | --- | --- | --- |
| `0x22..0x31` | 16 B | 4 × 4 B | Quick-Assign Switch/Slider pairs (`18 09 <cc_a> <cc_b>`) |
| `0x32..0x15D` | 300 B | 30 × 10 B | FX Mod slots (`>HHhHh`: `box_idx, param_id, adjust_i16, src_cc, depth_i16`). Empty slot: `ff ff ff ff 00 00 00 00 00 00`. |
| `0x15E..0x15F` | 2 B | `uint16` BE | `num_boxes` (`0..16`) |
| `0x160..0x17F` | 32 B | 16 × `uint16` BE | `FX_PRESET` IDs for boxes `0..15` |

### Multi / Setup (`cmd = 0x0B`)
| Section | Name |
| --- | --- |
| `0x00` | `BASE` (written with `flag=0x01`, committed with `flag=0x11`) |
| `0x01` | `FX` |
| `0x02` | `ZONE` (`sub_idx` = `0..15`) |
| `0x03` | `SUMMARY` |
| `0x04` | `CC_SEQ` |
| `0x05` | `ZONE_ADDITIONAL` (`sub_idx` = `0..15`) |

---

## 3. Verified Direct Control Commands (`_Master_Module`)

| Opcode | Name | Arguments |
| --- | --- | --- |
| `0x11` | `SELECT_MULTI` | `id_hi, id_lo` |
| `0x12` | `FXBOX_ENTER` | `ch` |
| `0x13` | `FXBOX_LEAVE` | `ch` |
| `0x20` | `SELECT_PROGRAM` | `ch, id_hi, id_lo` |
| `0x23` | `FXBOX_INSERT` | `ch, box_idx` (`0..15`) |
| `0x24` | `FXBOX_DELETE` | `ch, box_idx` |
| `0x25` | `FXBOX_BYPASS` | `ch, box_idx` |
| `0x26` | `FXBOX_UNBYPASS` | `ch, box_idx` |
| `0x30` | `MODE_PROGRAM` | *(none)* |
| `0x31` | `MODE_MULTI` | *(none)* |
| `0x33` | `GET_CHANNEL` | *(none)* → reply byte `11` = `0..15` |
| `0x40` | `SET_CHANNEL` | `ch` |
| `0x48` | `FXBOX_CHANGE` | `ch, box_idx, preset_hi, preset_lo` |

---

## 4. Live Edit Buffer NRPN Aliases (CC 110–119)

| Alias | `space` | `sub` | `page` | `hi` | `lo` | Source Method |
| --- | --- | --- | --- | --- | --- | --- |
| `system.mode` | `0x0C` | `0` | `0` | `0` | `0x0B` | `COM_Mode_Frt` (`1`=Program, `2`=Multi) |
| `vast.alg.input` | `0x0B` | `0` | `0` | `0` | `0x01` | `AL_Input_no` |
| `vast.alg.output` | `0x0B` | `0` | `0` | `0` | `0x03` | `AL_Output_no` |
| `vast.alg.out_mode` | `0x0B` | `0` | `0` | `0` | `0x04` | `AL_Out_Mode` |
| `vast.alg.connect` | `0x0B` | `0` | `0` | `0` | `0x05` | `AL_Connect_no` |
| `vast.alg.enter` | `0x0B` | `0` | `0` | `0` | `0x06` | `COM_ALGEnter` |
| `vast.alg.save` *(flash)* | `0x0B` | `0` | `0` | `0` | `0x07` | `COM_ALGSave` |
| `vast.alg.leave` | `0x0B` | `0` | `0` | `0` | `0x08` | `COM_ALGLeave` |

---

## 5. PC4 Compressor `FX_PRESET` IDs (`cmd = 0x0C`)

| ID | Hex | Name | Notes |
| --- | --- | --- | --- |
| `330` | `0x014A` | `HardKneeCompress` | 12 params |
| `331` | `0x014B` | `SoftKneeCompress` | 12 params (transparent acoustic piano) |
| `332` | `0x014C` | `Compress w/SC EQ` | Soft-knee (`0x014B` core) + sidechain EQ; Param `0`=In/Out, `8`=Out Gain, `10`=Threshold, `11`=Makeup Gain |
| `333` | `0x014D` | `Opto Compress` | 14 params (warm, program-dependent) |
| `334` | `0x014E` | `Opto Comprs SCEQ` | Opto + sidechain EQ |
| `335` | `0x014F` | `Band Compress` | Single-band selective |
| `336` | `0x0150` | `3 Band Compress` | Multi-band compressor |
| `337` | `0x0151` | `3 Band Comp No Z` | Multi-band (zero-latency variant) |
| `347` | `0x015B` | `Dual SKCompress` | Dual soft-knee |
| `348` | `0x015C` | `Dual Comprs SCEQ` | Dual + sidechain EQ |
