# APC-Vis + OA2 and SymPL + OA2: original full 3DSRBench

Four independent Kaggle launchers, each targeting T4 x2 with Internet on:

| Notebook | Inference |
|---|---|
| `apc_vis_oa2_sanity.ipynb` | APC-Vis + OA2 on the shared ten official rows, inline evidence |
| `apc_vis_oa2_full.ipynb` | APC-Vis + OA2 on every official row (or explicit configured shard) |
| `sympl_oa2_sanity.ipynb` | SymPL + OA2 on the same ten official rows, inline evidence |
| `sympl_oa2_full.ipynb` | SymPL + OA2 on every official row (or explicit configured shard) |

Each pipeline runs in its **own** Kaggle T4 x2 session. Full does not read sanity outputs and does not run a pilot, gate, evaluator, accuracy threshold, gallery, comparison or baseline. It performs environment/model setup, official-manifest loading, per-ID inference, incremental evidence persistence and output/count reporting. Sanity calls exactly the same `Pipeline.run` and trace hooks; its notebook adds only image display.

## Inputs and running

No attached Kaggle dataset is mandatory. The pinned public official dataset and model/tool weights download automatically. Optional Kaggle Secret `HF_token` is read without printing it. No SAM 3 access is needed: APC uses SAM ViT-H; SymPL does not call segmentation.

For historical review only, optionally attach **`ltrnnguyn/sc203-apc-trace-for-ablation`**. Sanity selection uses the historical cohort metadata already committed in `src/sc203_kat/sympl_trace/paired_manifest.jsonl`; it does not load baseline predictions or reuse old boxes/crops. `sanity_ids.json` records the six historical IDs, four outside IDs and original/flip pairing. Pixel, original question and option-order matches are recorded independently; historical Visibility wording is not represented as the same input as original Front/Behind. Open the optional old dataset's `original/<ID>/` trace to compare only the matching components. New inference always uses the official image/question/options.

Optional `MODEL_INPUT` is a **complete prepared asset root** containing `assets_manifest.json`, `qwen_model/`, `bert_base_uncased/`, and checkpoints for Grounding DINO and Depth Pro. APC additionally needs `checkpoints/sam_vit_h_4b8939.pth`. Historical full prepared asset bundles with the same Qwen SHA may be used; a raw Qwen-only dataset is insufficient. OA2 is downloaded to its separate runtime environment automatically.

Use Run All. For a fresh full run leave `RESUME_INPUT=None`, `NUM_SHARDS=1`, `SHARD_INDEX=0`. Outputs are under `/kaggle/working/apc_vis_oa2_full/` or `/kaggle/working/sympl_oa2_full/` (sanity uses `_sanity`). Use Kaggle's Output download to obtain the **entire directory**, with `evidence/` and `artifacts/`. Runtime, environments, compiled extensions and weights live under `/kaggle/temp/` and are not copied into Output.

For resume, upload/attach the prior full output and set `RESUME_INPUT` to its root containing `run_manifest.json`. The recipe, pipeline, dataset, row inputs, code and model identity must match. Each completed row's referenced artifacts are rehashed before it is skipped. A truncated/missing/corrupt row is rerun; completed error records with valid evidence are retained. Incomplete local attempts are preserved separately. The same row ID is one logical prediction regardless of shared image names.

For multiple sessions use a fixed `NUM_SHARDS=N` and run each `SHARD_INDEX` in `0..N-1`. Assignment is official manifest position modulo N and is identical in both pipelines. Default N=1 includes all rows. Each shard reports the official total, its assigned rows and missing IDs. This is an explicit user choice; the runner does not select a smaller sample set or turn off traces on its own. A 1.5GiB storage reserve checkpoints and reports remaining IDs; resume the same shard on another session. Full lossless traces can exceed one Kaggle session's time/output capacity.

## Original data, supported coverage and separation of gold

Both pipelines load `ccvl/3DSRBench` revision `5c90e422b68d0484d50a3ff06b3096ea7d288026`, file `3dsrbench_v1_vlmevalkit_circular.tsv`. Preserve index, qid, question, option order, category, raw metadata and materialized flip images. Forward/chained image references are resolved without applying another flip. No category filter is applied. The manifest identity and TSV checksum are recorded so the two runs can be verified to use the same data.

`manifest.jsonl` excludes gold; `labels.jsonl` is a separate output for later evaluation. The pipeline receives only row ID, original question, ordered options, category and image. Options are appended to the question using the old APC full-run format. No outer Front/Behind-to-Visibility conversion is made. APC's native question abstraction and SymPL's layout prompts remain in the trace; original and reformulated prompts are both available. SymPL retains dataset category mapping for Left/Right and Facing; other categories, including original Front/Behind, use native category inference. This extends the attempted scope, not the algorithms' verified capabilities. Unsupported/native failures remain explicit records and are never replaced by direct-Qwen answers.

The SymPL notebooks record the adapter in `run_manifest.json`. Official binary Front/Behind uses a single-target layout split at the viewer's forward half-plane, using the signed distance along the OA2 orientation and the Qwen layout reader. The official higher-location template uses both complete option phrases as camera-view object names in a stable order. This is an adapted SymPL + OA2 variant; retain its manifest when comparing with earlier runs. Sanity includes the original regression rows `4798`, `4802`, `1`, and `3`.

Original Front/Behind and historical Visibility runs use different questions and scoring inputs. These notebooks save inference results for later scoring.

## Model/runtime identity and changes

- Qwen: `Qwen/Qwen2.5-VL-7B-Instruct`, revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, FP16 SDPA, no quantization, native chat/prompt templates, greedy inference, max 1024 intermediate tokens; APC final mapping remains capped at 512. No TTA, ReCLIP or LoRA is enabled or imported.
- OA2: `SpatialVision/Orient-Anything-V2` commit `73b11c9dc83e84daeb563d0c766831f2c66b0a18`; checkpoint `Viglong/OriAnyV2_ckpt` revision `34fe2ecbdb987a0fb98437af00600f22a0fdfb99`; `demo_ckpts/rotmod_realrotaug_best.pt`, SHA256 `7b6b7f258d32b95123b9d023005ecca357d8ab944fb83476f532d3cf7a2295eb`.
- OA2 uses actual tight RGB crops and official `preprocess_images(..., mode='pad')`; 900 logits and argmax azimuth/elevation/roll are retained with `symmetry_alpha`. The validated vector formula is preserved, including roll. Constructor dtype, actual parameter dtypes and processed-input dtype are recorded separately rather than assuming all weights share one dtype.
- APC uses OA2 for **every native orientation call**, including viewer and target. Viewer is resolved later in APC's native order; OA records are annotated with final role after that stage. SymPL uses OA2 only for its viewer. No historical viewer crop is precached. Cache identity includes actual crop pixels, preprocessing worker and pinned OA2 identity; all cached artifacts are verified.
- Qwen is partitioned across both GPUs using each old pipeline's device-map planner. DINO, Depth Pro and APC SAM move to GPU1 only for their native calls and park on CPU afterwards. OA2 uses the same separate Python3.11/Torch2.4.1 environment and physical GPU1, returning to CPU after each call. Per-row main-process peak memory and per-OA2-process peak memory are separate fields.
- Reuse pinned SymPL/APC source snapshots and successful compatibility patches, including APC's explicit viewer-resolution repair. Python3.10/uv avoids the kernel's ensurepip/Python3.13 problem; CUDA12.4 native builds and Xvfb remain explicit. New trace-only patches record APC intrinsics, align Depth Pro's input with weight placement, set DINO's actual device and hash unsafe grid filenames. They do not change the native selector prompt, proposal order, index parser/fallback or thresholds (APC .05/.05, SymPL .03/.03).

## Output contract and stages

`predictions.jsonl` contains one completed logical record per official row ID, including prediction or error/invalid/unsupported status, stage, reason, raw output and elapsed time. During interruption, pending IDs are listed in `run_summary.json`; completed records remain usable. Per-ID atomic `evidence/ID/result.json` is the recovery source. `trace_index.jsonl` links each row to all stage calls and verified artifact hashes. `errors.jsonl` preserves original exceptions and tracebacks. `run_summary.json` reports counts, remaining IDs and output locations only.

Every native stage call records named or positional inputs, outputs, runtime, parent-call ID and model revision links in `evidence/ID/calls.jsonl`. Large numeric arrays are losslessly stored as compressed NPZ (`np.load(...,allow_pickle=False)['value']`); this includes raw depth, masks, intrinsics, geometry and OA2 logits/processed tensor. Arrays are not replaced with previews. Images are content-addressed PNGs. Relative artifact paths resolve from the output root after download.

| Pipeline | Native recorded stages |
|---|---|
| APC | object extraction; detection preprocessing; raw DINO boxes/scores/phrases and native top-k; native crop-grid selection; depth; SAM masks; mask-supported 3D unprojection with exact K; every OA2 call; scene abstraction; reference viewer; perspective change; question/color abstraction; visual render; each VLM reader and final option-mapping call |
| SymPL | object extraction; viewer selection; native category inference when used; DINO/proposals/native selector; depth + K; bbox-supported 3D coordinates; viewer OA2; top view and reference-frame change; 2D projection; abstraction; partition; localization/layout; native layout reader |

`objects.json` stores native proposal order, selected box, selected original index, raw selector response and parser/default behavior. The actual crop-grid and every other VLM image are captured from `process_messages`, in message/content order; text-only calls explicitly say `text_only=true`. `oa2/NNN/orientation.json` links object ID/role, crop, logits, preprocessed tensor, angles, vector and cache provenance. `*_boxes.json` and `oa2_arrow_*.json` point to **illustrations**, not replacement model inputs. Arrow projections cannot by themselves certify a 3D orientation; the full vector and convention are retained. Stages that are not reached produce no fabricated output; earlier stages and original traceback are kept.

## Verification status

See `verification/` for actual local CPU checks and public-clone/CI status. Unit tests cover all-category/original-wording loading, gold separation, ten-row deterministic shared selection, original/flip metadata, lossless array persistence, ordered VLM images, text-only records and artifact-corruption recovery. Neither pipeline has been executed on Kaggle T4 x2 in this delivery. The user runs sanity, inspects its image chain and independently starts full. No sanity result is required by full.
