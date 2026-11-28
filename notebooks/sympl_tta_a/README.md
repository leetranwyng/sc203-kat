# SymPL + OA2 â€” configuration A

Start with `sympl_oa2_tta_A_sanity.ipynb`, then use the full notebook after inspecting the gate and gallery. Both clone a **fixed runtime SHA**, not a moving branch. No baseline replay, other agent output, local untracked notebook, or code ZIP is needed.

Implementation: `src/sc203_kat/sympl_tta_a/`. Existing environment and native SymPL snapshots are inherited from `cc722ce3ba68264e34dd7c640ecd6029009629b1`. The original local OA2 notebooks were read as references; their giant embedded baseline list is not required by A.

## Locked recipe and cross-implementation contract

- FP16 Qwen2.5-VL-7B-Instruct revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`; no quantization or weight updates. Four standalone FP32 soft embeddings.
- Initialization: substitute `OBJECT` into the native fixed refinement prompt, strip outer whitespace, tokenize without special tokens, discard special/image tokens and copy embeddings of the first four IDs. `prompt_init.json` records exact text, IDs and SHA256 of little-endian row-major FP32 embeddings. Share this file with configuration C; do not assume matching initialization without checking it.
- Insert four additional text positions after the image's final vision-end token. Extraction and reader use the unmodified native messages, with no soft vectors. True multimodal RoPE and frozen visual features are preserved in selector forwards.
- Score the entire tokenizer sequence for each valid 0-based index. Sum causal token log-probabilities, exclude EOS, apply no length normalization; normalize by softmax across candidates. Ties take the first original proposal.
- Original Grounding DINO proposal order is fixed. Flip integer pixel boxes using `W-xmax, W-xmin`; expand crops 30px exactly as native; flip image pixels before rendering index labels. Do not run DINO on the flip and do not mirror a labeled grid.
- Loss: entropy of the arithmetic mean of the two probability distributions, then average across eligible objects. Exactly one AdamW update for the whole row (LR 1e-3, WD 0, betas .9/.999, eps 1e-8, seed 17). Each view/candidate gradient is recomputed using detached exact entropy coefficients. Fixed scaling 1024 is undone before the optimizer step. No gradient clipping.
- Native singleton, empty and ambiguous-direction policies are recorded. Expressions are rewritten only for explicit image-coordinate left/right qualifiers; other directional references use native selection and do not contribute loss. Zero eligible objects means zero optimizer steps.
- The selected boxes drive fresh unprojection, viewer OA2, native layout and native reader. The prompt/optimizer are destroyed before the reader and after every row, including exceptions.

## Full data and evaluation

Full processes every ID from the official circular TSV at dataset revision `5c90e422b68d0484d50a3ff06b3096ea7d288026`, with its existing image flips and option permutations. No additional data augmentation creates benchmark rows. Front/Behind is explicitly reformulated to Visibility, as requested; both forms and unchanged option letters are stored. Thus the score is the **adapted Visibility protocol**, not an unchanged official Front/Behind evaluation. Other categories go through native SymPL category inference; unsupported/failed execution is retained as wrong, not replaced with a direct Qwen baseline. The exact author evaluator is downloaded for auditing; `summary_A.json` reports strict parsed-option accuracy and circular groups. No LLM judge is silently used.

Each completed ID is written atomically to `rows/ID/result.json`. The atomic aggregate `predictions_A.jsonl` includes pending IDs as well as completed rows; every non-ok status counts as wrong. Resume validates dataset, code, model, recipe and input hashes, restores evidence and skips completed IDs. Interrupted IDs rerun from a fresh prompt. `index.html` uses relative images: copy the output folder with `rows/` to view elsewhere.

## Memory and trace policy

The proven contiguous FP16 Qwen split reserves memory on both T4s. Vision models reside on CPU between calls and temporarily use GPU1. OA2 uses a separate Python 3.11 process with the pinned original preprocessing/vector conversion and returns its model to CPU. Qwen backward uses non-reentrant language-layer checkpointing and one candidate/view graph at a time. Precision is fixed; memory failure does not silently enable quantization. Per-row Qwen peak memory and OA2 process peak memory are recorded separately.

Full output stores object grids, probabilities, selected box, compact scene geometry, depth preview, VLM prompts/responses, OA2 crop/logits and layout. It deliberately avoids copying model/runtime caches or saving a full depth matrix per row. A 0.5GiB output reserve stops cleanly for resume.

## Test status

`verification/edge_fixtures.json` is actual CPU evidence. It verifies reflected crops/proposal identity, directional policy, singleton/empty handling, and exact streamed gradient equivalence including the AdamW update. It is not a Kaggle result. A random tiny multimodal Qwen test is provided as `python -m sc203_kat.sympl_tta_a.test_tiny_qwen report.json` for the pinned Transformers environment.

**Qwen 7B backward and end-to-end Kaggle T4 x2 inference have not been run by the author of this branch.** There are no local CUDA devices. The sanity notebook requires actual nonzero finite gradients and a changed soft prompt on real rows before writing `sanity_gate.json`. A technical gate is independent of answer correctness. Inspect `worker_A.log`, `sanity_gate.json`, `run_state.json` and the gallery before starting full.

Actual tiny multimodal Qwen CPU backward also passed on Transformers 4.57.1 (gradient norm 0.0438434), including a multi-token index, frozen-base verification and reset. See verification/tiny_qwen_backward.json. This is separate from the unexecuted 7B/T4 gate.
