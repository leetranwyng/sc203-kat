# SymPL + OA2 selector TTA B/C

Import the corresponding notebook into Kaggle and select GPU T4 x2 and Internet On. The sanity notebook uses the existing Kaggle trace archive and sorts unique sample IDs as strings. The full notebook downloads the pinned official ccvl/3DSRBench circular TSV, including the encoded benchmark flip images. Use Run All.

B averages four aligned base-model scoring distributions. C makes one AdamW step per benchmark row over the entropy of the mean aligned distributions, then selects using the original grid. The four learnable vectors replace the first four ordinary refinement-text embeddings at their existing positions. Reader calls run with the base model. The C control records the original-grid answer before the update.

Qwen2.5-VL-7B uses FP16 across the two T4 devices. OA2 runs on the second GPU, using the previous OA2 inference precision and offloading between calls. The run manifest records actual placement, revisions and prompt initialization. C measures allocated and reserved GPU memory during backward. Its per-view recomputation implements the derivative of entropy after averaging exactly.

For full evaluation every TSV row retains its original question, choices and benchmark image, including circular rotations. Grounding and selector are attempted across all categories. Six categories have a native reader mapping. Rows from the other categories keep an unsupported status when grounding succeeds, and remain in the official denominator. The front/behind category uses the native forward half-plane layout and maps the result to the original options. The report also includes validity and coverage to make this scope visible.

To resume on another session, attach the saved output directory with run_manifest.json and both prediction JSONL files, then set RESUME_INPUT to that directory. Checkpoints are loaded separately for each sample and mode. Full defaults to eight inference hours per execution to leave time for saving the Kaggle output. Reduce or extend HOURS_PER_RUN as appropriate. The budget is checked between rows. Full keeps hashes and scores for all selector views and omits most image files by default. Enable KEEP_IMAGES to retain the full visual evidence.

The final cell calculates row and official circular scores, joint original/flip correctness, repairs and breaks, coverage and per-row costs. The report works independently of A. If provided, A must pass the manifest, cohort, object and grid comparisons before a C–A comparison is shown.
