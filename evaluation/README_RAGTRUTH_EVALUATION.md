# RAGTruth final evaluation patch (fast relevance-prefilter version)

This patch keeps the original project filenames and leaves the Streamlit-facing `verify_claim()` function in place. It changes only the evaluation path to use `verify_claims_batch_fast()`.

## Speed changes
- Applies the application's existing relevance gate before NLI inference. Candidate sentences that cannot affect SUPPORTED/CONTRADICTED decisions are not passed through DeBERTa.
- Batches remaining NLI pairs; starts at batch size 16 by default and halves the batch on CUDA OOM (16 -> 8 -> 4 -> 2 -> 1).
- Caches deterministic evidence sentence splitting and tokenization, plus exact NLI premise/claim pairs.
- Corrects ETA calculation so checkpointed responses are not counted as work completed during the current process.

## Evaluation consistency note
The NLI model, label mapping, configured thresholds, claim extractor, and decisive-verdict relevance conditions are unchanged. For abstentions, diagnostic evidence is chosen lexically rather than by scoring every irrelevant sentence; the verdict remains INSUFFICIENT EVIDENCE with confidence 0.0. This is an evaluation-only optimization. The Streamlit app continues to use `verify_claim()`.

## Installation
1. Stop the running evaluation with Ctrl+C.
2. Back up `src/nli_verifier.py` and `evaluation/evaluate_ragtruth_final.py`.
3. Keep your old checkpoint, but rename it so the final run does not mix outputs from two evaluator versions:
   `Rename-Item outputs\ragtruth_full_test_evaluation.json.progress.jsonl outputs\ragtruth_full_test_evaluation_previous.progress.jsonl`
4. Extract this ZIP into the project root, replacing only the two matching files. Do not replace whole folders.
5. Run the command below.

```powershell
python -m evaluation.evaluate_ragtruth_final --responses "data/ragtruth/response.jsonl" --sources "data/ragtruth/source_info.jsonl" --split test --limit 0 --max-claims 0 --batch-size 16 --progress-every 10 --output outputs/ragtruth_full_test_evaluation.json
```

If CUDA OOM occurs, the evaluator automatically halves the batch and retries. If batch size 1 still cannot fit, it falls back to CPU. Runtime depends on how many sentences pass the relevance gate, GPU load, and response lengths; no fixed completion time is guaranteed.
