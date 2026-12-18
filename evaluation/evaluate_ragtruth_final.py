"""RAGTruth evaluation with batched NLI inference, live progress and per-response checkpoints.

This evaluates the application's NLI claim verifier against RAGTruth response
annotations. It does not regenerate answers or rerun PDF retrieval/self-correction.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _flatten(value):
    if isinstance(value, dict):
        return " ".join(
            _flatten(v)
            for key, v in value.items()
            if v is not None
            and str(key).lower() not in {"question", "prompt", "instruction"}
        )
    if isinstance(value, list):
        return " ".join(_flatten(item) for item in value)
    return "" if value is None else str(value)


def _has_hallucination(labels):
    for label in labels or []:
        if not isinstance(label, dict):
            continue
        implicit = label.get("implicit_true", False)
        label_type = str(label.get("label_type", "")).strip().lower()
        if implicit is True or str(implicit).lower() == "true":
            continue
        if label_type == "implicit_true":
            continue
        return True
    return False


def _read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc


def _aggregate_claim_verdicts(claim_results):
    verdicts = [str(r.get("verdict", "")).strip().upper() for r in claim_results]
    if any(v == "CONTRADICTED" for v in verdicts):
        return 1
    if not verdicts or any(v != "SUPPORTED" for v in verdicts):
        return None
    return 0


def _binary_metrics(y_true, y_pred):
    if not y_true:
        return {
            "responses": 0, "accuracy": None, "precision": None,
            "recall": None, "f1": None,
            "classification_report": "No non-abstained responses.",
            "confusion_matrix": [[0, 0], [0, 0]],
        }
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average="binary", zero_division=0
    )
    return {
        "responses": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1],
            target_names=["faithful", "hallucinated"], zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def _eligible(response, source_by_id, context_by_id, split):
    if split and split.lower() != "all":
        if str(response.get("split", "")).lower() != split.lower():
            return False
    if str(response.get("quality", "good")).lower() != "good":
        return False
    source_id = str(response.get("source_id"))
    if source_id not in source_by_id:
        return False
    if not str(response.get("response", "")).strip():
        return False
    if not context_by_id.get(source_id, "").strip():
        return False
    return True


def evaluate(
    response_file,
    source_file,
    split="test",
    limit=0,
    max_claims=0,
    output="outputs/ragtruth_full_test_evaluation.json",
    batch_size=8,
    progress_every=5,
):
    from src import config
    from src.claim_extractor import extract_claims
    from src.nli_verifier import (
        verify_claims_batch_fast,
        get_nli_runtime_info,
    )

    started = time.monotonic()
    print("Loading RAGTruth source information...", flush=True)
    source_by_id = {
        str(row["source_id"]): row
        for row in _read_jsonl(source_file)
        if row.get("source_id") is not None
    }
    context_by_id = {
        sid: _flatten(row.get("source_info", ""))
        for sid, row in source_by_id.items()
    }
    print(f"Loaded {len(source_by_id):,} source records.", flush=True)

    print("Counting eligible responses for progress estimation...", flush=True)
    eligible_total = sum(
        1 for response in _read_jsonl(response_file)
        if _eligible(response, source_by_id, context_by_id, split)
    )
    if limit and limit > 0:
        eligible_total = min(eligible_total, limit)
    if eligible_total == 0:
        raise RuntimeError("No eligible responses found for this split.")
    print(f"Eligible responses in selected split: {eligible_total:,}", flush=True)

    print("Loading NLI model (first run may take a little while)...", flush=True)
    initial_runtime_info = get_nli_runtime_info()
    print(
        f"Model: {initial_runtime_info['model']} | Device: {initial_runtime_info['device']} | "
        f"Starting batch size: {batch_size} | Fast relevance prefilter: ON",
        flush=True,
    )

    rows = []
    skipped = 0
    total_claims = 0
    total_nli_pairs = 0
    total_candidate_sentences = 0
    total_relevant_sentences = 0
    total_filtered_sentences = 0
    total_cache_hits = 0
    newly_evaluated = 0
    evaluation_mode = "ragtruth_final_subject_predicate_gate_selected_pair_audit"
    verdict_counts = {
        "SUPPORTED": 0,
        "CONTRADICTED": 0,
        "INSUFFICIENT EVIDENCE": 0,
        "OTHER_OR_UNKNOWN": 0,
    }

    out = Path(output)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep checkpoints from previous evaluator logic untouched. A new mode gets
    # its own checkpoint so stale verdicts can never be silently mixed in.
    progress_path = out.with_suffix(out.suffix + ".final.progress.jsonl")
    # Resume completed responses from an earlier interrupted run.
    completed_keys = set()
    if progress_path.exists():
        for saved in _read_jsonl(progress_path):
            saved_mode = saved.get("evaluation_mode")
            if saved_mode != evaluation_mode:
                raise RuntimeError(
                    "The existing checkpoint was created by a different evaluator version. "
                    "To keep the final benchmark consistent, rename the old checkpoint "
                    "(do not delete it) and start a fresh run."
                )
            rows.append(saved)
            completed_keys.add((str(saved.get("response_id", "")), str(saved.get("source_id", ""))))
        if rows:
            print(f"Resuming from checkpoint: {len(rows):,} responses already completed.", flush=True)
            for saved in rows:
                for item in saved.get("claims", []):
                    verdict = str(item.get("verdict", "")).strip().upper()
                    if verdict in verdict_counts:
                        verdict_counts[verdict] += 1
                    else:
                        verdict_counts["OTHER_OR_UNKNOWN"] += 1
                total_claims += int(saved.get("claim_count", len(saved.get("claims", []))))
                # These counters belong to each checkpoint row, not just the
                # final row loaded from the JSONL file.
                saved_stats = saved.get("pair_stats", {})
                total_nli_pairs += int(saved_stats.get("nli_pairs", 0))
                total_candidate_sentences += int(saved_stats.get("candidate_sentences", 0))
                total_relevant_sentences += int(saved_stats.get("relevant_sentences", 0))
                total_filtered_sentences += int(saved_stats.get("filtered_irrelevant_sentences", 0))
                total_cache_hits += int(saved_stats.get("cache_hits", 0))

    # Append so an interrupted run can continue without discarding completed work.
    progress_stream = progress_path.open("a", encoding="utf-8")

    try:
        for response in _read_jsonl(response_file):
            if split and split.lower() != "all":
                if str(response.get("split", "")).lower() != split.lower():
                    continue
            if not _eligible(response, source_by_id, context_by_id, split):
                skipped += 1
                continue

            source_id = str(response.get("source_id"))
            response_key = (str(response.get("id", "")), source_id)
            if response_key in completed_keys:
                continue
            source = source_by_id[source_id]
            answer = str(response.get("response", "")).strip()
            claims = extract_claims(answer)
            if max_claims and max_claims > 0:
                claims = claims[:max_claims]

            evidence = [{
                "text": context_by_id[source_id],
                "source": f"RAGTruth:{source.get('source', 'source')}",
                "page": 1,
                "similarity": 1.0,
            }]

            pair_progress_state = {"last_print": 0}

            def pair_progress(done, total):
                # Avoid flooding PowerShell while still showing work inside
                # a long response with thousands of premise/claim pairs.
                if done == total or done - pair_progress_state["last_print"] >= batch_size * 20:
                    pair_progress_state["last_print"] = done
                    print(
                        f"\r  Current response NLI pairs: {done:,}/{total:,}",
                        end="", flush=True,
                    )
                    if done == total:
                        print("", flush=True)

            claim_results, pair_stats = verify_claims_batch_fast(
                claims,
                evidence,
                batch_size=batch_size,
                progress_callback=pair_progress,
                return_stats=True,
            )
            total_nli_pairs += pair_stats["nli_pairs"]
            total_candidate_sentences += pair_stats["candidate_sentences"]
            total_relevant_sentences += pair_stats["relevant_sentences"]
            total_filtered_sentences += pair_stats["filtered_irrelevant_sentences"]
            total_cache_hits += pair_stats["cache_hits"]
            total_claims += len(claim_results)
            for result in claim_results:
                verdict = str(result.get("verdict", "")).strip().upper()
                if verdict in verdict_counts:
                    verdict_counts[verdict] += 1
                else:
                    verdict_counts["OTHER_OR_UNKNOWN"] += 1

            prediction = _aggregate_claim_verdicts(claim_results)
            gold = int(_has_hallucination(response.get("labels", [])))
            row = {
                "evaluation_mode": evaluation_mode,
                "response_id": str(response.get("id", "")),
                "source_id": source_id,
                "task_type": source.get("task_type", "unknown"),
                "gold_hallucination": gold,
                "predicted_hallucination": prediction,
                "prediction_status": (
                    "ABSTAIN" if prediction is None
                    else "HALLUCINATED" if prediction == 1
                    else "FAITHFUL"
                ),
                "claim_count": len(claims),
                "pair_stats": pair_stats,
                "claims": [
                    {
                        "claim": str(result.get("claim", claim)),
                        "verdict": str(result.get("verdict", "UNKNOWN")).upper(),
                        "confidence": result.get("confidence"),
                        "scores": result.get("scores", {}),
                        "explanation": result.get("explanation", ""),
                        "evidence": result.get("evidence", []),
                        "pair_diagnostics": result.get("pair_diagnostics", []),
                    }
                    for claim, result in zip(claims, claim_results)
                ],
                "response_preview": answer[:500],
            }
            rows.append(row)
            completed_keys.add(response_key)
            progress_stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            progress_stream.flush()

            done_responses = len(rows)
            newly_evaluated += 1
            elapsed = time.monotonic() - started
            rate = newly_evaluated / elapsed if elapsed > 0 else 0.0
            remaining = max(0, eligible_total - done_responses)
            eta_seconds = remaining / rate if rate > 0 else 0.0
            if (
                done_responses == 1
                or done_responses % max(1, progress_every) == 0
                or done_responses == eligible_total
            ):
                print(
                    f"\rResponses: {done_responses:,}/{eligible_total:,} "
                    f"({done_responses / eligible_total:.1%}) | "
                    f"Claims: {total_claims:,} | "
                    f"Elapsed: {elapsed/60:.1f} min | "
                    f"ETA: {eta_seconds/60:.1f} min",
                    flush=True,
                )
            if limit and limit > 0 and done_responses >= limit:
                break
    finally:
        progress_stream.close()

    if not rows:
        raise RuntimeError(
            f"No usable RAGTruth rows evaluated for split={split!r}."
        )

    covered = [r for r in rows if r["predicted_hallucination"] is not None]
    abstained = [r for r in rows if r["predicted_hallucination"] is None]
    binary = _binary_metrics(
        [r["gold_hallucination"] for r in covered],
        [r["predicted_hallucination"] for r in covered],
    )

    task_breakdown = {}
    for task in sorted({str(r["task_type"]) for r in rows}):
        subset = [r for r in rows if str(r["task_type"]) == task]
        task_covered = [r for r in subset if r["predicted_hallucination"] is not None]
        task_breakdown[task] = {
            "responses": len(subset),
            "covered_responses": len(task_covered),
            "abstained_responses": len(subset) - len(task_covered),
            "coverage": len(task_covered) / len(subset),
            "covered_metrics": _binary_metrics(
                [r["gold_hallucination"] for r in task_covered],
                [r["predicted_hallucination"] for r in task_covered],
            ),
        }

    elapsed_total = time.monotonic() - started
    final_runtime_info = get_nli_runtime_info()
    metrics = {
        "dataset": "RAGTruth",
        "split": split,
        "evaluation_mode": evaluation_mode,
        "optimization": {
            "relevance_prefilter_before_nli": True,
            "candidate_sentences_considered": total_candidate_sentences,
            "relevant_sentences_sent_to_nli": total_relevant_sentences,
            "irrelevant_sentences_filtered_before_nli": total_filtered_sentences,
            "unique_uncached_nli_pairs": total_nli_pairs,
            "exact_pair_cache_hits": total_cache_hits,
            "note": "The prefilter retains support candidates, contradiction candidates, and pairs with token overlap >= 0.15. Each claim stores the exact NLI premise/hypothesis pair, scores, overlap, subject/action checks, and gate outcomes for audit."
        },
        "verifier": {
            **final_runtime_info,
            "initial_device": initial_runtime_info["device"],
            "module": "src.nli_verifier.verify_claims_batch_fast",
            "claim_extractor": "src.claim_extractor.extract_claims",
            "claim_extractor_max_claims_per_response": 40,
        },
        "batch_size": batch_size,
        "evaluated_responses": len(rows),
        "eligible_responses_in_split": eligible_total,
        "skipped_responses": skipped,
        "limit": limit,
        "max_claims_per_response": max_claims,
        "total_extracted_claims_evaluated": total_claims,
        "claim_verdict_counts": verdict_counts,
        "coverage": len(covered) / len(rows),
        "abstained_responses": len(abstained),
        "abstention_rate": len(abstained) / len(rows),
        "abstentions_by_gold_class": {
            "faithful": sum(r["gold_hallucination"] == 0 for r in abstained),
            "hallucinated": sum(r["gold_hallucination"] == 1 for r in abstained),
        },
        "covered_response_metrics": binary,
        "task_type_breakdown": task_breakdown,
        "runtime_seconds": round(elapsed_total, 2),
        "newly_evaluated_responses_this_run": newly_evaluated,
        "responses_per_minute": round(newly_evaluated / (elapsed_total / 60), 3) if elapsed_total else None,
        "checkpoint_file": str(progress_path),
        "limitations": [
            "RAGTruth span annotations are converted to a response-level binary target; they are not three-way NLI claim labels.",
            "Metrics are computed on covered (non-abstained) responses; coverage and abstention rate must be reported alongside them.",
            "This evaluates extracted claims against the associated RAGTruth source text. It does not rerun PDF retrieval, answer generation, self-correction, or the Streamlit interface.",
            "The claim extractor retains its existing maximum of 40 claims per response.",
            "Final contradiction decisions require conservative subject identity and a conflict tied to the same action or specific metric. Negation must scope over the shared action; generic date/year overlap and unrelated numeric values are not treated as conflicts. Pair diagnostics include the exact pair selected for the verdict and its gate reason.",
            "Response aggregation is strict: any contradicted claim predicts hallucinated; all supported claims predict faithful; mixed or insufficient claims abstain. This is a heuristic response-level mapping, not direct span-level scoring.",
            "The final verifier uses conservative heuristic subject and predicate matching. It may abstain on genuine contradictions involving unresolved coreference or paraphrased subjects; validate on a small sample before full benchmark execution."
        ],
        "examples": rows,
    }

    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nEvaluation complete.", flush=True)
    print(binary["classification_report"], flush=True)
    print(
        f"Coverage: {metrics['coverage']:.4f} ({len(covered)}/{len(rows)}) | "
        f"Abstentions: {len(abstained)} ({metrics['abstention_rate']:.2%})",
        flush=True,
    )
    if binary["responses"]:
        print(
            f"Accuracy: {binary['accuracy']:.4f} | "
            f"Precision: {binary['precision']:.4f} | "
            f"Recall: {binary['recall']:.4f} | F1: {binary['f1']:.4f}",
            flush=True,
        )
    print(
        "Claim verdicts: " + " | ".join(f"{k}: {v}" for k, v in verdict_counts.items()),
        flush=True,
    )
    print(f"Total claims evaluated: {total_claims:,}", flush=True)
    print(f"Total runtime: {elapsed_total/60:.1f} minutes", flush=True)
    print(f"Results saved: {out}", flush=True)
    print(f"Per-response checkpoint: {progress_path}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--split", default="test", choices=["train", "test", "all"])
    parser.add_argument("--limit", type=int, default=0,
                        help="Maximum responses; 0 means all eligible responses")
    parser.add_argument("--max-claims", type=int, default=0,
                        help="Maximum claims per response; 0 means all extracted claims (extractor cap remains 40)")
    parser.add_argument("--output", default="outputs/ragtruth_full_test_evaluation.json")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Starting NLI batch size (default 16); automatically halves on CUDA OOM")
    parser.add_argument("--progress-every", type=int, default=5,
                        help="Print response progress every N evaluated responses")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    evaluate(
        args.responses, args.sources, args.split, args.limit, args.max_claims,
        args.output, args.batch_size, args.progress_every,
    )


if __name__ == "__main__":
    main()
