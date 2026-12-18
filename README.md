# Explainable Hallucination Detection and Self-Correction in RAG

## Project overview

This project implements a document-grounded RAG application with:
1. PDF extraction and text cleaning
2. Chunking, Sentence Transformers embeddings and FAISS indexing
3. Local Qwen generation through Ollama
4. Atomic claim extraction
5. NLI-based evidence verification (`SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT EVIDENCE`)
6. Evidence explanations with source and page
7. Evidence-grounded self-correction and full-answer re-verification
8. Evaluation on labelled claim/context examples and an optional RAGTruth adapter

## 1. Environment

Recommended: Windows 11, Python 3.11, PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install and start Ollama separately, then pull a model:

```powershell
ollama pull qwen2.5-coder:3b
ollama list
```

The app selects an installed Qwen model automatically unless `OLLAMA_MODEL` is set in `.env`.

## 2. Run the application

```powershell
.\run_app.bat
```

Upload PDFs in **Knowledge Base**, build the index, then ask questions in **Ask & Verify**.

## 3. Verification behaviour

The Streamlit file watcher is disabled in `run_app.bat` to avoid the known PyTorch `torch.classes` watcher traceback on some Windows installations. This does not disable RAG or NLI model inference.

Claims are split into smaller propositions where safe rule-based patterns are recognized. This reduces the chance that one unsupported detail makes an entire multi-fact sentence appear unsupported.

The extractor is not a full semantic parser. It now resolves common subject pronouns (for example, "They" after a named subject), strips simple answer framing and page citations, and splits common coordinated predicates. Review extracted claims on diverse documents; complex grammar can still require manual review.

For simple `Do ...?` / `Does ...?` questions, the pipeline separately converts the question into an explicit positive proposition and verifies it. This is important for questions such as "Do the light-dependent reactions take place in the stroma?": the system checks that proposition itself instead of only verifying explanatory facts in the generated answer. The app displays this question-proposition result separately from claim-level verification.

The NLI verifier scores evidence sentence windows and uses relevance checks before assigning a verdict. A contradiction must concern the same subject and the same coarse action/relation. This is designed to prevent noun-only false contradictions such as treating "water crosses a cell membrane" as evidence against "water is split". Location relations such as "takes place" and "occurs" are treated as equivalent actions so a conflicting location can still be detected.

NLI scores are model scores, not calibrated probabilities. `INSUFFICIENT EVIDENCE` means the verifier did not establish entailment or contradiction; it does not prove that a claim is false. The relevance rules are safeguards, not a guarantee of perfect reasoning.

Self-correction preserves independently supported claims, attempts an evidence-grounded replacement for contradicted claims, and abstains on claims that remain unverified. The complete resulting answer is re-verified.

## 4. Regression tests

Run the included tests before launching the app:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests cover claim splitting, pronoun resolution, question-proposition conversion, and relevance-gate cases for the false water contradiction and the light-dependent-reaction location contradiction. The NLI tests mock the model scores to test deterministic filtering logic; they do **not** prove the downloaded NLI model's real-world accuracy or replace an end-to-end test with your local model.

## 5. Initial functional evaluation

The three manually observed tests (supported, contradicted, and insufficient evidence) are recorded in `evaluation/manual_functional_tests.json`. Generate the audit report with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_manual_tests
```

The current smoke-test result is 3/3 passed (100%). This is only a three-case functional check on one photosynthesis PDF; it is **not** a research benchmark and must not be reported as model accuracy.

## 6. Local labelled NLI evaluation

The included `evaluation/sample_claims.jsonl` is only a format example. Do not report its metrics as research results.

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_nli --input evaluation\sample_claims.jsonl
```

Expected JSONL fields:
- `claim`: claim text
- `label`: `SUPPORTED`, `CONTRADICTED`, or `INSUFFICIENT EVIDENCE`
- `context`: evidence text
- optional `source`, `page`

For research reporting, prepare a manually labelled held-out set from your own documents and do not tune thresholds on the test set.

## 7. RAGTruth benchmark

RAGTruth is not bundled in this project ZIP. Download the official dataset from:

https://github.com/ParticleMedia/RAGTruth

The official repository provides:
- `response.jsonl`: generated responses and word-span hallucination annotations
- `source_info.jsonl`: source context, task type, and prompt

Create:

```text
data/
└── ragtruth/
    ├── response.jsonl
    └── source_info.jsonl
```

Start with a small run:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_ragtruth --responses data\ragtruth\response.jsonl --sources data\ragtruth\source_info.jsonl --split test --limit 100
```

If the small run works and runtime is acceptable, run the full official test split:

```powershell
.\.venv\Scripts\python.exe -m evaluation.evaluate_ragtruth --responses data\ragtruth\response.jsonl --sources data\ragtruth\source_info.jsonl --split test --limit 0
```

Results are saved to `outputs/ragtruth_evaluation.json`.

### RAGTruth metric interpretation

RAGTruth annotations are word-span labels, not the project's three-way NLI labels. The adapter aggregates the annotations to a **response-level binary target**:
- faithful = no hallucination span
- hallucinated = at least one hallucination span

The `implicit_true` annotation is excluded from positive hallucination spans because the RAGTruth README describes it as correct information that is not mentioned in context.

The detector predicts a response as hallucinated if **any extracted claim** is not `SUPPORTED`. Therefore, `INSUFFICIENT EVIDENCE` counts as a positive detection. This is a conservative binary evaluation and may produce false positives. Do not present these numbers as three-class NLI accuracy or word-span F1.

RAGTruth contains QA, Summary and Data2txt tasks. For thesis reporting, state the split, sample count, task mix, aggregation rule and limitations. Report per-task results where enough samples are available.

## 8. Output files

- `outputs/pipeline_results_before_fix.json`: original output supplied for debugging; retained for audit only.
- `outputs/manual_functional_test_report.json`: report from the three manual smoke tests.
- `outputs/ragtruth_evaluation.json`: created when RAGTruth evaluation is run.
- `outputs/nli_evaluation.json`: created by the local three-way NLI evaluator.

## 9. Known limitations

- NLI is sensitive to claim wording, context length, domain and model version.
- Rule-based atomic claim extraction is not a complete semantic parser.
- Retrieval can miss relevant evidence; NLI cannot verify evidence it never receives.
- The RAGTruth adapter is response-level and binary; it does not reproduce the official span-level evaluation.
- Full RAGTruth evaluation may be slow on CPU or a 4 GB GPU. Start with `--limit 100`.
- No performance score is claimed until the benchmark has actually been run on your machine.

## 10. Research citation

Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T. (2024).
*RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.*
Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024), 10862–10878.
https://aclanthology.org/2024.acl-long.585/

Dataset repository: https://github.com/ParticleMedia/RAGTruth
