"""Document-agnostic RAG with explainable claim verification and self-correction.

Pipeline: retrieve -> generate -> extract claims -> retrieve claim evidence ->
NLI verification -> explanations -> evidence-grounded correction -> full re-verification.
"""
import re

from . import config
from .retriever import retrieve
from .llm import generate
from .claim_extractor import extract_claims, is_abstention
from .nli_verifier import verify_claim
from .explanation import explain_verification
from .self_correction import correct_answer
from .question_utils import question_proposition as _question_proposition


def _passage_key(passage):
    return (
        passage.get("source"), passage.get("page"), passage.get("chunk_id"),
        (passage.get("text") or "")[:120],
    )


def _merge_passages(*groups):
    merged = {}
    for group in groups:
        for passage in group or []:
            if not isinstance(passage, dict) or not passage.get("text"):
                continue
            key = _passage_key(passage)
            old = merged.get(key)
            score = (float(passage.get("hybrid_score", 0.0)),
                     float(passage.get("similarity", 0.0)))
            old_score = ((float(old.get("hybrid_score", 0.0)),
                          float(old.get("similarity", 0.0))) if old else None)
            if old is None or score > old_score:
                merged[key] = passage
    return sorted(
        merged.values(),
        key=lambda p: (float(p.get("hybrid_score", 0.0)),
                       float(p.get("similarity", 0.0))),
        reverse=True,
    )


def _safe_retrieve(query, top_k):
    try:
        return retrieve(query, top_k) or []
    except Exception as exc:
        return [{"_retrieval_warning": str(exc)}]


def _build_context(passages, max_passages=6, max_chars_per_passage=1800):
    blocks = []
    for rank, passage in enumerate(passages[:max_passages], start=1):
        text = (passage.get("text") or "").strip()
        if not text:
            continue
        blocks.append(
            f"[Evidence {rank} | Source: {passage.get('source', 'Unknown')} | "
            f"Page: {passage.get('page', 'Unknown')}]\n{text[:max_chars_per_passage]}"
        )
    return "\n\n".join(blocks)


def _retrieve_for_claims(question, claims, base_passages):
    groups = [base_passages]
    warnings = []
    top_k = max(int(config.TOP_K) * 2, 8)
    for claim in claims:
        for query in (claim, f"{question} {claim}"):
            found = _safe_retrieve(query, top_k)
            warnings.extend(row["_retrieval_warning"] for row in found
                            if row.get("_retrieval_warning"))
            groups.append([row for row in found if not row.get("_retrieval_warning")])
    return _merge_passages(*groups), warnings



def _review_question_alignment(question, draft_answer, context):
    """Audit and, when needed, rewrite the draft so it answers the exact question."""
    review_prompt = f"""You are reviewing a draft answer in a document-grounded RAG system.

USER QUESTION (preserve its exact meaning and constraints):
{question}

DRAFT ANSWER:
{draft_answer}

DOCUMENT EVIDENCE:
{context}

Task:
1. Check whether the draft directly answers the exact question, rather than merely stating a related fact.
2. Preserve the question's subject, requested relationship, scope, and wording constraints. Pay close attention to negation, comparison, location, time, and cause/effect terms.
3. If the draft answers a different question, rewrite it so it directly answers this question.
4. Use only facts supported by the document evidence. If the evidence gives a related fact but does not establish the requested answer, say that the document does not explicitly establish it and state only the relevant supported fact.
5. Do not change a question into a different question. Do not answer with an unrelated fact.
6. Return only the final answer, with no review notes, labels, or explanation of your editing process. Keep it concise.

FINAL ANSWER:
"""
    reviewed, _model = generate(
        review_prompt,
        system=("You are a strict question-answer relevance reviewer for a generic, "
                "document-grounded RAG system. Answer the exact question, not a related one."),
        temperature=0.0,
    )
    reviewed = (reviewed or "").strip()
    # Fail safely: never replace a usable draft with an empty or meta-only response.
    if not reviewed or len(reviewed.split()) > 180:
        return draft_answer, False
    lowered = reviewed.lower()
    if lowered.startswith(("pass", "rewrite:", "the draft answer")):
        return draft_answer, False
    return reviewed, reviewed.strip() != draft_answer.strip()

def _verify_question_proposition(question, base_passages):
    """Verify the proposition asked by a do/does question against source evidence."""
    proposition = _question_proposition(question)
    if not proposition:
        return None
    top_k = max(int(config.TOP_K) * 2, 8)
    found = _safe_retrieve(proposition, top_k)
    found = [p for p in found if not p.get("_retrieval_warning")]
    candidates = _merge_passages(found, base_passages)
    try:
        checked = verify_claim(proposition, candidates)
    except Exception as exc:
        return {
            "proposition": proposition,
            "verdict": "INSUFFICIENT EVIDENCE",
            "confidence": 0.0,
            "explanation": f"Question proposition verification failed: {exc}",
            "evidence": [],
        }
    checked["proposition"] = proposition
    checked["explanation"] = explain_verification(checked)
    return checked


def _answer_from_question_verification(question_check):
    """Create a concise direct answer only when NLI gives a decisive verdict."""
    if not question_check:
        return None
    verdict = str(question_check.get("verdict", "")).upper()
    evidence = question_check.get("evidence") or []
    if verdict not in {"SUPPORTED", "CONTRADICTED"} or not evidence:
        return None
    row = evidence[0]
    source = row.get("source", "the document")
    page = row.get("page", "unknown")
    text = str(row.get("text", "")).strip()
    if verdict == "CONTRADICTED":
        return f"No. The document states: {text} ({source}, page {page})."
    return f"Yes. The document supports the proposition: {text} ({source}, page {page})."


def _base_result(question, model, answer, passages, context):
    return {
        "question": question,
        "generation_model": model,
        "answer": answer,
        "original_answer": answer,
        "retrieved_passages": passages,
        "generation_context_chars": len(context),
        "generation_context_passages": min(6, len(passages)),
        "claim_verification": [],
        "correction": None,
        "correction_verification": [],
        "retrieval_warnings": [],
        "pipeline_status": "COMPLETED",
    }


def run_pipeline(question, allow_correction=True):
    """Run document-grounded generation, explainable verification and correction."""
    question = str(question or "").strip()
    if not question:
        raise ValueError("Enter a question.")

    passages = retrieve(question, config.TOP_K)
    if not passages:
        raise RuntimeError(
            "No document passages were retrieved. Build the knowledge base after adding PDFs."
        )
    context = _build_context(passages)
    if not context:
        raise RuntimeError("Retrieved passages contain no readable text.")

    prompt = f"""Answer the user's question using only the document excerpts below.
The documents may be about any subject. Do not assume a particular paper, dataset,
domain, or document type.

QUESTION:
{question}

DOCUMENT EXCERPTS:
{context}

INSTRUCTIONS:
- Answer the exact question asked, not a related or broader question.
- Preserve the question's subject, requested relationship, scope, and constraints.
- Pay particular attention to negation, comparison, location, time, and cause/effect wording.
- For a question asking whether a stated proposition is true, explicitly evaluate that proposition
  before giving the supporting explanation; do not merely state a related fact.
- State only facts supported by the excerpts. Do not add unsupported background or assumptions.
- Combine relevant evidence across excerpts when needed.
- If the excerpts do not establish the requested answer, clearly say so and state the relevant
  supported information without pretending it answers the question.
- When possible, cite the source filename and page.
- Keep the answer concise (normally 2-5 sentences).
"""
    draft_answer, model = generate(prompt)

    # Verify the proposition embedded in simple do/does questions directly.
    # This prevents a supported but irrelevant sentence from being mistaken
    # for an answer to the user's actual question.
    question_check = _verify_question_proposition(question, passages)
    decisive_answer = _answer_from_question_verification(question_check)
    if decisive_answer:
        answer, alignment_rewritten = decisive_answer, decisive_answer != draft_answer.strip()
        alignment_warning = None
    else:
        try:
            answer, alignment_rewritten = _review_question_alignment(
                question, draft_answer, context
            )
        except Exception as exc:
            answer, alignment_rewritten = draft_answer, False
            alignment_warning = f"Question-alignment review unavailable: {exc}"
        else:
            alignment_warning = None

    result = _base_result(question, model, answer, passages, context)
    result["question_proposition_verification"] = question_check
    result["original_answer"] = draft_answer
    result["question_alignment_review"] = {
        "performed": alignment_warning is None,
        "rewritten": alignment_rewritten,
        "warning": alignment_warning,
    }

    if is_abstention(answer):
        result["pipeline_status"] = "ABSTAINED_BY_GENERATOR"
        return result

    claims = extract_claims(answer)
    if not claims:
        result["pipeline_status"] = "NO_CLAIMS_EXTRACTED"
        return result

    verification_passages, retrieval_warnings = _retrieve_for_claims(question, claims, passages)
    result["retrieval_warnings"] = retrieval_warnings
    result["verification_passages"] = verification_passages

    verification = []
    top_k = max(int(config.TOP_K) * 2, 8)
    for claim in claims:
        claim_passages = _merge_passages(
            _safe_retrieve(claim, top_k),
            _safe_retrieve(f"{question} {claim}", top_k),
            passages,
        )
        claim_passages = [p for p in claim_passages if not p.get("_retrieval_warning")]
        try:
            item = verify_claim(claim, claim_passages)
        except Exception as exc:
            item = {
                "claim": claim,
                "verdict": "INSUFFICIENT EVIDENCE",
                "confidence": 0.0,
                "scores": {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0},
                "evidence": [],
                "explanation": f"Verification could not be completed: {exc}",
            }
        item["explanation"] = explain_verification(item)
        verification.append(item)

    result["claim_verification"] = verification
    non_supported = any(
        str(item.get("verdict", "")).strip().upper() != "SUPPORTED"
        for item in verification
    )

    if allow_correction and non_supported:
        corrected_text, correction_checks = correct_answer(
            question, answer, verification, verification_passages
        )
        for item in correction_checks:
            item["explanation"] = explain_verification(item)
        result["correction_verification"] = correction_checks

        if corrected_text and corrected_text.strip() != answer.strip():
            all_supported = bool(correction_checks) and all(
                str(item.get("verdict", "")).strip().upper() == "SUPPORTED"
                for item in correction_checks
            )
            no_factual_claims = not extract_claims(corrected_text)
            status = (
                "CORRECTED_AND_REVERIFIED" if all_supported else
                "CORRECTED_WITH_ABSTENTION" if no_factual_claims else
                "CORRECTED_REVERIFICATION_INCOMPLETE"
            )
            result["correction"] = {"text": corrected_text, "status": status}
        elif corrected_text:
            result["pipeline_status"] = "CORRECTION_DID_NOT_CHANGE_ANSWER"
    elif not allow_correction and non_supported:
        result["pipeline_status"] = "VERIFIED_WITH_UNRESOLVED_CLAIMS_CORRECTION_DISABLED"

    return result
