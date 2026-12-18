"""Evidence-grounded correction and full-answer re-verification."""
from .llm import generate
from .claim_extractor import extract_claims, is_abstention
from .nli_verifier import verify_claim

_UNVERIFIED_NOTE = "Some details could not be verified from the retrieved documents."


def _as_passage_list(passages):
    if passages is None:
        return []
    if isinstance(passages, dict):
        passages = [passages]
    elif isinstance(passages, str):
        passages = [{"text": passages, "source": "Retrieved evidence", "page": "Unknown", "similarity": 1.0}]
    try:
        items = list(passages)
    except TypeError:
        return []
    normalized = []
    for item in items:
        if isinstance(item, dict):
            text = item.get("text") or item.get("content") or ""
            if text.strip():
                normalized.append({
                    **item, "text": str(text),
                    "source": item.get("source", "Unknown source"),
                    "page": item.get("page", "Unknown"),
                    "similarity": float(item.get("similarity", 1.0)),
                })
        elif isinstance(item, str) and item.strip():
            normalized.append({
                "text": item.strip(), "source": "Retrieved evidence",
                "page": "Unknown", "similarity": 1.0,
            })
    return normalized


def _clean_model_output(text):
    import re
    text = (text or "").strip()
    text = re.sub(r"^```(?:text)?\s*|\s*```$", "", text, flags=re.I)
    text = re.sub(r"^(corrected claim|corrected statement|correction|answer)\s*:\s*", "", text, flags=re.I)
    return text.strip().strip('"').strip("'")


def _evidence_for_item(item, fallback_passages):
    evidence_rows = _as_passage_list(item.get("evidence") or [])
    if not evidence_rows:
        evidence_rows = fallback_passages[:6]
    return "\n\n".join(
        f"[Source: {row.get('source', 'Unknown')}; page: {row.get('page', 'Unknown')}]\n"
        f"{row['text'][:1400]}"
        for row in evidence_rows
    )


def _generate_corrected_claim(claim, evidence):
    prompt = f"""Rewrite the factual claim below only when the document evidence establishes a correction.

CLAIM:
{claim}

DOCUMENT EVIDENCE:
{evidence}

Rules:
- Keep the same subject and factual point.
- Use only information explicitly stated or clearly entailed by the evidence.
- Do not add outside knowledge.
- If no correction is established, output exactly: INSUFFICIENT EVIDENCE
- Output one concise factual sentence only.
"""
    text, _model = generate(
        prompt,
        system="You are a strict evidence-grounded correction component. Never guess.",
        temperature=0.0,
    )
    text = _clean_model_output(text)
    if (not text or "INSUFFICIENT EVIDENCE" in text.upper()
            or len(text.split()) > 65 or "\n" in text):
        return None
    return text


def _verify_all(answer, passages):
    checks = []
    for claim in extract_claims(answer):
        try:
            checks.append(verify_claim(claim, passages))
        except Exception as exc:
            checks.append({
                "claim": claim, "verdict": "INSUFFICIENT EVIDENCE",
                "confidence": 0.0, "scores": {},
                "evidence": [], "explanation": f"Re-verification failed: {exc}",
            })
    return checks


def correct_answer(question, original_answer, verification_results, passages):
    """Keep supported atomic claims, repair contradictions, abstain on unknowns.

    Returns (corrected_text, full_final_answer_verification).
    """
    evidence_passages = _as_passage_list(passages)
    if not evidence_passages:
        return "Unable to verify the answer because no evidence passages are available.", []

    retained = []
    dropped = False

    for item in verification_results or []:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim", "")).strip()
        verdict = str(item.get("verdict", "")).strip().upper()
        if not claim:
            continue

        # Recheck against the entire claim-retrieval set. This prevents a
        # single narrow passage from erasing support found elsewhere.
        try:
            broad_check = verify_claim(claim, evidence_passages)
        except Exception:
            broad_check = {"verdict": "INSUFFICIENT EVIDENCE"}

        broad_verdict = str(broad_check.get("verdict", "")).upper()
        if broad_verdict == "SUPPORTED":
            retained.append(claim)
            continue

        if verdict == "CONTRADICTED" or broad_verdict == "CONTRADICTED":
            evidence = _evidence_for_item(
                {"evidence": broad_check.get("evidence") or item.get("evidence") or []},
                evidence_passages,
            )
            proposal = None
            if evidence:
                try:
                    proposal = _generate_corrected_claim(claim, evidence[:6000])
                except Exception:
                    proposal = None
            if proposal:
                proposal_check = _verify_all(proposal, evidence_passages)
                if proposal_check and all(
                    str(row.get("verdict", "")).upper() == "SUPPORTED"
                    for row in proposal_check
                ):
                    retained.append(proposal)
                    continue

        # INSUFFICIENT is not evidence of the opposite. Drop only this atomic
        # claim; do not discard other independently supported claims.
        dropped = True

    if not retained:
        revised = "The retrieved documents do not provide enough evidence to give a verified answer."
    else:
        revised = " ".join(part.rstrip(". ") + "." for part in retained)
        if dropped:
            revised += " " + _UNVERIFIED_NOTE

    checks = _verify_all(revised, evidence_passages)
    if any(str(row.get("verdict", "")).upper() != "SUPPORTED" for row in checks):
        # Fail closed by retaining only claims that pass a fresh final check.
        safe = []
        for row in checks:
            if str(row.get("verdict", "")).upper() == "SUPPORTED":
                safe.append(str(row.get("claim", "")).strip())
        revised = " ".join(x.rstrip(". ") + "." for x in safe)
        revised = (revised + " " + _UNVERIFIED_NOTE).strip() if safe else (
            "The retrieved documents do not provide enough evidence to give a verified answer."
        )
        checks = _verify_all(revised, evidence_passages)

    return revised, checks
