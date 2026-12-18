"""Rule-based atomic factual claim extraction for document-grounded RAG.

The extractor deliberately splits coordinated factual propositions so that one
unsupported detail does not cause an otherwise supported sentence to be
labelled wholly unsupported. It is conservative and does not claim to be a
full semantic parser.
"""
import re

ABSTENTION_PATTERNS = [
    r"the (provided|supplied|retrieved) (context|documents?|evidence) "
    r"(does not|do not|doesn't|don't) (provide|contain|support)",
    r"there is not enough evidence",
    r"there is insufficient evidence",
    r"(?:the )?(?:provided|supplied|retrieved )?evidence is insufficient(?: to (?:answer|determine|support|provide))?",
    r"(?:the )?(?:provided|supplied|retrieved )?documents? (?:do not|does not) contain enough evidence",
    r"insufficient evidence to answer",
    r"cannot be determined from the (provided|supplied) (context|documents?)",
    r"i cannot answer.*(provided|supplied) (context|documents?)",
    r"the (provided|supplied) context is insufficient",
    r"no relevant information (was )?found",
    r"some details could not be verified",
    r"evidence is unavailable",
    r"unable to answer based on",
]


def _normalize(text):
    return re.sub(r"\W+", "", text.lower())


def is_abstention(text):
    value = (text or "").strip().lower()
    if not value:
        return True
    return any(re.search(pattern, value, flags=re.IGNORECASE)
               for pattern in ABSTENTION_PATTERNS)


def _subject_from_clause(text):
    """Extract a leading explicit subject without mistaking pronouns for nouns."""
    value = re.sub(r"\s+", " ", str(text or "").strip())
    if re.match(r"^(?:they|them|these|those|it|this|he|she|we|you)\b", value, re.I):
        return ""
    relation = re.search(
        r"\b(?:is|are|was|were|has|have|had|can|could|will|would|"
        r"capture|captures|captured|produce|produces|produced|release|releases|released|"
        r"take|takes|took|occur|occurs|occurred|use|uses|used|contain|contains|contained|"
        r"absorb|absorbs|absorbed|convert|converts|converted|generate|generates|generated|"
        r"split|splits|cross|crosses|require|requires|requires|located|found|"
        r"die|dies|died|remain|remains|remained|born)\b",
        value, re.I,
    )
    if not relation:
        return ""
    subject = value[:relation.start()].strip(" ,;:")
    return subject if len(subject.split()) <= 8 else ""

def _atomicize(sentence, previous_subject=""):
    """Split a sentence into smaller propositions without recursive calls."""
    initial = (sentence or "").strip().strip(" ;")
    if not initial:
        return []

    # LIFO stack; reversed insertion preserves the original left-to-right order.
    # The second item indicates whether the old passive-clause rule should
    # capitalize the resulting proposition.
    pending = [(initial, False)]
    claims = []
    processed = 0
    max_processed = 4096

    while pending:
        current, capitalize = pending.pop()
        current = current.strip().strip(" ;")
        if not current:
            continue

        processed += 1
        if processed > max_processed:
            # Defensive fallback: retain remaining text rather than recurse
            # indefinitely or discard it.
            remaining = [current] + [item[0] for item in pending]
            for item in reversed(remaining):
                item = item.strip().strip(" ;")
                if item:
                    result = item.rstrip(".") + "."
                    if capitalize and result:
                        result = result[0].upper() + result[1:]
                    claims.append(result)
            break

        # Resolve common pronouns from the immediately preceding explicit subject.
        if previous_subject:
            current = re.sub(
                r"^(they|these|those|he|she|we|you)\b",
                previous_subject,
                current,
                flags=re.I,
            )
            current = re.sub(
                r"^(it|this)\b",
                previous_subject,
                current,
                flags=re.I,
            )

        # Split a trailing participial location/action clause:
        # "X are ..., occurring in Y" -> "X are ..." + "X occur in Y".
        m = re.match(
            r"^(.*?),\s*(occurring|taking place|located|found)\s+(.*)$",
            current,
            flags=re.I,
        )
        if m:
            left, participle, tail = m.groups()
            subject = _subject_from_clause(left)
            if subject:
                verb = {
                    "occurring": "occur",
                    "taking place": "take place",
                    "located": "are located",
                    "found": "are found",
                }[participle.lower()]
                right = f"{subject} {verb} {tail}".strip()
                # Only split when both pieces are strictly smaller.
                if left.strip() and right and left.strip() != current and right != current:
                    pending.append((right, capitalize))
                    pending.append((left, capitalize))
                    continue

        # Split contrast/temporal clauses. Each side remains an independent claim.
        parts = re.split(
            r"\s*,?\s+(?:while|whereas|although)\s+",
            current,
            maxsplit=1,
            flags=re.I,
        )
        if len(parts) == 2:
            left, right = parts
            if left.strip() and right.strip() and left.strip() != current and right.strip() != current:
                pending.append((right, capitalize))
                pending.append((left, capitalize))
                continue

        # Split independent passive clauses:
        # "water is split and oxygen is released".
        passive_parts = re.split(
            r"\s+and\s+(?=[A-Za-z][\w-]*\s+(?:is|are|was|were)\s+\w+)",
            current,
            flags=re.I,
        )
        clean_passive_parts = [part.strip() for part in passive_parts if part.strip()]
        if len(clean_passive_parts) > 1 and all(
            part != current for part in clean_passive_parts
        ):
            for part in reversed(clean_passive_parts):
                pending.append((part, True))
            continue

        # Split coordinated predicates sharing a subject, but not noun lists
        # such as "ATP and NADPH".
        m = re.match(
            r"^(.*?\b(?:capture|captures|produce|produces|release|releases|"
            r"absorb|absorbs|convert|converts|use|uses|contain|contains|"
            r"require|requires|generate|generates)\b.*?)(?:\s+and\s+)"
            r"((?:capture|captures|produce|produces|release|releases|"
            r"absorb|absorbs|convert|converts|use|uses|contain|contains|"
            r"require|requires|generate|generates)\b.*)$",
            current,
            flags=re.I,
        )
        if m:
            first, second = m.groups()
            subject = _subject_from_clause(first)
            second_claim = f"{subject} {second}" if subject else second
            if (
                first.strip()
                and second_claim.strip()
                and first.strip() != current
                and second_claim.strip() != current
            ):
                pending.append((second_claim, capitalize))
                pending.append((first, capitalize))
                continue

        # Do not invent a subject for an "including ..." phrase.
        m = re.match(r"^(.*?),\s*including\s+(.+)$", current, flags=re.I)
        if m:
            broad, _details = m.groups()
            if broad.strip() and broad.strip() != current:
                pending.append((broad, capitalize))
                continue

        # No safe split found: retain the proposition.
        result = current.rstrip(".") + "."
        if capitalize and result:
            result = result[0].upper() + result[1:]
        claims.append(result)

    return claims


def _is_factual_proposition(text):
    """Reject headings and noun fragments that are not verifiable propositions."""
    value = re.sub(r"^\s*(?:summary|answer|explanation|note)\s*:\s*", "", str(text or ""), flags=re.I)
    if "?" in value:
        return False
    # A conservative finite-relation list: false negatives are preferable to
    # sending obvious fragments (e.g. "Migrants from various countries") to NLI.
    return bool(re.search(
        r"\b(?:stands\s+for|is|are|was|were|has|have|had|can|could|will|would|"
        r"occur|occurs|occurred|happen|happens|happened|remain|remains|"
        r"remained|die|dies|died|born|capture|captures|captured|produce|"
        r"produces|produced|release|releases|released|take|takes|took|"
        r"contain|contains|contained|include|includes|included|"
        r"cause|causes|caused|lead|leads|led|state|states|use|uses|used|"
        r"require|requires|required|convert|converts|converted|"
        r"absorb|absorbs|absorbed|split|splits|cross|crosses|"
        r"located|found|announced|reported|warned|arrested|charged)\b",
        value, flags=re.I
    ))


def extract_sentence_claims(answer, min_words=3):
    text = re.sub(r"```.*?```", " ", answer or "", flags=re.S)
    # Remove answer framing and inline source citations before extracting facts.
    text = re.sub(r"(?i)\bno\.\s*the document states:\s*", "", text)
    text = re.sub(r"(?i)\byes\.\s*the document (?:supports|states):\s*", "", text)
    text = re.sub(r"(?im)^\s*(?:here is|here's) (?:a )?(?:brief )?(?:summary|response|answer)[^:\n]*:\s*", "", text)
    text = re.sub(r"(?im)^\s*(?:summary|answer|explanation|key points)\s*:\s*", "", text)
    text = re.sub(r"\s*\([^)]*\bpage\s+\d+[^)]*\)", "", text, flags=re.I)
    if is_abstention(text):
        # An answer can contain both factual content and a qualified note.
        text = re.sub(
            r"(?i)(?:some details could not be verified[^.!?]*[.!?]?|"
            r"evidence is unavailable\.?|unable to answer based on[^.!?]*[.!?]?)",
            " ", text
        )

    # Protect initials such as "J. Paul Getty" before sentence splitting.
    text = re.sub(r"\b([A-Z])\.\s+(?=[A-Z])", r"\1<INITIAL> ", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    parts = [part.replace("<INITIAL>", ".") for part in parts]
    claims, seen = [], set()
    previous_subject = ""

    for part in parts:
        sentence = re.sub(r"^\s*[-*•\d.)]+\s*", "", part).strip()
        if not sentence or is_abstention(sentence):
            continue

        # Retain the last explicit subject to resolve "They/It" in the next
        # sentence, a common pattern in generated explanatory answers.
        candidate_subject = _subject_from_clause(sentence)
        # Resolve pronouns using the preceding explicit subject; update the
        # context only after this sentence has been processed.
        for atom in _atomicize(sentence, previous_subject):
            atom = atom.strip()
            if (len(atom.split()) < min_words or len(atom) < 12
                    or is_abstention(atom) or not _is_factual_proposition(atom)):
                continue
            key = _normalize(atom)
            if key and key not in seen:
                claims.append(atom)
                seen.add(key)
        if candidate_subject:
            previous_subject = candidate_subject
    return claims[:40]


def extract_claims(answer, use_llm=False):
    """Extract atomic factual propositions; use_llm retained for API compatibility."""
    return extract_sentence_claims(answer)
