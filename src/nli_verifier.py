"""Sentence-level NLI verification with relevance safeguards.

The verifier is document-agnostic. It scores short evidence sentences rather than
whole chunks and does not call unrelated passages contradictions merely because
the NLI model assigns them a high contradiction probability.
"""
import gc
import re
from collections import OrderedDict
from functools import lru_cache
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from . import config

_tokenizer = None
_model = None
_label_map = None

_STOP = {
    "the","a","an","and","or","but","is","are","was","were","be","been","being",
    "to","of","in","on","for","with","by","as","at","from","that","this","these",
    "those","it","its","their","they","them","we","our","you","your","can","may",
    "will","would","should","could","do","does","did","has","have","had","not",
    "than","then","into","about","over","under","using","use","used","which",
}

def _load_model():
    global _tokenizer, _model, _label_map
    if _model is not None:
        return
    _tokenizer = AutoTokenizer.from_pretrained(config.NLI_MODEL)
    _model = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL)
    _model.eval()
    target = "cpu" if config.RAG_DEVICE == "cpu" or not torch.cuda.is_available() else "cuda"
    _model.to(target)

    raw = getattr(_model.config, "id2label", {}) or {}
    labels = {int(k): str(v).lower() for k, v in raw.items()}
    if all(any(x in v for v in labels.values()) for x in ("entail", "contrad", "neutral")):
        _label_map = labels
    else:
        # Official label order for cross-encoder/nli-deberta-v3-base.
        model_name = str(config.NLI_MODEL).lower()
        generic = not labels or all(v.startswith("label_") for v in labels.values())
        if "cross-encoder/nli-deberta-v3-base" in model_name and generic:
            _label_map = {0: "contradiction", 1: "entailment", 2: "neutral"}
        else:
            raise RuntimeError(
                f"Cannot safely identify NLI labels for {config.NLI_MODEL}: {raw}"
            )

@lru_cache(maxsize=50000)
def _tokens(text):
    return {
        t for t in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(t) > 2 and t not in _STOP
    }

def _overlap(premise, hypothesis):
    claim = _tokens(hypothesis)
    if not claim:
        return 0.0
    evidence = _tokens(premise)
    return len(claim & evidence) / len(claim)

def _subject_terms(text):
    """Extract likely subject terms before a recognized factual relation.

    This is a lightweight relevance filter, not a parser. It recognizes common
    active and passive constructions so that evidence about actions such as
    arrests, charges, recalls, warnings, and shutdowns is not discarded before
    the NLI model can evaluate it.
    """
    value = re.sub(r"\s+", " ", str(text or "").lower()).strip()
    value = re.sub(r"^[,;: ]+", "", value)
    value = re.sub(
        r"^(?:in [^,]{1,50}, |for [^,]{1,50}, |regarding [^,]{1,50}, )",
        "", value,
    )
    relation = re.search(
        r"\b(?:is|are|was|were|be|been|being|has|have|had|occurs?|occurred|"
        r"happens?|happened|remains?|remained|dies?|died|born|takes? place|took place|located|found|consists? of|"
        r"contains?|includes?|produces?|requires?|uses?|captures?|captured|capture|"
        r"splits?|split|crosses?|cross|absorbs?|absorb|releases?|released|release|"
        r"converts?|convert|generates?|generated|generate|arrests?|arrested|"
        r"charges?|charged|accuses?|accused|purchases?|purchased|buys?|bought|"
        r"sells?|sold|warns?|warned|advises?|advised|recalls?|recalled|"
        r"shuts? down|shut down|closes?|closed|opens?|opened|reports?|reported|"
        r"announces?|announced|discovers?|discovered|causes?|caused|kills?|killed|"
        r"injures?|injured|cooperates?|cooperated|plans?|planned|supports?|supported|"
        r"opposes?|opposed|leads?|led|causes?|caused|kills?|killed|"
        r"injures?|injured|expresses?|expressed|cooperates?|cooperated)\b",
        value,
    )
    subject = value[:relation.start()] if relation else ""
    return _tokens(subject)


def _predicate_signatures(text):
    """Return coarse action families for relevance checks.

    The groups include common inflections and close wording variants. NLI
    probabilities still decide support/contradiction; these signatures only
    prevent obviously unrelated sentences from reaching that decision stage.
    """
    value = re.sub(r"\s+", " ", str(text or "").lower())
    actions = set()
    patterns = [
        ("occurrence", r"\b(?:takes?|took)\s+place\b|\boccurs?\b|\bhappens?\b"),
        ("split", r"\bsplits?|split\b"),
        ("capture", r"\bcaptures?|captured\b"),
        ("produce", r"\bproduces?|produced\b"),
        ("release", r"\breleases?|released\b"),
        ("cross", r"\bcrosses?|crossed\b"),
        ("absorb", r"\babsorbs?|absorbed\b"),
        ("convert", r"\bconverts?|converted\b"),
        ("require", r"\brequires?|required\b"),
        ("contain", r"\bcontains?|contained\b"),
        ("include", r"\bincludes?|included\b"),
        ("use", r"\buses?|used\b"),
        ("generate", r"\bgenerates?|generated\b"),
        ("located", r"\b(?:located|found)\b"),
        ("arrest", r"\b(?:arrests?|arrested|taken into custody)\b"),
        ("charge", r"\b(?:charges?|charged|faces? .{0,30}charges?)\b"),
        ("accuse", r"\b(?:accuses?|accused)\b"),
        ("warn", r"\b(?:warns?|warned|advises?|advised)\b"),
        ("recall", r"\b(?:recalls?|recalled|recall)\b"),
        ("shutdown", r"\b(?:shuts? down|shut down|closed|closes)\b"),
        ("purchase", r"\b(?:purchases?|purchased|buys?|bought)\b"),
        ("discover", r"\b(?:discovers?|discovered|finds?|found)\b"),
        ("report", r"\b(?:reports?|reported)\b"),
        ("consume", r"\b(?:consumes?|consumed|eats?|ate)\b"),
        ("cause", r"\b(?:causes?|caused|leads? to|led to)\b"),
        ("plan", r"\b(?:plans?|planned|planning)\b"),
        ("build", r"\b(?:builds?|built|building)\b"),
        ("express", r"\b(?:expresses?|expressed)\b"),
        ("cooperate", r"\b(?:cooperates?|cooperated|cooperating)\b"),
        ("die", r"\b(?:dies?|died|dead)\b"),
        ("arrest", r"\b(?:arrests?|arrested|taken into custody)\b"),
        ("charge", r"\b(?:charges?|charged)\b"),
        ("accuse", r"\b(?:accuses?|accused)\b"),
        ("purchase", r"\b(?:purchases?|purchased|buys?|bought)\b"),
        ("sell", r"\b(?:sells?|sold)\b"),
        ("warn", r"\b(?:warns?|warned|advises?|advised)\b"),
        ("recall", r"\b(?:recalls?|recalled)\b"),
        ("shutdown", r"\b(?:shuts? down|shut down|closes?|closed)\b"),
        ("open", r"\b(?:opens?|opened)\b"),
        ("report", r"\b(?:reports?|reported|announces?|announced)\b"),
        ("discover", r"\b(?:discovers?|discovered)\b"),
        ("cause", r"\b(?:causes?|caused|leads? to|led to)\b"),
        ("kill", r"\b(?:kills?|killed|dies?|died)\b"),
        ("injure", r"\b(?:injures?|injured)\b"),
        ("plan", r"\b(?:plans?|planned|planning)\b"),
        ("cooperate", r"\b(?:cooperates?|cooperated)\b"),
        ("support", r"\b(?:supports?|supported)\b"),
        ("oppose", r"\b(?:opposes?|opposed)\b"),
        ("uncertainty", r"\b(?:unclear|unknown|uncertain|undetermined)\b"),
    ]
    for label, pattern in patterns:
        if re.search(pattern, value):
            actions.add(label)
    return actions


def _predicate_signature(text):
    """Compatibility helper returning one action label, if present."""
    actions = _predicate_signatures(text)
    return sorted(actions)[0] if actions else None


def _same_action(premise, hypothesis):
    return bool(_predicate_signatures(premise) & _predicate_signatures(hypothesis))


def _normalized_subject_terms(text):
    """Normalize human subjects while excluding generic metric/property words."""
    terms = set(_subject_terms(text))
    # These describe attributes or measurements, not the entity being discussed.
    terms -= {
        "net", "worth", "age", "aged", "year", "years", "date", "dollar",
        "dollars", "million", "billion", "percent", "percentage", "mile",
        "miles", "feet", "foot", "hours", "days", "votes", "points",
        "temperature", "degrees", "salary", "price", "cost", "revenue",
        "income", "budget", "height", "weight", "distance", "population",
        "speed", "duration", "his", "her", "hers", "he", "she", "him",
        "they", "them", "their", "theirs", "its", "one", "two", "three",
    }
    value = str(text or "").lower()
    if re.search(r"\b(?:no one|one person|someone|anyone|nobody)\b", value):
        terms.add("person")
    if re.search(r"\b(?:the boy|the man|the woman|the victim|the individual)\b", value):
        terms.add("person")
    return terms


def _leading_named_subject(text):
    """Return a conservative named-subject signature when one is explicit.

    Only the first named entity in the grammatical subject is considered.
    This prevents a shared family surname or a name elsewhere in a sentence
    from making two different people appear to be the same subject.
    """
    value = str(text or "").strip()
    relation = re.search(
        r"\b(?:is|are|was|were|be|been|being|has|have|had|"
        r"dies?|died|born|arrests?|arrested|charges?|charged|"
        r"injures?|injured|kills?|killed|rescues?|rescued|"
        r"reports?|reported|announces?|announced|estimated|"
        r"told|says?|said|found|located|remains?|remained)\b",
        value, re.I,
    )
    prefix = value[:relation.start()] if relation else value.split(",", 1)[0]
    if re.match(
        r"^\s*(?:somewhere|later|earlier|eventually|meanwhile|afterwards|"
        r"at the time|at the height|in the meantime|in its list|as a result)\b",
        prefix, re.I,
    ) and "," in prefix:
        prefix = prefix.split(",", 1)[1]
    prefix = re.sub(
        r"^\s*(?:the|a|an|his|her|their|our|its|no|one|two|three|"
        r"this|these|those|in|on|at|after|before|during|thanks|however|"
        r"but|according|for|from|as)\s+",
        "", prefix, flags=re.I,
    ).strip()
    # A capitalized multi-word name or a single proper name at subject start.
    match = re.match(
        r"([A-Z][a-z]+(?:\.?)?(?:\s+[A-Z][a-z]+){0,2})",
        prefix,
    )
    if not match:
        return None
    name = re.sub(r"\s+", " ", match.group(1)).strip(" .").lower()
    if name in {"person", "people", "man", "woman", "boy", "girl", "guard",
                "victim", "suspect", "mother", "father", "sister", "brother",
                "son", "daughter", "one", "two", "three"}:
        return None
    tail = prefix[match.end():]
    role_match = re.match(
        r"\s*['’]s\s+(mother|father|sister|brother|son|daughter|wife|husband|"
        r"aunt|uncle|cousin|grandson|granddaughter)\b",
        tail, re.I,
    )
    role = role_match.group(1).lower() if role_match else ""
    return (name, role)


def _subject_head(text):
    """Return a recognizable grammatical subject head for common people/groups."""
    value = str(text or "").strip()
    relation = re.search(
        r"\b(?:is|are|was|were|be|been|being|has|have|had|"
        r"dies?|died|born|arrests?|arrested|charges?|charged|"
        r"injures?|injured|kills?|killed|rescues?|rescued|"
        r"reports?|reported|announces?|announced|estimated|"
        r"told|says?|said|found|located|remains?|remained)\b",
        value, re.I,
    )
    prefix = value[:relation.start()] if relation else value.split(",", 1)[0]
    prefix = re.sub(
        r"^\s*(?:the|a|an|his|her|their|our|its|no|one|two|three)\s+",
        "", prefix, flags=re.I,
    ).lower()
    heads = {
        "mother", "father", "sister", "brother", "son", "daughter", "wife",
        "husband", "aunt", "uncle", "cousin", "child", "children", "man",
        "woman", "boy", "girl", "person", "people", "guard", "victim",
        "suspect", "officer", "agent", "companions", "companion", "family",
        "team", "company", "government", "police",
    }
    words = re.findall(r"[a-z]+", prefix)
    return next((word for word in words if word in heads), None)


def _same_subject(premise, hypothesis):
    """Require meaningful subject overlap; reject mismatched named people."""
    claim_name = _leading_named_subject(hypothesis)
    evidence_sentences = [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", str(premise or ""))
        if part.strip()
    ]
    if not evidence_sentences:
        evidence_sentences = [str(premise or "")]

    claim_head = _subject_head(hypothesis)
    for sentence in evidence_sentences:
        evidence_name = _leading_named_subject(sentence)
        evidence_head = _subject_head(sentence)
        if claim_head and evidence_head and claim_head != evidence_head:
            continue
        if claim_name or evidence_name:
            # Named subjects must match exactly, including a stated family role.
            if claim_name and evidence_name and claim_name == evidence_name:
                return True
            # One named subject or two different named subjects is not a match.
            continue

        claim_subject = _normalized_subject_terms(hypothesis)
        evidence_subject = _normalized_subject_terms(sentence)
        shared_terms = claim_subject & evidence_subject
        overlap = len(shared_terms)
        required_overlap = min(2, len(claim_subject))
        if claim_subject and overlap >= required_overlap and overlap / len(claim_subject) >= 0.5:
            return True
    return False

def _explicit_contradiction_signal(premise, hypothesis):
    """Detect explicit conflicts only when the same action/metric is compared."""
    p = re.sub(r"\s+", " ", str(premise or "").lower())
    h = re.sub(r"\s+", " ", str(hypothesis or "").lower())

    # Negation must scope over the shared action, not merely occur somewhere
    # in a long sentence (e.g. "did not identify the guard who was injured").
    action_groups = {
        "death": r"\b(?:die|dies|died|dead|death|kill|kills|killed|fatalities)\b",
        "injury": r"\b(?:injure|injured|injury|wound|wounded)\b",
        "arrest": r"\b(?:arrest|arrests|arrested|detain|detained|custody)\b",
        "rescue": r"\b(?:rescue|rescued|save|saved)\b",
        "extradition": r"\b(?:extradite|extradited|extradition)\b",
        "survival": r"\b(?:survive|survives|survived|survival|alive)\b",
    }
    neg_prefix = (
        r"(?:no\s+(?:one|person|people|body)|nobody|not|never|"
        r"didn't|doesn't|don't|wasn't|weren't|isn't|aren't|"
        r"hasn't|haven't|hadn't|cannot|can't|couldn't|without)"
    )

    for _, action_pattern in action_groups.items():
        if re.search(action_pattern, p) and re.search(action_pattern, h):
            p_neg = bool(re.search(
                rf"\b{neg_prefix}\b(?:\W+\w+){{0,3}}\W+{action_pattern}", p
            ))
            h_neg = bool(re.search(
                rf"\b{neg_prefix}\b(?:\W+\w+){{0,3}}\W+{action_pattern}", h
            ))
            if p_neg != h_neg:
                return "opposite_polarity_on_shared_action"

    # Lexical opposites are considered only after the subject gate has passed.
    antonym_pairs = [
        (r"\b(?:died|dies|dead|death)\b", r"\b(?:survived|survive|alive|living)\b"),
        (r"\b(?:won|wins|winner)\b", r"\b(?:lost|loses|loser)\b"),
        (r"\b(?:increased|increases|rose|rising)\b", r"\b(?:decreased|decreases|fell|falling)\b"),
        (r"\b(?:approved|approves|accepted)\b", r"\b(?:rejected|rejects|denied)\b"),
        (r"\b(?:opened|opens|open)\b", r"\b(?:closed|closes|shut)\b"),
        (r"\b(?:present|attended)\b", r"\b(?:absent|missing)\b"),
        (r"\b(?:included|includes)\b", r"\b(?:excluded|excludes)\b"),
        (r"\b(?:rescued|saved)\b", r"\b(?:died|dead|killed)\b"),
    ]
    for left, right in antonym_pairs:
        if (re.search(left, p) and re.search(right, h)) or (
            re.search(right, p) and re.search(left, h)
        ):
            return "explicit_antonym_pair"

    # Require the same specific measurement, not generic words such as
    # "year", "date", or "people". Different events/people can have different
    # numbers without contradicting each other.
    metric_patterns = {
        "net_worth": r"\bnet\s+worth\b",
        "age": r"\b(?:age|aged)\b|\b\d+\s*-\s*year\s*-\s*old\b",
        "height": r"\bheight\b",
        "weight": r"\bweight\b",
        "distance": r"\b(?:distance|miles?|kilometers?|kilometres?)\b",
        "population": r"\bpopulation\b",
        "percentage": r"\b(?:percent|percentage)\b",
        "money": r"\b(?:salary|price|cost|revenue|income|budget|worth)\b",
        "duration": r"\b(?:duration|hours?|days?|weeks?|months?)\b",
        "temperature": r"\b(?:temperature|degrees?)\b",
        "speed": r"\b(?:speed|mph|km/h)\b",
        "votes": r"\b(?:votes?|points?)\b",
    }
    p_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", p))
    h_numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", h))
    shared_metric = any(
        re.search(pattern, p) and re.search(pattern, h)
        for pattern in metric_patterns.values()
    )
    if p_numbers and h_numbers and p_numbers.isdisjoint(h_numbers) and shared_metric:
        return "conflicting_numeric_value"

    # Different dates are contradictory only when both statements describe
    # the same action (e.g. the same person's death date).
    month_pattern = (
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\b"
    )
    date_regex = (
        r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
        r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\s+(?:(\d{1,2})\s*,?\s*)?(\d{4})?\b"
    )
    p_dates = {
        (m.group(1), m.group(2) or "", m.group(3) or "")
        for m in re.finditer(date_regex, p)
    }
    h_dates = {
        (m.group(1), m.group(2) or "", m.group(3) or "")
        for m in re.finditer(date_regex, h)
    }
    if p_dates and h_dates and p_dates.isdisjoint(h_dates) and _same_action(p, h):
        return "conflicting_date_for_shared_action"

    return ""

def _support_relevance_gate(premise, hypothesis, overlap=None):
    """Conservative support gate with a fallback for strong lexical alignment.

    The NLI model remains the decision-maker. This gate only decides whether a
    pair is sufficiently related to score. Contradiction still uses the stricter
    subject-and-action gate below.
    """
    if overlap is None:
        overlap = _overlap(premise, hypothesis)
    return (
        overlap >= 0.20
        and (
            _same_subject(premise, hypothesis)
            or _same_action(premise, hypothesis)
            or overlap >= 0.50
        )
    )


def _contradiction_gate_reason(premise, hypothesis, overlap=None):
    """Return why a pair is safe enough to consider as a contradiction."""
    if overlap is None:
        overlap = _overlap(premise, hypothesis)
    if overlap < 0.20:
        return ""
    if not _same_subject(premise, hypothesis):
        return ""
    return _explicit_contradiction_signal(premise, hypothesis)


def _contradiction_relevance_gate(premise, hypothesis, overlap=None):
    """Require subject alignment AND an explicit conflicting feature.

    NLI confidence alone is not enough: V5 showed that unrelated statements
    about the same entity can receive near-1.0 contradiction scores.
    """
    return bool(_contradiction_gate_reason(premise, hypothesis, overlap))


def _is_question_sentence(sentence):
    """Questions/prompts are not factual premises for NLI verification."""
    value = str(sentence or "").strip()
    if not value:
        return True
    if "?" in value:
        return True
    low = value.lower()
    # PDF exercise prompts often lose punctuation during extraction.
    return bool(re.match(
        r"^(?:what|which|where|when|why|how|who|whom|whose|"
        r"in which|identify|explain|describe|define|name|list|"
        r"write|state|mention|give)\b", low
    ))


@lru_cache(maxsize=512)
def _split_evidence(text):
    """Split passages into sentence and clause-sized evidence units.

    Clause splitting is important for compound statements such as
    "They capture light energy ..., while water is split and oxygen is released".
    It lets the verifier evaluate the water-splitting proposition against the
    clause that actually states it, instead of an unrelated sentence elsewhere
    in the retrieved corpus.
    """
    text = str(text or "").replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "", text)
    text = re.sub(r"[\r\n]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text) if s.strip()]
    units = []
    for sentence in sentences:
        units.append(sentence)
        # Split subordinate/conjoined clauses while retaining their subject and verb.
        clauses = re.split(r",\s*(?:while|whereas)\s+|\s+while\s+|;\s*", sentence, flags=re.I)
        units.extend(c.strip(" ,;") for c in clauses if c.strip(" ,;"))
    # Keep short factual clauses (e.g. "Water is split.") but discard fragments.
    units = [u for u in units if len(_tokens(u)) >= 3]
    windows = list(units)
    windows.extend(units[i] + " " + units[i+1] for i in range(len(units)-1))
    return list(dict.fromkeys(windows))

def _predict_nli(premise, hypothesis):
    _load_model()
    device = next(_model.parameters()).device
    inputs = _tokenizer(
        str(premise), str(hypothesis), return_tensors="pt",
        truncation="only_first", max_length=384, padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        logits = _model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
    scores = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
    for i, prob in enumerate(probs):
        label = _label_map.get(i, "")
        if "entail" in label:
            scores["entailment"] = float(prob)
        elif "contrad" in label:
            scores["contradiction"] = float(prob)
        elif "neutral" in label:
            scores["neutral"] = float(prob)
    if abs(sum(scores.values()) - 1.0) > 0.02:
        raise RuntimeError(f"NLI label mapping failed: {scores}; labels={_label_map}")
    return scores

def _empty(claim, reason):
    return {
        "claim": claim, "verdict": "INSUFFICIENT EVIDENCE", "confidence": 0.0,
        "scores": {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0},
        "explanation": reason, "evidence": [],
    }

def verify_claim(claim, evidence_chunks):
    usable = []
    for row in evidence_chunks or []:
        if not isinstance(row, dict):
            continue
        text = str(row.get("text") or "").strip()
        try:
            sim = float(row.get("similarity", 0.0))
        except (TypeError, ValueError):
            sim = 0.0
        if text and sim >= float(config.MIN_RETRIEVAL_SIMILARITY):
            usable.append((row, sim))
    if not usable:
        return _empty(claim, "No retrieved passage passed the minimum similarity threshold.")

    # Prefer retrieved passages that are lexically about the claim. The overlap
    # gate is especially important for CONTRADICTED: an unrelated sentence must
    # never be treated as proof that a claim is false.
    scored = []
    # Rank candidate passages by claim-term overlap first, then retrieval
    # similarity. This retains a highly relevant passage from the original
    # question search even when a claim-only embedding query ranks unrelated
    # passages above it. Inspect up to 16 candidates to avoid dropping evidence.
    usable = sorted(
        usable,
        key=lambda x: (_overlap(x[0].get("text", ""), claim), x[1]),
        reverse=True,
    )
    for row, sim in usable[:16]:
        candidates = _split_evidence(row["text"]) or [str(row["text"])[:1200]]
        for sentence in candidates:
            if _is_question_sentence(sentence):
                continue
            overlap = _overlap(sentence, claim)
            try:
                scores = _predict_nli(sentence, claim)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or not torch.cuda.is_available():
                    raise
                global _model, _tokenizer, _label_map
                _model = _tokenizer = _label_map = None
                gc.collect()
                torch.cuda.empty_cache()
                config.RAG_DEVICE = "cpu"
                scores = _predict_nli(sentence, claim)
            scored.append((row, sentence, sim, overlap, scores))

    return _finalize_claim_verification(claim, scored)


# Bounded cache for repeated evidence/claim pairs during benchmark evaluation.
# It does not change verdict logic; it only reuses the exact same NLI scores.
_NLI_SCORE_CACHE = OrderedDict()
_NLI_SCORE_CACHE_MAXSIZE = 5000


def _scores_from_probabilities(probs):
    scores = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
    for i, prob in enumerate(probs):
        label = _label_map.get(i, "")
        if "entail" in label:
            scores["entailment"] = float(prob)
        elif "contrad" in label:
            scores["contradiction"] = float(prob)
        elif "neutral" in label:
            scores["neutral"] = float(prob)
    if abs(sum(scores.values()) - 1.0) > 0.02:
        raise RuntimeError(f"NLI label mapping failed: {scores}; labels={_label_map}")
    return scores


def _predict_nli_pairs_batched(pairs, batch_size=8, progress_callback=None):
    """Run batched NLI inference; shrink batches on CUDA OOM before CPU fallback."""
    global _model, _tokenizer, _label_map
    if not pairs:
        return []
    _load_model()
    device = next(_model.parameters()).device
    results = []
    total = len(pairs)
    effective_batch = max(1, int(batch_size))
    start = 0

    while start < total:
        current_batch = pairs[start:start + effective_batch]
        inputs = None
        try:
            inputs = _tokenizer(
                [str(p[0]) for p in current_batch],
                [str(p[1]) for p in current_batch],
                return_tensors="pt",
                truncation="only_first",
                max_length=384,
                padding=True,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = _model(**inputs).logits
                probabilities = torch.softmax(logits, dim=-1).detach().cpu().tolist()
            results.extend(_scores_from_probabilities(row) for row in probabilities)
            start += len(current_batch)
            if progress_callback:
                progress_callback(start, total)
        except RuntimeError as exc:
            is_cuda_oom = (
                "out of memory" in str(exc).lower()
                and torch.cuda.is_available()
                and str(device).startswith("cuda")
            )
            if not is_cuda_oom:
                raise
            if inputs is not None:
                del inputs
            gc.collect()
            torch.cuda.empty_cache()
            if effective_batch > 1:
                effective_batch = max(1, effective_batch // 2)
                print(
                    f"\nCUDA memory pressure: reducing NLI batch size to {effective_batch} and retrying...",
                    flush=True,
                )
                continue
            # Only fall back to CPU if even a single-pair CUDA batch cannot fit.
            _model = _tokenizer = _label_map = None
            gc.collect()
            torch.cuda.empty_cache()
            config.RAG_DEVICE = "cpu"
            _load_model()
            device = next(_model.parameters()).device
    return results

def _finalize_claim_verification(claim, scored):
    if not scored:
        return _empty(claim, "No usable evidence sentences were found.")

    support_candidates = [x for x in scored if _support_relevance_gate(x[1], claim, x[3])]
    contradiction_candidates = [x for x in scored if _contradiction_relevance_gate(x[1], claim, x[3])]
    best_entail = max(support_candidates, key=lambda x: (x[4]["entailment"], x[2], x[3])) if support_candidates else None
    best_contra = max(contradiction_candidates, key=lambda x: (x[4]["contradiction"], x[2], x[3])) if contradiction_candidates else None
    ent = best_entail[4]["entailment"] if best_entail else 0.0
    con = best_contra[4]["contradiction"] if best_contra else 0.0

    if best_entail and ent >= float(config.NLI_ENTAILMENT_THRESHOLD) and ent >= con:
        verdict, confidence, chosen = "SUPPORTED", ent, best_entail
    elif best_contra and con >= float(config.NLI_CONTRADICTION_THRESHOLD) and con > ent:
        verdict, confidence, chosen = "CONTRADICTED", con, best_contra
    else:
        # Always show the exact highest-scoring NLI pair, not a separately
        # selected lexical sentence. This makes diagnostics auditable.
        chosen = max(scored, key=lambda x: (max(x[4]["entailment"], x[4]["contradiction"]), x[3], x[2]))
        verdict = "INSUFFICIENT EVIDENCE"
        confidence = 0.0

    row, sentence, sim, overlap, scores = chosen
    pair_diagnostics = []
    # Always include the exact pair that determined the final verdict. V5 only
    # retained the five highest raw NLI pairs, which could omit the selected
    # gated pair and make the displayed evidence appear inconsistent.
    ordered_pairs = [chosen]
    for candidate in sorted(
        scored,
        key=lambda x: max(x[4]["entailment"], x[4]["contradiction"]),
        reverse=True,
    ):
        if candidate is chosen:
            continue
        if any(candidate[1] == prior[1] and candidate[0] == prior[0] for prior in ordered_pairs):
            continue
        ordered_pairs.append(candidate)
        if len(ordered_pairs) >= 5:
            break

    for candidate in ordered_pairs:
        r, sent, retrieval_sim, ov, sc = candidate
        support_ok = _support_relevance_gate(sent, claim, ov)
        contradiction_reason = _contradiction_gate_reason(sent, claim, ov)
        pair_diagnostics.append({
            "premise": sent[:1200], "hypothesis": str(claim)[:1200],
            "scores": {k: round(float(v), 4) for k, v in sc.items()},
            "token_overlap": round(float(ov), 4),
            "same_subject": bool(_same_subject(sent, claim)),
            "same_action": bool(_same_action(sent, claim)),
            "support_gate_passed": bool(support_ok),
            "contradiction_gate_passed": bool(bool(contradiction_reason)),
            "contradiction_gate_reason": contradiction_reason,
            "selected_for_verdict": candidate is chosen,
            "retrieval_similarity": round(float(retrieval_sim), 4),
            "source": r.get("source", "Unknown source"),
            "page": r.get("page", "Unknown page"),
        })
    return {
        "claim": claim, "verdict": verdict,
        "confidence": round(float(confidence), 4),
        "scores": {k: round(float(v), 4) for k, v in scores.items()},
        "explanation": (
            "A relevant evidence sentence supports the claim." if verdict == "SUPPORTED" else
            "A relevant evidence sentence directly conflicts with the claim." if verdict == "CONTRADICTED" else
            "No evidence pair passed the required relevance and NLI confidence checks."
        ),
        "evidence": [{
            "source": row.get("source", "Unknown source"),
            "page": row.get("page", "Unknown page"),
            "similarity": round(float(sim), 4), "text": sentence[:1200],
        }],
        "pair_diagnostics": pair_diagnostics,
    }


def verify_claims_batch(claims, evidence_chunks, batch_size=8, progress_callback=None):
    """Verify multiple claims with the application's exact rules, batching NLI inference.

    The same evidence splitting, candidate ranking, relevance gate, model,
    label mapping and thresholds are used as verify_claim(). Only model
    invocation is batched. A bounded in-memory cache reuses duplicate pairs.
    """
    claims = list(claims or [])
    if not claims:
        return []

    usable = []
    for row in evidence_chunks or []:
        if not isinstance(row, dict):
            continue
        text = str(row.get("text") or "").strip()
        try:
            sim = float(row.get("similarity", 0.0))
        except (TypeError, ValueError):
            sim = 0.0
        if text and sim >= float(config.MIN_RETRIEVAL_SIMILARITY):
            usable.append((row, sim))

    if not usable:
        return [
            _empty(claim, "No retrieved passage passed the minimum similarity threshold.")
            for claim in claims
        ]

    prepared = []
    uncached_key_to_refs = {}
    for claim_index, claim in enumerate(claims):
        ranked = sorted(
            usable,
            key=lambda x: (_overlap(x[0].get("text", ""), claim), x[1]),
            reverse=True,
        )
        candidates_for_claim = []
        for row, sim in ranked[:16]:
            sentences = _split_evidence(row["text"]) or [str(row["text"])[:1200]]
            for sentence in sentences:
                if _is_question_sentence(sentence):
                    continue
                overlap = _overlap(sentence, claim)
                candidate = [row, sentence, sim, overlap, None]
                candidates_for_claim.append(candidate)
                key = (sentence, str(claim))
                cached = _NLI_SCORE_CACHE.get(key)
                if cached is not None:
                    _NLI_SCORE_CACHE.move_to_end(key)
                    candidate[4] = cached
                else:
                    candidate_index = len(candidates_for_claim) - 1
                    uncached_key_to_refs.setdefault(key, []).append(
                        (claim_index, candidate_index)
                    )
        prepared.append(candidates_for_claim)

    uncached_pairs = list(uncached_key_to_refs.keys())
    batch_scores = _predict_nli_pairs_batched(
        uncached_pairs,
        batch_size=batch_size,
        progress_callback=progress_callback,
    )
    for key, scores in zip(uncached_pairs, batch_scores):
        for claim_index, candidate_index in uncached_key_to_refs[key]:
            prepared[claim_index][candidate_index][4] = scores
        _NLI_SCORE_CACHE[key] = scores
        _NLI_SCORE_CACHE.move_to_end(key)
        while len(_NLI_SCORE_CACHE) > _NLI_SCORE_CACHE_MAXSIZE:
            _NLI_SCORE_CACHE.popitem(last=False)

    results = []
    for claim, candidates in zip(claims, prepared):
        scored = [
            (row, sentence, sim, overlap, scores)
            for row, sentence, sim, overlap, scores in candidates
            if scores is not None
        ]
        results.append(_finalize_claim_verification(claim, scored))
    return results


def get_nli_runtime_info():
    """Return the loaded model/device information for reproducible evaluation."""
    _load_model()
    return {
        "model": config.NLI_MODEL,
        "device": str(next(_model.parameters()).device),
        "entailment_threshold": float(config.NLI_ENTAILMENT_THRESHOLD),
        "contradiction_threshold": float(config.NLI_CONTRADICTION_THRESHOLD),
        "minimum_retrieval_similarity": float(config.MIN_RETRIEVAL_SIMILARITY),
    }



def _insufficient_from_candidate(claim, candidate=None):
    """Build an abstention without running NLI when no candidate passes relevance."""
    if candidate is None:
        return _empty(claim, "No evidence sentence passed the verifier's relevance gate.")
    row, sentence, sim, overlap = candidate
    return {
        "claim": claim,
        "verdict": "INSUFFICIENT EVIDENCE",
        "confidence": 0.0,
        "scores": {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0},
        "explanation": "No evidence sentence passed the verifier's relevance gate.",
        "evidence": [{
            "source": row.get("source", "Unknown source"),
            "page": row.get("page", "Unknown page"),
            "similarity": round(float(sim), 4),
            "text": sentence[:1200],
        }],
    }


def verify_claims_batch_fast(
    claims, evidence_chunks, batch_size=16, progress_callback=None, return_stats=False
):
    """Fast verifier that scores support and contradiction candidate pools.

    Candidate prefiltering is intentionally broader than the final verdict
    gates so high-contradiction pairs are not discarded before NLI inference.
    Final verdicts still require relevance checks and configured NLI thresholds.
    """
    claims = list(claims or [])
    stats = {
        "candidate_sentences": 0,
        "relevant_sentences": 0,
        "filtered_irrelevant_sentences": 0,
        "nli_pairs": 0,
        "cache_hits": 0,
    }
    if not claims:
        return ([], stats) if return_stats else []

    usable = []
    for row in evidence_chunks or []:
        if not isinstance(row, dict):
            continue
        text = str(row.get("text") or "").strip()
        try:
            sim = float(row.get("similarity", 0.0))
        except (TypeError, ValueError):
            sim = 0.0
        if text and sim >= float(config.MIN_RETRIEVAL_SIMILARITY):
            usable.append((row, sim))

    if not usable:
        results = [
            _empty(claim, "No retrieved passage passed the minimum similarity threshold.")
            for claim in claims
        ]
        return (results, stats) if return_stats else results

    prepared = []
    uncached_key_to_refs = {}
    for claim_index, claim in enumerate(claims):
        ranked = sorted(
            usable,
            key=lambda x: (_overlap(x[0].get("text", ""), claim), x[1]),
            reverse=True,
        )
        all_candidates = []
        relevant_candidates = []
        for row, sim in ranked[:16]:
            sentences = _split_evidence(row["text"]) or [str(row["text"])[:1200]]
            for sentence in sentences:
                if _is_question_sentence(sentence):
                    continue
                overlap = _overlap(sentence, claim)
                stats["candidate_sentences"] += 1
                candidate = [row, sentence, sim, overlap, None]
                all_candidates.append(candidate)
                # Score both support-relevant and contradiction-relevant pairs.
                # The old fast path scored only support-gated pairs, so a pair
                # that could establish contradiction never reached NLI.
                candidate_relevant = (
                    _support_relevance_gate(sentence, claim, overlap)
                    or _contradiction_relevance_gate(sentence, claim, overlap)
                    or overlap >= 0.15
                )
                if candidate_relevant:
                    relevant_candidates.append(candidate)
                    stats["relevant_sentences"] += 1
                    key = (sentence, str(claim))
                    cached = _NLI_SCORE_CACHE.get(key)
                    if cached is not None:
                        _NLI_SCORE_CACHE.move_to_end(key)
                        candidate[4] = cached
                        stats["cache_hits"] += 1
                    else:
                        candidate_index = len(relevant_candidates) - 1
                        uncached_key_to_refs.setdefault(key, []).append(
                            (claim_index, candidate_index)
                        )
        stats["filtered_irrelevant_sentences"] += (
            len(all_candidates) - len(relevant_candidates)
        )
        diagnostic = None
        if all_candidates:
            best = max(all_candidates, key=lambda x: (x[3], x[2]))
            diagnostic = (best[0], best[1], best[2], best[3])
        prepared.append({
            "claim": claim,
            "relevant": relevant_candidates,
            "diagnostic": diagnostic,
        })

    uncached_pairs = list(uncached_key_to_refs.keys())
    stats["nli_pairs"] = len(uncached_pairs)
    batch_scores = _predict_nli_pairs_batched(
        uncached_pairs,
        batch_size=batch_size,
        progress_callback=progress_callback,
    )
    for key, scores in zip(uncached_pairs, batch_scores):
        for claim_index, candidate_index in uncached_key_to_refs[key]:
            prepared[claim_index]["relevant"][candidate_index][4] = scores
        _NLI_SCORE_CACHE[key] = scores
        _NLI_SCORE_CACHE.move_to_end(key)
        while len(_NLI_SCORE_CACHE) > _NLI_SCORE_CACHE_MAXSIZE:
            _NLI_SCORE_CACHE.popitem(last=False)

    results = []
    for item in prepared:
        claim = item["claim"]
        relevant = item["relevant"]
        if not relevant:
            results.append(_insufficient_from_candidate(claim, item["diagnostic"]))
            continue
        scored = [
            (row, sentence, sim, overlap, scores)
            for row, sentence, sim, overlap, scores in relevant
            if scores is not None
        ]
        results.append(_finalize_claim_verification(claim, scored))

    return (results, stats) if return_stats else results
