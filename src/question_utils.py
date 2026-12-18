import re

def question_proposition(question):
    """Convert a simple do/does polar question into its declarative proposition.

    This is a general question-semantics check, not a domain-specific rule.
    Example: "Do plants absorb water?" -> "Plants absorb water."
    """
    q = re.sub(r"\s+", " ", str(question or "").strip()).rstrip("?!. ")
    match = re.match(r"^(do|does)\s+(.+?)\s+([a-z][a-z-]*)(\s+.+)?$", q, re.I)
    if not match:
        return None
    auxiliary, subject, verb, tail = match.groups()
    if auxiliary.lower() == "does":
        low = verb.lower()
        if low.endswith("y") and len(low) > 1 and low[-2] not in "aeiou":
            verb = verb[:-1] + "ies"
        elif low.endswith(("s", "x", "z", "ch", "sh", "o")):
            verb = verb + "es"
        else:
            verb = verb + "s"
    proposition = f"{subject} {verb}{tail or ''}".strip()
    if proposition:
        proposition = proposition[0].upper() + proposition[1:] + "."
    return proposition


