"""
eval/faithfulness.py

Measures whether the model's generated text is actually SUPPORTED by
the context it was given.

WHAT "FAITHFULNESS" MEANS HERE
------------------------------
A triage answer can be wrong in two very different ways:

  * It can reach the wrong conclusion   -> caught by accuracy metrics.
  * It can reach the RIGHT conclusion for a reason that appears nowhere
    in the retrieved policy -> caught by nothing, unless you measure it.

The second is the dangerous one, because it looks fine. "Severity High
because this blocks the employee's core work and our SLA requires a
1-hour response" reads as authoritative whether or not the retrieved
context says anything of the sort. In an IT triage system whose entire
value proposition is "grounded in company policy", an ungrounded
justification is a product failure even when the severity label happens
to be right.

Concretely, this project already had exactly that failure: the severity
definitions were being filtered out of retrieval entirely (see
ingestion/chunking.py), so every severity justification was necessarily
ungrounded -- and nothing in the system noticed, because the answers
still read well.


WHY A DETERMINISTIC SCORER RATHER THAN LLM-AS-JUDGE
---------------------------------------------------
The obvious approach is RAGAS-style LLM-as-judge. Two problems here:

  1. The only model available locally is the same Llama 3.1 8B that
     generated the answer. A model grading its own output is a weak and
     systematically biased signal -- it shares exactly the blind spots
     that produced the error.
  2. A judge model is non-deterministic and slow, which makes it useless
     as a CI gate. A metric that returns a different number on the same
     input cannot define a regression threshold.

So the primary metric here is deterministic and targeted at the specific
way hallucination shows up in THIS domain: fabricated SPECIFICS.

Vague prose ("this seems urgent") is unhelpful but not dangerous. What
is dangerous is a confident, checkable, wrong detail:

    "...must be resolved within 2 hours"     <- an SLA that may not exist
    "...route this to #network-incidents"    <- a channel that may not exist
    "...the Security Incident Response Team" <- a team that may not exist

Every one of those is a literal string that either does or does not
appear in the retrieved context. That makes them exactly checkable, with
essentially no false positives, at zero cost and full determinism.

An optional LLM-judge mode is provided for the nuanced cases, clearly
separated and NOT used for gating. Both are reported, because they
measure different things: the deterministic scorer catches fabricated
specifics; a judge catches unsupported reasoning expressed in vague
language. Neither subsumes the other.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from config.settings import SEVERITIES

# ---------------------------------------------------------------------
# Claim extractors. Each finds one class of CHECKABLE specific -- a
# string whose presence in the context is objectively verifiable.
# ---------------------------------------------------------------------

# "#network-incidents", "#it-helpdesk"
_CHANNEL_RE = re.compile(r"#[a-z][a-z0-9-]{2,}")

# "2 hours", "15 minutes", "5 business days", "1 business day"
_DURATION_RE = re.compile(
    r"\b\d+\s*(?:business\s+)?(?:minute|minutes|hour|hours|day|days)\b",
    re.IGNORECASE,
)

# "Network Infrastructure Team", "Identity & Access Team",
# "Security Incident Response Team". Anchored on the literal word "Team"
# because an unanchored Title-Case matcher fires on ordinary sentence
# starts and floods the metric with noise.
_TEAM_RE = re.compile(r"\b(?:[A-Z][\w&]*\s+){1,4}Team\b")

# Text the model put in quotes. Under the decide@v2 prompt these are
# supposed to be verbatim spans from the context, which makes them the
# single most direct faithfulness signal available.
_QUOTED_RE = re.compile(r"[\"“]([^\"”]{8,200})[\"”]")

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass
class Claim:
    """One checkable assertion pulled out of generated text."""
    kind: str      # "channel" | "duration" | "team" | "quote" | "severity"
    text: str
    supported: bool = False


@dataclass
class FaithfulnessResult:
    score: float                       # supported / total, 1.0 if no claims
    n_claims: int
    n_supported: int
    unsupported: List[Claim] = field(default_factory=list)
    claims: List[Claim] = field(default_factory=list)
    # True when the text made no checkable claims at all. The score is
    # 1.0 in that case, but it is 1.0 the way an empty test suite passes
    # -- reported separately so a corpus of vague answers cannot quietly
    # earn a perfect score.
    no_checkable_claims: bool = False

    def as_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "n_claims": self.n_claims,
            "n_supported": self.n_supported,
            "no_checkable_claims": self.no_checkable_claims,
            "unsupported": [{"kind": c.kind, "text": c.text} for c in self.unsupported],
        }


def _normalise(text: str) -> str:
    """Lowercase and collapse whitespace, so line wrapping never causes a
    false 'unsupported' verdict."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_claims(text: str) -> List[Claim]:
    """Pull every checkable specific out of a piece of generated text."""
    claims: List[Claim] = []
    seen: Set[tuple] = set()

    def add(kind: str, value: str) -> None:
        value = value.strip()
        key = (kind, value.lower())
        if value and key not in seen:
            seen.add(key)
            claims.append(Claim(kind=kind, text=value))

    for match in _CHANNEL_RE.findall(text):
        add("channel", match)
    for match in _DURATION_RE.findall(text):
        add("duration", match)
    for match in _TEAM_RE.findall(text):
        add("team", match)
    for match in _QUOTED_RE.findall(text):
        add("quote", match)

    # Severity labels are checked because a justification that cites a
    # severity tier should be citing one the retrieved policy defines.
    for severity in SEVERITIES:
        if re.search(rf"\b{severity}\b", text):
            add("severity", severity)

    return claims


def _quote_supported(quote: str, context: str) -> bool:
    """
    A quoted span counts as supported if it appears verbatim, OR if a
    long contiguous run of it does.

    The partial allowance exists because models routinely quote
    accurately but trim a trailing clause or normalise punctuation. That
    is not hallucination, and scoring it as such would make the metric
    punish the exact behaviour the v2 prompt is trying to encourage --
    which would teach us to stop asking for quotes. A metric that
    penalises good behaviour gets optimised against.
    """
    norm_quote = _normalise(quote)
    if norm_quote in context:
        return True

    words = norm_quote.split()
    if len(words) < 6:
        return False

    # Slide a 6-word window; any window found verbatim counts.
    window = 6
    return any(
        " ".join(words[i:i + window]) in context
        for i in range(len(words) - window + 1)
    )


def score_faithfulness(
    generated_text: str,
    retrieved_chunks: Sequence[str],
    ticket_text: Optional[str] = None,
) -> FaithfulnessResult:
    """
    Score one piece of generated text against everything it was given.

    `ticket_text` is the employee's own words, and it counts as a
    legitimate source.

    THIS PARAMETER EXISTS BECAUSE THE SCORER WAS WRONG, and the way it
    was wrong is worth recording.

    Scoring the decide@v2 prompt, ACC-02 was flagged with an unsupported
    claim: "20 minutes". The model's justification said the employee
    "has a client presentation in 20 minutes" -- which is not an
    invention, it is a direct quote from the ticket:

        "...I have a client presentation in 20 minutes."

    The scorer only compared against retrieved POLICY chunks, so a
    perfectly grounded reference to the employee's own statement was
    counted as a hallucination. That single false positive dragged
    faithfulness_min from 1.00 to 0.50 and failed the gate -- which
    would have condemned a prompt version that was actually working.

    The general lesson, and it is the sharpest one in this project:
    A FALSE POSITIVE IN AN EVALUATION METRIC IS NOT A SMALL PROBLEM.
    It doesn't merely add noise -- it actively pushes you toward the
    wrong decision, and it does so while wearing the authority of a
    measurement. This one nearly caused a good change to be rejected on
    the strength of a number that was itself the bug.

    An eval that is wrong is more dangerous than no eval, because you
    act on it.
    """
    sources = list(retrieved_chunks)
    if ticket_text:
        sources.append(ticket_text)

    context = _normalise("\n".join(sources))
    claims = extract_claims(generated_text or "")

    if not claims:
        return FaithfulnessResult(
            score=1.0, n_claims=0, n_supported=0,
            no_checkable_claims=True,
        )

    for claim in claims:
        if claim.kind == "quote":
            claim.supported = _quote_supported(claim.text, context)
        else:
            claim.supported = _normalise(claim.text) in context

    n_supported = sum(1 for c in claims if c.supported)
    return FaithfulnessResult(
        score=n_supported / len(claims),
        n_claims=len(claims),
        n_supported=n_supported,
        unsupported=[c for c in claims if not c.supported],
        claims=claims,
    )


# ---------------------------------------------------------------------
# Secondary, softer signal: how much of the answer's substance is
# traceable to the context at all.
# ---------------------------------------------------------------------

def ngram_overlap(generated_text: str, retrieved_chunks: Sequence[str],
                  n: int = 5, ticket_text: Optional[str] = None) -> float:
    """
    Fraction of the answer's n-grams that also appear in the context.

    REPORTED BUT NEVER GATED, on purpose. It legitimately penalises good
    paraphrase and rewards copy-paste, so optimising for it would push
    the system toward regurgitating chunks verbatim. It is useful only
    as a directional signal -- a sudden drop across a whole eval run
    means answers stopped tracking their sources, which is worth
    looking at even though no single value is a pass/fail.
    """
    gen_words = _WORD_RE.findall((generated_text or "").lower())
    if len(gen_words) < n:
        return 1.0

    sources = list(retrieved_chunks) + ([ticket_text] if ticket_text else [])
    ctx_words = _WORD_RE.findall(" ".join(sources).lower())
    ctx_ngrams = {
        tuple(ctx_words[i:i + n]) for i in range(len(ctx_words) - n + 1)
    }
    gen_ngrams = [
        tuple(gen_words[i:i + n]) for i in range(len(gen_words) - n + 1)
    ]
    if not gen_ngrams:
        return 1.0

    return sum(1 for g in gen_ngrams if g in ctx_ngrams) / len(gen_ngrams)


# ---------------------------------------------------------------------
# Optional LLM-as-judge. Reported, never gated. See module docstring.
# ---------------------------------------------------------------------

JUDGE_PROMPT = """You are grading whether an IT triage assistant's answer is
supported by the reference material it was given.

REFERENCE MATERIAL:
{context}

ANSWER TO GRADE:
{answer}

Decide whether EVERY factual claim in the answer is supported by the
reference material. An answer is unsupported if it states any policy,
timeframe, team, process or requirement that does not appear above --
even if that statement is plausible or would be true in a typical company.

Reply with JSON only: {{"supported": true|false, "reason": "<one sentence>"}}
"""


def judge_faithfulness(
    generated_text: str,
    retrieved_chunks: Sequence[str],
    model: Optional[str] = None,
) -> Optional[dict]:
    """
    LLM-as-judge faithfulness check.

    Returns {"supported": bool, "reason": str} or None if the judge is
    unavailable or its output could not be parsed.

    IMPORTANT CAVEAT, stated in the returned payload as well as here:
    the default judge is the SAME local model that generated the answer.
    Self-grading is a systematically weak signal -- a model's blind spots
    are correlated between generating and grading. Treat this as a hint
    for manual review, never as a gate. Pointing `model` at a genuinely
    stronger, independent model is what would make this trustworthy.
    """
    try:
        import json
        import ollama as ollama_client
        from config.settings import LLM_MODEL
    except ImportError:
        return None

    prompt = JUDGE_PROMPT.format(
        context="\n".join(retrieved_chunks),
        answer=generated_text,
    )

    try:
        response = ollama_client.chat(
            model=model or LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format={
                "type": "object",
                "properties": {
                    "supported": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["supported", "reason"],
            },
            options={"temperature": 0},
        )
        verdict = json.loads(response["message"]["content"])
        verdict["self_graded"] = (model or LLM_MODEL)
        return verdict
    except Exception as exc:
        print(f"WARNING: faithfulness judge unavailable: {exc}")
        return None
