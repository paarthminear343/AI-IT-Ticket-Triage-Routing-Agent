"""
observability/grounding.py

Attach a grounding score to a trace.

WHY THIS IS ITS OWN MODULE
--------------------------
It started life as a private helper inside agents/graph.py, called on the
production path only. That was a bug, and the report surfaced it: eval
runs go through eval/run_eval.py, which calls the three nodes directly
(deliberately -- pinning a prompt version is an evaluation concern and
does not belong in the production entry point). So every eval trace was
written with no `grounding_score` at all, the report silently omitted its
GROUNDING section, and `grounding_mean` never appeared in the summary.

That mattered more than a missing line of output. eval/thresholds.yaml
names `grounding_mean` in the `ops` profile, and evaluate_gate treats a
named-but-missing metric as a FAILURE. The failure was invisible only
because the low-sample guard short-circuits the gate below 20 traces --
so the first genuinely gateable run would have failed for a reason
having nothing to do with grounding.

The fix is not to special-case the eval path. It is to have ONE
implementation both entry points call, which is what this module is.

LAYERING NOTE, because this looks like the product importing the test
suite and it is worth being precise about why it is not.

eval/faithfulness.py is a PURE SCORING FUNCTION -- stdlib plus settings,
no model, no golden set, no assertions. It answers "does every checkable
claim in this text appear in the context?" That is a property of a single
answer, computable at request time, and it is useful in production for
exactly the same reason it is useful in the eval: it catches a confident,
specific, fabricated detail.

Scoring it here rather than inside agents/nodes.py keeps the nodes free
of any analysis dependency -- the node produces the answer, the
orchestration layer observes it.
"""


def record_grounding(trace, state) -> None:
    """
    Score `state`'s answer and record it on `trace`.

    `state` is a TicketState; it is not type-annotated as one because
    importing agents.graph_state here would pull pydantic into a module
    that the CI gate imports with no dependencies installed beyond PyYAML.
    Duck typing costs nothing and keeps the import graph flat.

    Wrapped in a bare except: a scoring failure must never fail a ticket.
    Observability is not the product.
    """
    try:
        from eval.faithfulness import score_faithfulness

        # Score the text a human is actually shown: the severity
        # justification always, plus whichever branch the pipeline took.
        # Scoring the branch it did NOT take would be scoring an empty
        # string, which inflates the metric for free.
        generated = " ".join(filter(None, [
            state.severity_justification,
            state.self_service_answer if state.is_resolvable
            else state.ticket_summary,
        ]))
        result = score_faithfulness(
            generated,
            state.retrieved_chunks or [],
            # The ticket text is a legitimate grounding source -- an answer
            # that cites what the EMPLOYEE said is not hallucinating.
            ticket_text=state.raw_issue_text,
        )
        trace.record(
            grounding_score=result.score,
            n_unsupported_claims=len(result.unsupported),
            no_checkable_claims=result.no_checkable_claims,
        )
        if result.unsupported:
            # A fabricated specific is a real defect, and unlike a slow
            # request it will never show up in a latency chart.
            trace.event(
                "unsupported_claim",
                ", ".join(f"{c.kind}:{c.text[:40]}" for c in result.unsupported),
            )
    except Exception as exc:  # pragma: no cover - scoring must never break triage
        print(f"WARNING: grounding scoring failed ({exc}). Ticket unaffected.")
