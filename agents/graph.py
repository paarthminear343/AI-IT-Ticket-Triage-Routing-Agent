"""
agents/graph.py

Wires the three nodes (Classify, Retrieve, Decide) into a runnable
LangGraph StateGraph. Defines the linear edges between nodes and the
conditional branch after Decide based on is_resolvable.

This file exposes one function, run_triage(), which is what
ui/app.py will call with the employee's raw issue text and get back
the fully-populated final TicketState.
"""

from langgraph.graph import StateGraph, START, END

from typing import Optional

from agents.graph_state import TicketState
from agents.nodes import classify_node, retrieve_node, decide_node
from observability.trace import Trace, use_trace


def _route_after_decide(state: TicketState) -> str:
    """
    Conditional edge function: reads the state AFTER decide_node has
    run, and returns the name of which branch to take next.

    This is plain Python logic, not an LLM call -- decide_node has
    already made the actual resolvability judgment; this function
    just routes based on that already-made decision.
    """
    if state.is_resolvable:
        return "resolved"
    else:
        return "unresolved"


def build_graph():
    """
    Constructs and compiles the LangGraph StateGraph.

    Returns a compiled graph object with an .invoke() method, which
    runs the full Classify -> Retrieve -> Decide pipeline given an
    initial state.
    """
    graph = StateGraph(TicketState)

    # Register each node function under a name string.
    graph.add_node("classify", classify_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("decide", decide_node)

    # Fixed, unconditional edges -- always run in this order.
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "retrieve")
    graph.add_edge("retrieve", "decide")

    # Conditional edge: after "decide", call _route_after_decide to
    # decide which branch to take. The dict maps the string returned
    # by _route_after_decide to the node/END it should go to -- since
    # neither branch needs further processing, both map straight to END.
    graph.add_conditional_edges(
        "decide",
        _route_after_decide,
        {
            "resolved": END,
            "unresolved": END,
        },
    )

    return graph.compile()


# Build the graph once at module import time (compiling is a one-time
# setup cost, not something to repeat per ticket).
_compiled_graph = build_graph()


def _record_grounding(trace, state: TicketState) -> None:
    """
    Score this answer's grounding and attach it to the trace.

    The implementation lives in observability/grounding.py so that the
    eval harness -- which calls the nodes directly and never touches this
    file -- can call the exact same code. It used to live here, and the
    result was that every eval trace was written with no grounding score
    at all. See that module's docstring for why that was worse than it
    looked.

    One implementation, three consumers: the eval scores it against
    labelled tickets in batch, the eval's traces carry it, and live
    requests carry it. If the scorer is ever wrong (it was once -- it
    flagged a quote from the employee's own ticket as a hallucination),
    it gets fixed in one place.
    """
    from observability.grounding import record_grounding

    record_grounding(trace, state)


def run_triage(
    raw_issue_text: str,
    ticket_id: Optional[str] = None,
    source: str = "app",
    write_trace: bool = True,
) -> TicketState:
    """
    Public entry point for the whole pipeline. Given an employee's raw
    issue description, runs it through Classify -> Retrieve -> Decide and
    returns the final, fully-populated TicketState.

    This is the ONE function ui/app.py needs to call.

    TRACING (Phase 1)
    -----------------
    A Trace is created here and made current for the duration of the
    call, so every node can attach spans, token counts and degradation
    events without any of them being passed a tracer. One JSON line is
    appended when the request finishes.

    Note `finally`: the trace is written even if the pipeline RAISES.
    That is deliberate and it is the case you most want recorded -- a
    request that crashed is exactly the one worth having a timing and a
    partial span list for. Writing traces only on success would give you
    observability that disappears precisely when something breaks.

    `source` separates real usage ("app") from harness runs ("eval") so
    a batch of 22 eval tickets cannot distort the latency percentiles
    that are meant to describe how the app behaves for a person.
    """
    initial_state = TicketState(raw_issue_text=raw_issue_text)
    trace = Trace(ticket_id=ticket_id, source=source)

    try:
        with use_trace(trace):
            # .invoke() returns a plain dict (LangGraph's internal state
            # representation), not our TicketState class directly --
            # convert it back explicitly so callers (ui/app.py) can
            # reliably use attribute access (result.category).
            final_state_dict = _compiled_graph.invoke(initial_state)
            final_state = TicketState(**final_state_dict)
            _record_grounding(trace, final_state)
        return final_state
    except Exception as exc:
        trace.event("pipeline_error", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if write_trace:
            trace.write()

if __name__ == "__main__":
    # Quick manual test when running this file directly:
    # python3 -m agents.graph
    test_result = run_triage("My WiFi keeps disconnecting every few minutes",
                             ticket_id="manual-smoke")
    print(f"Category: {test_result.category}")
    print(f"Severity: {test_result.severity}")
    print(f"Is resolvable: {test_result.is_resolvable}")
    if test_result.is_resolvable:
        print(f"Self-service answer:\n{test_result.self_service_answer}")
    else:
        print(f"Routing: {test_result.routing_team} / {test_result.routing_channel}")
        print(f"Ticket summary: {test_result.ticket_summary}")