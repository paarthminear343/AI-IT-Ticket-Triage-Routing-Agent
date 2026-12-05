"""
ingestion/routing_table.py

Parses routing_rules.md into an exact (category, severity) -> (team,
channel) lookup table, built once at ingestion time and saved as JSON.


WHY THIS EXISTS: DON'T MAKE A DETERMINISTIC DECISION DEPEND ON A
PROBABILISTIC ONE
-----------------------------------------------------------------
Routing was previously resolved by scanning the RETRIEVED chunks at
request time for a markdown table and parsing the matching row out of
it. Three things were wrong with that, in increasing order of severity:

  1. It re-parsed the same static table on every single ticket. The
     table changes when someone edits a markdown file -- roughly never
     -- so parsing it per request is pure waste.

  2. It only worked if the retriever happened to surface the routing
     chunk in its top-k. Retrieval is a ranking problem with no
     guarantees; routing is a dictionary lookup with a single correct
     answer. Making the second depend on the first means a ranking
     change -- a new embedding model, a tuned k, an extra document --
     can silently break routing without touching any routing code.

  3. When it did fail, it fell back to "IT Helpdesk", which is ALSO a
     legitimate real answer for several rows. So the failure was
     invisible: n8n logged a confident team name for a route that was
     never actually resolved.

Measured on this corpus, failure mode 2 is not hypothetical. For the
ticket "My WiFi keeps disconnecting every few minutes", neither
retriever surfaced the Network routing table, so the routing decision
would have fallen back -- silently -- to IT Helpdesk instead of the
Network Infrastructure Team.

The general principle, which generalises well past this project:

    Retrieval belongs in the reasoning path (giving an LLM context to
    think with). It does not belong in the deterministic path (looking
    up a value that has exactly one correct answer).

Retrieval still surfaces routing context so the model can write a
sensible ticket summary. But the routing DECISION is now an exact
lookup that cannot silently degrade -- and if a (category, severity)
pair is genuinely missing from the table, that is reported as a real
error rather than papered over.
"""

import json
import os
from typing import Dict, List, Optional, Tuple

from config.settings import CATEGORIES, SEVERITIES

# The header row that identifies a routing table in the markdown.
TABLE_HEADER_CELLS = ("Severity", "Team", "Channel")


def _parse_markdown_row(line: str) -> Optional[List[str]]:
    """
    Split one markdown table row into stripped cell values.

    Returns None for anything that is not a data row.

    Stripping each cell rather than matching the raw line is what makes
    this immune to the alignment padding in the source file
    ("| High     | ..."), which broke an earlier exact-string version of
    this lookup.
    """
    line = line.strip()
    if not line.startswith("|"):
        return None

    # "| a | b |" -> ["", "a", "b", ""] -- drop the empty edges.
    cells = [c.strip() for c in line.split("|")]
    if cells and cells[0] == "":
        cells = cells[1:]
    if cells and cells[-1] == "":
        cells = cells[:-1]

    if len(cells) < 3:
        return None

    # Markdown separator row: |---|---|---|
    if all(set(c) <= set("-: ") and c for c in cells):
        return None

    return cells


def parse_routing_rules(markdown: str) -> Dict[str, Dict[str, dict]]:
    """
    Parse the whole routing_rules.md into:

        {category: {severity: {"team": ..., "channel": ..., "notes": ...}}}

    Sections are identified by an "## Routing Table: <Category>" heading;
    rows are read until the next heading. Anything outside a routing
    table section (Purpose, General Routing Notes) is ignored.
    """
    table: Dict[str, Dict[str, dict]] = {}
    current_category: Optional[str] = None
    in_table = False

    for line in markdown.splitlines():
        stripped = line.strip()

        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            current_category = None
            in_table = False
            # Match on the category name appearing in the heading, so
            # "Routing Table: Access-Account" resolves correctly. Longest
            # names first so "Access-Account" is not shadowed by a
            # shorter category that happens to be a substring.
            if heading.lower().startswith("routing table"):
                for category in sorted(CATEGORIES, key=len, reverse=True):
                    if category in heading:
                        current_category = category
                        table.setdefault(category, {})
                        break
            continue

        if current_category is None:
            continue

        cells = _parse_markdown_row(line)
        if cells is None:
            continue

        # The header row switches us into "reading data rows" mode.
        if tuple(cells[:3]) == TABLE_HEADER_CELLS:
            in_table = True
            continue

        if not in_table:
            continue

        severity, team, channel = cells[0], cells[1], cells[2]
        if severity not in SEVERITIES:
            # Not a severity row -- ignore rather than guess.
            continue

        table[current_category][severity] = {
            "team": team,
            "channel": channel,
            "notes": cells[3] if len(cells) > 3 else "",
        }

    return table


def validate_routing_table(table: Dict[str, Dict[str, dict]]) -> List[str]:
    """
    Return a list of human-readable problems with the parsed table.

    Completeness is checked at BUILD time, not at request time. Every
    (category, severity) pair the pipeline can possibly produce must
    have a row -- the Classify node emits one of CATEGORIES and the
    Decide node emits one of SEVERITIES, so the full cross product is
    reachable. A missing cell is a latent production incident: it
    surfaces as a mis-routed ticket at 2am rather than as a failed
    build, unless something checks for it here.
    """
    problems: List[str] = []

    for category in CATEGORIES:
        if category not in table:
            problems.append(f"no routing table found for category '{category}'")
            continue
        for severity in SEVERITIES:
            row = table[category].get(severity)
            if row is None:
                problems.append(f"missing row: category='{category}' severity='{severity}'")
            elif not row.get("team") or not row.get("channel"):
                problems.append(
                    f"incomplete row: category='{category}' severity='{severity}' "
                    f"(team={row.get('team')!r} channel={row.get('channel')!r})"
                )

    return problems


def save_routing_table(table: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, sort_keys=True)


def load_routing_table(path: str) -> Dict[str, Dict[str, dict]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def lookup(
    table: Dict[str, Dict[str, dict]],
    category: str,
    severity: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Exact (category, severity) -> (team, channel).

    Returns (None, None) on a miss. Deliberately does NOT substitute a
    default: the caller decides what to do about a miss and, crucially,
    records that a miss happened. Returning a plausible default from
    here is precisely how the old silent-fallback bug worked.
    """
    row = (table.get(category) or {}).get(severity)
    if not row:
        return None, None
    return row.get("team"), row.get("channel")
