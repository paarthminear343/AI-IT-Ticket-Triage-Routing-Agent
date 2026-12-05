"""
config/prompts.py

Loads versioned prompts from prompts/prompts.yaml and renders them
safely.

DESIGN NOTES
------------
Three things this module does that a naive `open().read()` would not:

1. SAFE RENDERING. Placeholders are {{name}}, substituted in a single
   left-to-right pass. Injected values are never re-scanned, so a
   retrieved policy chunk containing "{" or even "{{context}}" cannot
   break rendering or inject a placeholder. str.format() would fail on
   both counts -- it raises KeyError on any stray brace in the template
   AND would happily expand braces that came from retrieved content.

2. STRICT VARIABLE CHECKING. Every placeholder is declared up front in
   `required_vars`. Passing an unknown variable, or forgetting a
   required one, raises immediately. This mirrors the StrictBool choice
   in graph_state.py: a typo'd variable name should be a loud crash at
   startup, not a prompt silently rendered with a literal "{{contxt}}"
   left in it that quietly degrades model output.

3. PROVENANCE. Every loaded prompt carries a sha256 of its exact text.
   Eval runs record that hash, so a score is always traceable to the
   precise bytes that produced it -- even if someone later edits a
   version in place instead of adding a new one.

Prompts are parsed once and cached: the YAML file is read on first
access, not per ticket.
"""

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Dict, Optional

import yaml

from config.settings import BASE_DIR

PROMPTS_PATH = os.path.join(BASE_DIR, "prompts", "prompts.yaml")

# Matches {{ var_name }} with optional surrounding whitespace.
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


class PromptError(Exception):
    """Raised for any malformed prompt definition or bad render call."""


@dataclass(frozen=True)
class Prompt:
    """
    One concrete, resolved prompt version.

    Frozen because a loaded prompt is a fact about the config file, not
    a mutable object -- nothing downstream should be able to edit prompt
    text at runtime.
    """

    name: str           # e.g. "classify"
    version: str        # e.g. "v1"
    template: str       # raw text, placeholders unsubstituted
    description: str
    required_vars: tuple
    checksum: str       # sha256 of template, first 12 hex chars

    @property
    def ref(self) -> str:
        """Stable identifier for logs and eval reports: classify@v1#a1b2c3d4e5f6"""
        return f"{self.name}@{self.version}#{self.checksum}"

    def render(self, **kwargs) -> str:
        """
        Substitute declared variables into the template.

        Raises PromptError on a missing or unexpected variable rather
        than rendering something subtly wrong.
        """
        provided = set(kwargs)
        required = set(self.required_vars)

        missing = required - provided
        if missing:
            raise PromptError(
                f"{self.ref}: missing required variable(s): {sorted(missing)}"
            )

        unexpected = provided - required
        if unexpected:
            raise PromptError(
                f"{self.ref}: unexpected variable(s) {sorted(unexpected)}; "
                f"declared required_vars are {sorted(required)}"
            )

        # Single-pass substitution. re.sub with a function walks the
        # template exactly once and never revisits substituted text, so
        # untrusted injected content cannot introduce new placeholders.
        def _replace(match: re.Match) -> str:
            return str(kwargs[match.group(1)])

        return _PLACEHOLDER_RE.sub(_replace, self.template)


def _validate_and_build(name: str, version: str, spec: dict) -> Prompt:
    """Turn one raw YAML version block into a validated Prompt."""
    if not isinstance(spec, dict):
        raise PromptError(f"{name}.{version}: version block must be a mapping")

    template = spec.get("template")
    if not isinstance(template, str) or not template.strip():
        raise PromptError(f"{name}.{version}: 'template' must be a non-empty string")

    declared = spec.get("required_vars", []) or []
    if not isinstance(declared, list) or not all(isinstance(v, str) for v in declared):
        raise PromptError(f"{name}.{version}: 'required_vars' must be a list of strings")

    # Cross-check the declaration against reality. A placeholder present
    # in the text but absent from required_vars would silently survive
    # rendering as a literal "{{foo}}" inside the prompt sent to the LLM
    # -- exactly the kind of quiet degradation this module exists to stop.
    found = set(_PLACEHOLDER_RE.findall(template))
    declared_set = set(declared)

    undeclared = found - declared_set
    if undeclared:
        raise PromptError(
            f"{name}.{version}: template uses {sorted(undeclared)} but they are "
            f"not listed in required_vars"
        )

    unused = declared_set - found
    if unused:
        raise PromptError(
            f"{name}.{version}: required_vars lists {sorted(unused)} but the "
            f"template never uses them"
        )

    return Prompt(
        name=name,
        version=version,
        template=template,
        description=str(spec.get("description", "")).strip(),
        required_vars=tuple(sorted(declared_set)),
        checksum=hashlib.sha256(template.encode("utf-8")).hexdigest()[:12],
    )


def _load_registry() -> Dict[str, Dict[str, object]]:
    """Read and fully validate prompts.yaml. Called once, then cached."""
    if not os.path.exists(PROMPTS_PATH):
        raise PromptError(f"prompt registry not found at {PROMPTS_PATH}")

    with open(PROMPTS_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict) or not raw:
        raise PromptError("prompts.yaml must contain at least one prompt entry")

    registry: Dict[str, Dict[str, object]] = {}

    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise PromptError(f"{name}: entry must be a mapping")

        versions = entry.get("versions")
        if not isinstance(versions, dict) or not versions:
            raise PromptError(f"{name}: must define a non-empty 'versions' mapping")

        active = entry.get("active")
        if active not in versions:
            raise PromptError(
                f"{name}: active version '{active}' is not defined in versions "
                f"({sorted(versions)})"
            )

        # Validate EVERY version, not just the active one. A broken
        # inactive version is a landmine: it only explodes the day
        # someone flips `active` to it, which is the worst possible
        # moment to discover a typo.
        built = {v: _validate_and_build(name, v, spec) for v, spec in versions.items()}
        registry[name] = {"active": active, "versions": built}

    return registry


# Module-level cache. Populated on first get_prompt() call, not at
# import time, so a malformed YAML file produces an error at the point
# of use with a clear traceback rather than an opaque import failure.
_REGISTRY: Optional[Dict[str, Dict[str, object]]] = None


def get_prompt(name: str, version: Optional[str] = None) -> Prompt:
    """
    Fetch a prompt by name, defaulting to whichever version is marked
    `active` in prompts.yaml.

    Pass an explicit `version` to pin a specific one -- this is how the
    eval harness A/B tests two prompt versions without editing any code
    or config.
    """
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _load_registry()

    if name not in _REGISTRY:
        raise PromptError(
            f"unknown prompt '{name}'; available: {sorted(_REGISTRY)}"
        )

    entry = _REGISTRY[name]
    versions: Dict[str, Prompt] = entry["versions"]  # type: ignore[assignment]
    resolved = version or entry["active"]

    if resolved not in versions:
        raise PromptError(
            f"unknown version '{resolved}' for prompt '{name}'; "
            f"available: {sorted(versions)}"
        )

    return versions[resolved]


def list_prompts() -> Dict[str, Dict[str, str]]:
    """Introspection helper: every prompt, its versions, and which is active."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _load_registry()

    return {
        name: {
            "active": entry["active"],
            "versions": sorted(entry["versions"]),  # type: ignore[arg-type]
        }
        for name, entry in _REGISTRY.items()
    }


def reset_cache() -> None:
    """Drop the cache so the next get_prompt() re-reads from disk. Tests only."""
    global _REGISTRY
    _REGISTRY = None


if __name__ == "__main__":
    # python3 -m config.prompts  -> print the registry and validate it
    for prompt_name, info in list_prompts().items():
        print(f"{prompt_name}: active={info['active']} versions={info['versions']}")
        for v in info["versions"]:
            p = get_prompt(prompt_name, v)
            marker = "*" if v == info["active"] else " "
            print(f"  {marker} {p.ref}  vars={list(p.required_vars)}  "
                  f"({len(p.template)} chars)")
