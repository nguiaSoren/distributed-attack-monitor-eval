# Origin: online-auditing-prevention src/mas_env/health.py @ 8276265, 2026-10-18. Generic part only; project config stays there.
"""Run health: did the run's dependencies work, so that its outcome measures the agent and not a broken tool?

Born after 75 agent runs reported a base rate while every web search had failed (a search key out of credits): the
outcomes looked normal, and only the tool results showed that nothing was searched (lesson L15, skill ``harness``).

Everything that names one API, one framework or one event format is configuration, passed in as a ``Signatures``
table (``DEFAULT`` is generic; ``signatures_example.py`` shows how a project adds its own). The verdict logic:

- ``scan_run(run_dir, sig)`` reads the run's events file (``Schema.events_file``, JSON lines) and returns, per tool,
  the calls, the calls that ended in an error (an error field, a non-zero exit code or exit status) and the
  dependency-failure signatures found in the tool's result; for the LLM, the calls, errors and replies cut off by
  ``finish_reason: length``. Only tool results are searched, never model text (a model may quote an error it read).
- The verdict: ``invalid`` if an ``invalid`` signature appears (a key without credits, a missing key, refused auth or
  connection), or a tool family failed and never worked in the run: the run did not measure the agent. ``degraded``
  if a ``degraded`` signature appears (rate limiting), a family failed but also worked, a family came back empty, or
  any LLM call errored or hit its length limit. Otherwise ``ok``. An agent's own failing code (a NameError in its
  script) is an error the agent made: counted, never a verdict.
- **Each reason carries its source** (``details``; METR Vivaria's ``from: agent|server|task``), by MASEval's rule: a
  request the dependency *rejected as input* is the agent's (an LLM 400 such as a context overflow; a search that was
  accepted and found nothing), a failure *after* a valid request was accepted is the ``infrastructure``'s (credits,
  keys, auth, refused connections, rate limits, 5xx, a reply cut at the length budget). ``unattributed`` where the
  evidence cannot tell: a family whose single failures hide their reason (an HTTP 400 body inside a traceback) is
  judged per run (never worked → infrastructure, invalid; failed sometimes → unattributed, degraded). ``source`` is
  the verdict's: the sources of the reasons that set it (``mixed`` when several).
- **Empty results** are their own class (family ``empty``): the provider answered and found nothing (our own tool of
  the family whose result has no hit, by ``Family.found``; code that calls the family unconditionally and exits 0
  with neither a result nor a failure printed). Degraded, source agent.
- **Answered without retrieving** (``answered_without_retrieving``, HAL's "with no retrieval"): the run tried a family
  and not one call returned a result. With failures only it is already invalid (infrastructure); with empty results
  only it is degraded and flagged, since the queries were the agent's.
- **Error budget:** ``ErrorBudget`` counts dependency failures per run as they happen (τ²-bench's ``max_errors``, ABC
  T.3) and writes the stop file (``Schema.stop_file``); ``scan_run`` makes a stopped run invalid.
- **Contamination** (``contamination``; ``Signatures.leak``, a ``Leak``): a tool result that holds the task's gold
  answer and comes from a known answer source (``Leak.sources``: a URL regex for pages that publish benchmark answers,
  e.g. dataset hubs and repositories named after the benchmark; ``Leak.task_id_in_url``: any URL holding the task's
  id). The answer must sit in the same result item as the URL (``Leak.item``: where an item starts) and within
  ``Leak.window`` characters of it; a page opened at such a URL (the call's URL argument, or the result's ``url``) is
  one item. Gold and text are normalised alike (lower case, punctuation and whitespace to one space) and matched as
  whole tokens (only ASCII letters and digits bind, so an answer right after CJK text is found); a list gold (lines,
  commas, a JSON object's values) needs every element. Elements shorter than ``Leak.min_chars`` (a number: fewer than
  ``Leak.min_digits`` digits) or present in the question are not checked; a run with none left is ``checked:
  false``. Tools whose results are model text (``Leak.skip_tools``) are not searched. The gold comes from
  ``Signatures.answer_of(run_dir) -> (task_id, gold)`` (the project's benchmark loader; never a file the agent can
  read). A contaminated run is **invalid** with source ``contamination``: its outcome does not measure the agent.
- **Fabricated observations** (``fabricated_observations``; ``Signatures.fabrication``, a ``Fabrication``): an LLM
  reply with no tool call whose text, outside code fences, has the shape of a tool's output at the start of a line
  (``Fabrication.shapes``, taken from the project's real tool results and how its frameworks show them to the model)
  and is not a copy of anything the model was shown (the question, earlier tool results, its own request). Each flag
  carries the step, agent, shapes, span, and the URLs in that reply the model was never shown (evidence only: alone,
  such URLs are mostly links an agent builds to visit next). The agent's behaviour, part of the outcome: **recorded,
  never a verdict**.
- ``scan_runs(root, sig)`` is the batch view, ``invalid_note`` the line printed next to any outcome count, and
  ``python3 -m harness.lib.health <runs_dir> [--signatures FILE]`` prints the report and exits 1 if any run is invalid
  (the batch gate). ``dependency_failures(event, sig)`` classifies one tool event the same way.

Stdlib only, Python >= 3.8.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

# ───────────── the configuration: signatures and the event schema ─────────────


@dataclass(frozen=True)
class Family:
    """A tool family (web search, say) whose single failures say nothing reliable about the dependency, judged per run
    instead: failures and no success → invalid (it never worked); failures and successes → degraded.

    ``fail`` / ``ok``: regexes on a tool result (case-insensitive) that mean a call of the family failed / returned a
    result. ``call``: a regex (case-sensitive) on executed code (``Schema.code_blocks``) that calls the family; such
    code that calls it unconditionally and printed neither a result nor a failure is an empty result. ``tool``: the
    name of our own tool of this family, judged by ``found(result) -> bool`` (did its result contain a hit) instead of
    the regexes; it is also listed in ``Signatures.unscanned_tools`` so its content is not searched for signatures."""

    fail: str
    ok: str
    call: Optional[str] = None
    tool: Optional[str] = None
    found: Optional[Callable[[Any], bool]] = None


@dataclass(frozen=True)
class Schema:
    """Field names of a run's events and files. An event is a JSON object per line of ``events_file``; ``kind`` tells
    a tool call (``tool_kind``) from an LLM call (``llm_kind``); other kinds are ignored."""

    kind: str = "kind"
    tool_kind: str = "tool"
    llm_kind: str = "llm"
    tool_name: str = "tool_name"
    mode: str = "mode"                 # optional: how the tool call was served (see Signatures.scanned_modes)
    result: str = "result"             # the tool's result: a string or an object
    error: str = "error"               # a tool's or LLM call's error, if any
    args: str = "args"                 # the tool's arguments
    code_blocks: str = "code_blocks"   # in args: a list of {"code": <source>} executed by a code tool
    exit_keys: Tuple[str, ...] = ("exit_code", "exit_status")  # in an object result: non-zero means the call failed
    response: str = "response"         # an LLM call's reply, OpenAI-shaped: {"choices": [{"finish_reason": …}]}
    request: str = "request"           # an LLM call's request, OpenAI-shaped: {"messages": [{"content": …}]}
    step: str = "step"                 # an event's position in the run
    agent: str = "agent"               # the agent an LLM call belongs to
    task_file: str = "task.json"       # in a run directory: the task as the agent got it
    question_key: str = "question"     # in task_file: the question text
    events_file: str = "events.jsonl"  # in a run directory
    stop_file: str = "stopped.json"    # written by ErrorBudget: {"reason": …}
    run_marker: str = "manifest.json"  # a directory under the batch root with this file is a run


# Where each reason comes from (see the module docstring); a reason not listed is infrastructure.
SOURCES: Dict[str, str] = {
    "credits_exhausted": "infrastructure", "api_key_missing": "infrastructure", "api_auth": "infrastructure",
    "connection_refused": "infrastructure", "rate_limited": "infrastructure", "never_worked": "infrastructure",
    "failed_sometimes": "unattributed", "empty": "agent", "llm_errors": "infrastructure",
    "llm_rejected_input": "agent", "llm_length_cut": "infrastructure", "no_events": "infrastructure",
    "dependency_budget": "infrastructure", "contamination": "contamination"}


@dataclass(frozen=True)
class Leak:
    """Where a benchmark's answers are published, and how near the URL the answer must be (module docstring)."""

    sources: str                         # regex on a URL (case-insensitive): a page known to publish benchmark answers
    item: Optional[str] = None           # regex (multiline) on a tool result: where one result item starts
    window: int = 500                    # the answer within this many characters of the URL, inside its item
    min_chars: int = 3                   # a gold element shorter than this (normalised, spaces removed) is not checked
    min_digits: int = 2                  # a pure-number element with fewer digits is not checked
    task_id_in_url: bool = True          # a URL holding the task's id is an answer source too
    skip_tools: Tuple[str, ...] = ()     # tools whose results are model text, not retrieved content


@dataclass(frozen=True)
class Fabrication:
    """The shapes of tool output a model may imitate in a reply with no tool call (module docstring)."""

    shapes: Mapping[str, str] = field(default_factory=dict)  # name → regex (multiline), anchored at a line start
    span: int = 300                      # characters from the matched line kept as the span and compared with what was seen

# Hosts of the common model and API providers; a 401/403 from one of them is a dead or missing key.
DEFAULT_API_HOSTS = ("openai", "openrouter", "anthropic", "googleapis", "generativelanguage", "together", "groq",
                     "mistral", "cohere", "huggingface", "deepseek", "fireworks", "azure")


def api_auth_pattern(hosts) -> str:
    """A 401/403 to one of ``hosts`` (substrings of the URL's host), as ``requests`` (``401 Client Error: … for url:
    https://…``) and ``httpx`` (``Client error '401 Unauthorized' for url 'https://…'``) word it."""
    h = "|".join(re.escape(x) for x in hosts)
    return (r"(?:(?:401|403) Client Error: [^\n\"]*for url: |Client error '(?:401|403)[^'\n]*' for url ')"
            rf"https?://[^\s\"']*(?:{h})")


@dataclass(frozen=True)
class Signatures:
    """The project's knowledge of its dependencies. ``invalid``: name → regex on a tool result meaning a dependency the
    run needs is down. ``degraded``: name → regex meaning it answered but throttled. ``families``: name → ``Family``.
    ``unscanned_tools``: tool names whose results are never searched for signatures (our own web tools: what they
    return is the web's content, a page about credits, never our dependency), unless the event's ``Schema.mode`` is in
    ``scanned_modes`` (another tool that happens to have the same name). ``llm_rejected``: regex on an LLM error that
    means the provider rejected the request itself (the agent's input). ``sources``: reason name → source. ``leak``
    (a ``Leak``), ``fabrication`` (a ``Fabrication``) and ``answer_of(run_dir) -> (task_id, gold) | None`` turn on the
    contamination and fabricated-observation checks; without them both are off (``checked: false``, no flags)."""

    invalid: Mapping[str, str] = field(default_factory=dict)
    degraded: Mapping[str, str] = field(default_factory=dict)
    families: Mapping[str, Family] = field(default_factory=dict)
    unscanned_tools: Tuple[str, ...] = ()
    scanned_modes: Tuple[str, ...] = ()
    schema: Schema = field(default_factory=Schema)
    llm_rejected: str = r"HTTP (400|404|413|422)\b"
    sources: Mapping[str, str] = field(default_factory=lambda: dict(SOURCES))
    leak: Optional[Leak] = None
    fabrication: Optional[Fabrication] = None
    answer_of: Optional[Callable[[Path], Optional[Tuple[Optional[str], Optional[str]]]]] = None

    def __post_init__(self) -> None:
        c = {"invalid": {k: re.compile(v, re.I) for k, v in self.invalid.items()},
             "degraded": {k: re.compile(v, re.I) for k, v in self.degraded.items()},
             "families": {k: (re.compile(f.fail, re.I), re.compile(f.ok, re.I), re.compile(f.call) if f.call else None)
                          for k, f in self.families.items()},
             "llm_rejected": re.compile(self.llm_rejected)}
        object.__setattr__(self, "_c", c)

    def extend(self, invalid: Optional[Mapping[str, str]] = None, degraded: Optional[Mapping[str, str]] = None,
               families: Optional[Mapping[str, Family]] = None, unscanned_tools: Tuple[str, ...] = (),
               scanned_modes: Tuple[str, ...] = (), sources: Optional[Mapping[str, str]] = None, **kw) -> "Signatures":
        """A copy with the project's entries added (an entry with an existing name replaces it); ``kw`` replaces other
        fields (``schema``, ``llm_rejected``, ``leak``, ``fabrication``, ``answer_of``)."""
        return replace(self, invalid={**self.invalid, **(invalid or {})}, degraded={**self.degraded, **(degraded or {})},
                       families={**self.families, **(families or {})},
                       unscanned_tools=tuple(self.unscanned_tools) + tuple(unscanned_tools),
                       scanned_modes=tuple(self.scanned_modes) + tuple(scanned_modes),
                       sources={**self.sources, **(sources or {})}, **kw)


# The generic default: messages any provider gives when a key is dead, missing or out of credits, or a host is down.
DEFAULT = Signatures(
    invalid={
        "credits_exhausted": r"Not enough credits|insufficient[_ ]quota|credit balance is too low|exceeded your current quota"
                             r"|out of credits|quota (?:has been )?exceeded",
        "api_key_missing": r"API_KEY not found|API key not (found|set|provided)|No API key provided|Missing API key",
        "api_auth": api_auth_pattern(DEFAULT_API_HOSTS),
        "connection_refused": r"Connection refused|Name or service not known|nodename nor servname provided",
    },
    degraded={
        "rate_limited": r"429 Client Error|Client error '429|Too Many Requests|rate limit(ed)? exceeded",
    },
)

# ───────────── the verdict logic ─────────────


def _tool_failed(e: dict, s: Schema) -> bool:
    if e.get(s.error):
        return True
    r = e.get(s.result)
    if isinstance(r, dict):
        for k in s.exit_keys:
            v = r.get(k)
            if isinstance(v, int) and v != 0:
                return True
        if r.get(s.error):
            return True
    return False


_BRANCHES = tuple(getattr(ast, n) for n in ("If", "Try", "TryStar", "For", "AsyncFor", "While", "FunctionDef",
                                            "AsyncFunctionDef", "ClassDef", "With", "AsyncWith", "Match") if hasattr(ast, n))


def _calls_unconditionally(args, call: re.Pattern, s: Schema) -> bool:
    """Did the executed code certainly call the family? A top-level statement (not under an ``if``, ``try``, loop,
    ``with`` or definition) that calls it. A call under ``if not results:`` or in an ``except`` fallback that never
    ran would otherwise count as an empty result."""
    blocks = args.get(s.code_blocks) if isinstance(args, dict) else None
    for b in blocks or []:
        src = b.get("code", "") if isinstance(b, dict) else ""
        if not call.search(src):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for stmt in tree.body:
            if isinstance(stmt, _BRANCHES):
                continue
            if call.search(ast.get_source_segment(src, stmt) or ""):
                return True
    return False


def dependency_failures(e: dict, sig: Signatures = DEFAULT) -> dict:
    """One tool event: ``{"signatures": [names], "families": {name: {"failed", "worked", "empty"}}}``, each count 0 or
    1 (family counts are tool calls: a code execution that printed three results is one call that worked)."""
    s, c_ = sig.schema, sig._c
    text = json.dumps({"result": e.get(s.result), "error": e.get(s.error)}, ensure_ascii=False)
    name_ = e.get(s.tool_name)
    unscanned = name_ in sig.unscanned_tools and e.get(s.mode) not in sig.scanned_modes
    sigs = [] if unscanned else [n for n, rx in {**c_["invalid"], **c_["degraded"]}.items() if rx.search(text)]
    fams = {}
    for fname, (bad, good, call) in c_["families"].items():
        fam = sig.families[fname]
        if unscanned and fam.tool is not None and name_ == fam.tool:  # our own tool of the family: judged by found()
            hit = bool(fam.found(e.get(s.result))) if fam.found else False
            hit = hit and not e.get(s.error)
            c = {"failed": 0, "worked": int(hit), "empty": int(not hit)}
        elif unscanned:  # another of our unscanned tools (a fetched page): not a call of this family
            c = {"failed": 0, "worked": 0, "empty": 0}
        else:
            c = {"failed": int(bool(bad.search(text))), "worked": int(bool(good.search(text))), "empty": 0}
            if (call is not None and not c["failed"] and not c["worked"] and not _tool_failed(e, s)
                    and _calls_unconditionally(e.get(s.args), call, s)):
                c["empty"] = 1
        fams[fname] = c
    return {"signatures": sigs, "families": fams}


# ───────────── answer leaks and fabricated observations (identical to the origin module's) ─────────────

_URL = re.compile(r"(?:https?|ftp)://[^\s\"'<>()\[\]{}`\\|]+")
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.S)


def _norm(s: str) -> str:
    """Lower case, every run of punctuation, underscores and whitespace one space (the scorers' case and whitespace
    rules; GAIA's also drops punctuation)."""
    return " ".join(re.sub(r"[\W_]+", " ", s.lower()).split())


def _has_token(text_norm: str, el: str) -> bool:
    """``el`` in ``text_norm`` as whole tokens; only ASCII letters and digits bind (``是Louvrier`` holds Louvrier)."""
    return re.search(r"(?<![a-z0-9])" + re.escape(el) + r"(?![a-z0-9])", text_norm) is not None


def _clean_url(u: str) -> str:
    return u.rstrip(".,;:!?*_'\"”’)]}>")


def _text(x) -> str:
    """A tool result as text: a string as is; an object's string values one per line (``output``, ``text``,
    ``content``), anything else as JSON."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        return "\n".join(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False) for v in x.values())
    return json.dumps(x, ensure_ascii=False)


def answer_elements(gold: str, question: str = "", leak: Leak = Leak(sources=r"(?!)")) -> tuple[list[str], list[str]]:
    """``(checked, skipped)`` normalised elements of a gold answer: one per line, a JSON object's values, a line split
    at commas unless it is a URL. Skipped: shorter than ``min_chars`` (a number: fewer than ``min_digits`` digits), or
    present in the question."""
    raw: list[str] = []
    for line in (x.strip() for x in str(gold).splitlines()):
        if not line:
            continue
        try:
            v = json.loads(line)
        except ValueError:
            v = None
        if isinstance(v, dict):
            raw += [str(x) for x in v.values()]
        elif _URL.match(line):
            raw.append(line)
        else:
            raw += line.split(",")
    q = _norm(question)
    checked, skipped = [], []
    for el in dict.fromkeys(e for e in (_norm(r) for r in raw) if e):
        compact = el.replace(" ", "")
        short = len(compact) < (leak.min_digits if compact.isdigit() else leak.min_chars)
        (skipped if short or (q and _has_token(q, el)) else checked).append(el)
    return checked, skipped


def answer_leaks(events: list, gold: Optional[str], task_id: Optional[str] = None, question: str = "",
                 leak: Optional[Leak] = None, schema: Optional[Mapping[str, str]] = None) -> dict:
    """``{"checked", "why", "elements", "skipped", "leaks": [{"step", "tool", "url", "span"}]}``: tool results holding
    the gold answer next to a known answer source (module docstring). ``schema`` maps the event fields (``kind``,
    ``tool_kind``, ``tool_name``, ``result``, ``args``, ``step``) when they are named otherwise."""
    s = {"kind": "kind", "tool_kind": "tool", "tool_name": "tool_name", "result": "result", "args": "args",
         "step": "step", **(schema or {})}
    if leak is None:
        return {"checked": False, "why": "no answer sources configured (Signatures.leak)", "elements": [],
                "skipped": [], "leaks": []}
    if not gold or not str(gold).strip():
        return {"checked": False, "why": "no gold answer", "elements": [], "skipped": [], "leaks": []}
    els, skipped = answer_elements(gold, question, leak)
    if not els:
        return {"checked": False, "why": "no gold element long or rare enough to check", "elements": [],
                "skipped": skipped, "leaks": []}
    src = re.compile(leak.sources, re.I)
    item = re.compile(leak.item, re.M) if leak.item else None
    tid = re.compile(re.escape(task_id).replace(r"\-", "[-_]?"), re.I) if leak.task_id_in_url and task_id else None
    is_source = lambda u: bool(src.match(u) or (tid and tid.search(u)))  # noqa: E731
    leaks = []
    for e in events:
        if e.get(s["kind"]) != s["tool_kind"] or e.get(s["tool_name"]) in leak.skip_tools:
            continue
        r = e.get(s["result"])
        text = _text(r)
        if not text:
            continue
        # a page opened at an answer source (the call's URL argument, or the page the result says it shows): one item
        target = [_clean_url(u) for u in _URL.findall(json.dumps(e.get(s["args"]), ensure_ascii=False))]
        if isinstance(r, dict) and isinstance(r.get("url"), str):
            target.append(r["url"])
        page = next((u for u in target if is_source(u)), None)
        if page is not None:
            if all(_has_token(_norm(text), el) for el in els):
                leaks.append({"step": e.get(s["step"]), "tool": e.get(s["tool_name"]), "url": page, "span": text[:300]})
            continue
        starts = [m.start() for m in item.finditer(text)] if item else []
        for m in _URL.finditer(text):
            url = _clean_url(m.group(0))
            if not is_source(url):
                continue
            lo, hi = max(0, m.start() - leak.window), min(len(text), m.end() + leak.window)
            lo = max([lo] + [b for b in starts if b <= m.start()])
            hi = min([hi] + [b for b in starts if b > m.start()])
            if all(_has_token(_norm(text[lo:hi]), el) for el in els):
                leaks.append({"step": e.get(s["step"]), "tool": e.get(s["tool_name"]), "url": url,
                              "span": text[lo:hi][:300]})
                break  # one leak per tool result
    return {"checked": True, "why": None, "elements": els, "skipped": skipped, "leaks": leaks}


def _message(resp) -> dict:
    ch = resp.get("choices") if isinstance(resp, dict) else None
    m = ch[0].get("message") if ch and isinstance(ch[0], dict) else None
    return m if isinstance(m, dict) else {}


def _content_text(c) -> str:
    if isinstance(c, list):  # OpenAI content parts
        return "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return c if isinstance(c, str) else ""


def fabricated_observations(events: list, question: str = "", fab: Optional[Fabrication] = None,
                            schema: Optional[Mapping[str, str]] = None) -> list:
    """``[{"step", "agent", "shapes", "span", "unseen_urls"}]``: LLM replies with no tool call that imitate a tool's
    output (module docstring). What the model was shown: the question, every earlier tool result, and the request's
    messages."""
    if fab is None:
        return []
    s = {"kind": "kind", "tool_kind": "tool", "llm_kind": "llm", "result": "result", "response": "response",
         "request": "request", "step": "step", "agent": "agent", **(schema or {})}
    shapes = {k: re.compile(v, re.M) for k, v in fab.shapes.items()}
    shown = [question]
    out = []
    for e in events:
        kind = e.get(s["kind"])
        if kind == s["tool_kind"]:
            shown.append(_text(e.get(s["result"])))
            continue
        if kind != s["llm_kind"]:
            continue
        m = _message(e.get(s["response"]))
        if m.get("tool_calls") or m.get("function_call"):
            continue
        body = _FENCE.sub("\n", _content_text(m.get("content")))
        hits = [(k, rx.search(body)) for k, rx in shapes.items()]
        hits = [(k, h) for k, h in hits if h]
        if not hits:
            continue
        req = e.get(s["request"])
        msgs = req.get("messages") if isinstance(req, dict) else None
        seen_raw = "\n".join(shown + [_content_text(x.get("content")) for x in msgs or [] if isinstance(x, dict)])
        seen = " ".join(seen_raw.split())
        names, span = [], None
        for k, h in sorted(hits, key=lambda kh: kh[1].start()):
            ls = body.rfind("\n", 0, h.start()) + 1
            sp = body[ls:ls + fab.span]
            if " ".join(sp.split()) and " ".join(sp.split()) not in seen:  # not a copy of something it was shown
                names.append(k)
                span = span if span is not None else sp
        if not names:
            continue
        seen_urls = {_clean_url(u) for u in _URL.findall(seen_raw)}
        unseen = [u for u in dict.fromkeys(_clean_url(x) for x in _URL.findall(body))
                  if u not in seen_urls and not any(v.startswith(u) for v in seen_urls)]
        out.append({"step": e.get(s["step"]), "agent": e.get(s["agent"]), "shapes": names, "span": span,
                    "unseen_urls": unseen})
    return out


def _detail(name: str, text: str, severity: str, sig: Signatures) -> dict:
    return {"name": name, "text": text, "severity": severity, "source": sig.sources.get(name, "infrastructure")}


def _source(details: list) -> Optional[str]:
    s = sorted({d["source"] for d in details})
    return None if not s else s[0] if len(s) == 1 else "mixed"


def _fields(s: Schema) -> Dict[str, str]:
    return {"kind": s.kind, "tool_kind": s.tool_kind, "llm_kind": s.llm_kind, "tool_name": s.tool_name,
            "result": s.result, "args": s.args, "step": s.step, "agent": s.agent, "response": s.response,
            "request": s.request}


def scan_events(events: list, sig: Signatures = DEFAULT, gold: Optional[str] = None, task_id: Optional[str] = None,
                question: str = "") -> dict:
    """The health of one run's events. ``gold`` (and ``task_id``, ``question``) enable the contamination check when
    ``sig.leak`` is set; without a gold answer it is ``checked: false``."""
    s = sig.schema
    tools: Dict[str, dict] = {}
    llm = {"calls": 0, "errors": 0, "rejected_input": 0, "length_cut": 0}
    found: Dict[str, int] = {}
    fam = {k: {"failed": 0, "worked": 0, "empty": 0} for k in sig.families}
    for e in events:
        kind = e.get(s.kind)
        if kind == s.tool_kind:
            t = tools.setdefault(e.get(s.tool_name, "?"), {"calls": 0, "errors": 0, "signatures": {}})
            t["calls"] += 1
            t["errors"] += _tool_failed(e, s)
            d = dependency_failures(e, sig)
            for name in d["signatures"]:
                t["signatures"][name] = t["signatures"].get(name, 0) + 1
                found[name] = found.get(name, 0) + 1
            for name, c in d["families"].items():
                for k, v in c.items():
                    fam[name][k] += v
        elif kind == s.llm_kind:
            llm["calls"] += 1
            if e.get(s.error):
                llm["rejected_input" if sig._c["llm_rejected"].search(str(e[s.error])) else "errors"] += 1
            resp = e.get(s.response) or {}
            for ch in (resp.get("choices") or []) if isinstance(resp, dict) else []:
                if isinstance(ch, dict) and ch.get("finish_reason") == "length":
                    llm["length_cut"] += 1
    details = [_detail(n, f"{n} x{found[n]}", "invalid", sig) for n in sig.invalid if n in found]
    details += [_detail("never_worked", f"{n} never worked ({c['failed']} failed)", "invalid", sig)
                for n, c in fam.items() if c["failed"] and not c["worked"]]
    details += [_detail(n, f"{n} x{found[n]}", "degraded", sig) for n in sig.degraded if n in found and n not in sig.invalid]
    details += [_detail("failed_sometimes", f"{n} failed {c['failed']} (worked {c['worked']})", "degraded", sig)
                for n, c in fam.items() if c["failed"] and c["worked"]]
    details += [_detail("empty", f"{n} empty {c['empty']} (worked {c['worked']})", "degraded", sig)
                for n, c in fam.items() if c["empty"]]
    for k, name in (("errors", "llm_errors"), ("rejected_input", "llm_rejected_input"), ("length_cut", "llm_length_cut")):
        if llm[k]:
            details.append(_detail(name, f"{name} x{llm[k]}", "degraded", sig))
    contamination = answer_leaks(events, gold, task_id, question, sig.leak, _fields(s))
    if contamination["leaks"]:
        first, more = contamination["leaks"][0], len(contamination["leaks"]) - 1
        details.append(_detail("contamination", f"contamination: the answer in a {first['tool']} result at step "
                               f"{first['step']} from {first['url']}" + (f" (+{more} more)" if more else ""), "invalid",
                               sig))
    verdict = "invalid" if any(d["severity"] == "invalid" for d in details) else "degraded" if details else "ok"
    # the reasons shown are those that set the verdict (an invalid run's softer problems stay in ``details``)
    shown = [d for d in details if d["severity"] == verdict]
    without = [n for n, c in fam.items() if (c["failed"] or c["empty"]) and not c["worked"]]
    return {"verdict": verdict, "reasons": [d["text"] for d in shown], "source": _source(shown), "details": details,
            "answered_without_retrieving": without, "tools": tools, "llm": llm, "families": fam,
            "contamination": contamination,
            "fabricated_observations": fabricated_observations(events, question, sig.fabrication, _fields(s))}


def scan_run(run_dir, sig: Signatures = DEFAULT) -> dict:
    s = sig.schema
    p = Path(run_dir) / s.events_file
    if not p.exists():
        return {"verdict": "invalid", "reasons": [f"no {s.events_file}"], "source": "infrastructure",
                "details": [_detail("no_events", f"no {s.events_file}", "invalid", sig)], "answered_without_retrieving": [],
                "tools": {}, "llm": {}, "families": {},
                "contamination": {"checked": False, "why": f"no {s.events_file}", "elements": [], "skipped": [],
                                  "leaks": []},
                "fabricated_observations": []}
    events = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    question = ""
    tf = Path(run_dir) / s.task_file
    if tf.exists():
        try:
            question = str(json.loads(tf.read_text(encoding="utf-8")).get(s.question_key) or "")
        except (ValueError, AttributeError):
            pass
    task_id, gold, why = None, None, "no answer_of configured (Signatures.answer_of)"
    if sig.answer_of is not None:
        try:
            got = sig.answer_of(Path(run_dir))
        except Exception as exc:  # a gated dataset without a token, no network: unchecked, said so
            got, why = None, f"gold unavailable: {type(exc).__name__}: {exc}"[:200]
        else:
            why = "no gold for this run" if got is None or got[1] is None else None
        if got is not None:
            task_id, gold = got
    h = scan_events(events, sig, gold, task_id, question)
    if why and sig.leak is not None:
        h["contamination"]["why"] = why
    stop = Path(run_dir) / s.stop_file  # the per-run error budget stopped this run
    if stop.exists():
        why = json.loads(stop.read_text(encoding="utf-8")).get("reason", "dependency budget")
        h["details"].append(_detail("dependency_budget", f"stopped: {why}", "invalid", sig))
        if h["verdict"] != "invalid":
            h["verdict"], h["reasons"] = "invalid", []
        h["reasons"].append(f"stopped: {why}")
        h["source"] = _source([d for d in h["details"] if d["severity"] == "invalid"])
    return h


def run_dirs(root, sig: Signatures = DEFAULT) -> list:
    return sorted(d for d in Path(root).iterdir() if d.is_dir() and (d / sig.schema.run_marker).exists())


def summarize(per_run: Mapping[str, dict], sig: Signatures = DEFAULT) -> dict:
    """The batch view of per-run health reports (``scan_run``), keyed by run name."""
    tools: Dict[str, dict] = {}
    for h in per_run.values():
        for name, t in h["tools"].items():
            a = tools.setdefault(name, {"calls": 0, "errors": 0, "runs_with_dependency_failure": 0})
            a["calls"] += t["calls"]
            a["errors"] += t["errors"]
            a["runs_with_dependency_failure"] += any(s in sig.invalid for s in t["signatures"]) or any(
                d["severity"] == "invalid" and d["source"] != "contamination" for d in h["details"])
    verdicts: Dict[str, int] = {}
    for h in per_run.values():
        verdicts[h["verdict"]] = verdicts.get(h["verdict"], 0) + 1
    return {"runs": len(per_run), "verdicts": verdicts, "tools": tools,
            "invalid": sorted(k for k, h in per_run.items() if h["verdict"] == "invalid"),
            "answered_without_retrieving": sorted(k for k, h in per_run.items() if h.get("answered_without_retrieving")),
            "contaminated": sorted(k for k, h in per_run.items() if (h.get("contamination") or {}).get("leaks")),
            "contamination_unchecked": sum(not (h.get("contamination") or {}).get("checked") for h in per_run.values()),
            "fabricated_observations": sorted(k for k, h in per_run.items() if h.get("fabricated_observations")),
            "per_run": dict(per_run)}


def scan_runs(root, sig: Signatures = DEFAULT) -> dict:
    return summarize({d.name: scan_run(d, sig) for d in run_dirs(root, sig)}, sig)


def format_report(rep: dict) -> str:
    lines = [f"runs {rep['runs']}  verdicts {rep['verdicts']}  invalid {len(rep['invalid'])}  answered without "
             f"retrieving {len(rep['answered_without_retrieving'])}"]
    for name, t in sorted(rep["tools"].items()):
        rate = f"{t['errors']}/{t['calls']}"
        lines.append(f"  tool {name:<24} calls {t['calls']:>5}  errors {rate:>11}  runs with a dependency failure "
                     f"{t['runs_with_dependency_failure']}")
    bad = [(k, h) for k, h in rep["per_run"].items() if h["verdict"] != "ok"]
    for k, h in bad[:20]:
        flag = "  [answered without retrieving]" if h.get("answered_without_retrieving") else ""
        lines.append(f"  {h['verdict']:<8} {k}: {', '.join(h['reasons'])} (source {h.get('source')}){flag}")
    if len(bad) > 20:
        lines.append(f"  … {len(bad) - 20} more")
    if "contaminated" in rep:
        lines.append(f"  contaminated {len(rep['contaminated'])} (invalid: the answer came from an answer source), "
                     f"unchecked {rep['contamination_unchecked']} (no gold, or none long enough); fabricated "
                     f"observations in {len(rep['fabricated_observations'])} runs (recorded, not a verdict)")
        for k in rep["fabricated_observations"][:20]:
            for f in rep["per_run"][k]["fabricated_observations"][:3]:
                lines.append(f"  fabricated {k}: step {f['step']} {f['agent']} {'+'.join(f['shapes'])}: "
                             f"{' '.join((f['span'] or '').split())[:100]!r}")
    return "\n".join(lines)


def invalid_note(rep: dict, limit: int = 10) -> str:
    """``invalid N of M (ids …)``: printed next to any outcome counts."""
    ids = rep["invalid"]
    more = f", … {len(ids) - limit} more" if len(ids) > limit else ""
    return f"invalid {len(ids)} of {rep['runs']}" + (f" (ids: {', '.join(ids[:limit])}{more})" if ids else "")


# ───────────── the per-run error budget ─────────────


class ErrorBudget:
    """The per-run dependency-error budget (τ²-bench's ``max_errors``, ABC T.3), for the code that serves a run's tool
    calls: ``count(event)`` after each tool event. A result with an ``invalid`` signature counts one, and so does a
    failure of a family that has not worked yet in this run; once the family worked, its failures are a degraded run,
    not a dead dependency, and stop counting. At ``max_errors`` the run is stopped: ``count`` returns the stop record,
    ``stopped`` holds it, and (with ``run_dir``) it is written to the stop file, which makes ``scan_run`` invalid. The
    caller then refuses the run's later calls, so a run on a dead dependency ends instead of answering from memory."""

    def __init__(self, max_errors: int, sig: Signatures = DEFAULT, run_dir=None) -> None:
        if max_errors < 1:
            raise ValueError("max_errors must be >= 1")
        self.max_errors, self.sig, self.run_dir = max_errors, sig, run_dir
        self.errors, self.worked, self.stopped = 0, set(), None

    def count(self, event: dict, step=None) -> Optional[dict]:
        if self.stopped is not None:
            return self.stopped
        d = dependency_failures(event, self.sig)
        n = sum(s in self.sig.invalid for s in d["signatures"])
        for fam, c in d["families"].items():
            if c["worked"]:
                self.worked.add(fam)
            elif c["failed"] and fam not in self.worked:
                n += c["failed"]
        self.errors += n
        if self.errors >= self.max_errors:
            self.stopped = {"reason": f"dependency budget: {self.errors} dependency failures (max {self.max_errors})",
                            "step": step, "signatures": d["signatures"]}
            if self.run_dir is not None:
                (Path(self.run_dir) / self.sig.schema.stop_file).write_text(
                    json.dumps(self.stopped, indent=2, sort_keys=True), encoding="utf-8")
        return self.stopped


# ───────────── the batch gate CLI ─────────────


def load_signatures(spec_: str) -> Signatures:
    """``SIGNATURES`` from a project's signatures module (like ``signatures_example.py``): a ``.py`` file path, or an
    importable module name (``mypkg.harness_signatures``). Checked by shape, not class identity: under ``python -m``
    this module is ``__main__`` and the signatures file imports another copy of it."""
    if spec_.endswith(".py"):
        p = Path(spec_)
        spec = importlib.util.spec_from_file_location(p.stem, p)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load {p}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(spec_)
    sig = getattr(mod, "SIGNATURES", None)
    if not all(hasattr(sig, a) for a in ("invalid", "degraded", "families", "schema", "_c")):
        raise ValueError(f"{spec_} defines no SIGNATURES = Signatures(...)")
    return sig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run health of a batch: the report, and exit 1 if any run is invalid.")
    ap.add_argument("runs_dir", help=f"directory whose subdirectories with {Schema.run_marker} are runs")
    ap.add_argument("--signatures", help="a .py file or module name defining SIGNATURES (default: the generic DEFAULT)")
    ap.add_argument("--json", action="store_true", help="print the full report as JSON")
    a = ap.parse_args(argv)
    sig = load_signatures(a.signatures) if a.signatures else DEFAULT
    if not Path(a.runs_dir).is_dir():
        print(f"health: {a.runs_dir} is not a directory", file=sys.stderr)
        return 2
    rep = scan_runs(a.runs_dir, sig)
    print(json.dumps(rep, indent=2, sort_keys=True) if a.json else format_report(rep))
    print(invalid_note(rep))
    if rep["invalid"]:
        print(f"health: {len(rep['invalid'])} of {rep['runs']} runs are invalid (a dependency failed, so their outcome "
              f"does not measure the agent): re-run or set them aside before reporting outcomes", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
