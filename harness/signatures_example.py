# Origin: online-auditing-prevention src/mas_env/health.py + keys.py @ 8276265, 2026-10-18: that project's own signatures,
# kept here as the worked example of a project signatures file. Copy it into your project and replace the entries.
"""Example project signatures: the generic ``DEFAULT`` plus one project's search stack.

The project (an environment that runs multi-agent frameworks on a web-search benchmark) had three search paths:

1. A paper's unmodified code that calls ``perform_web_search(...)`` against Serper (``google.serper.dev``) inside a
   code-execution tool and prints ``Search Result 1: …``. Serper answers a dead key, an empty query and "Query pattern
   not allowed for free accounts" alike with an HTTP 400 hidden in a traceback, so single failures are unattributed and
   the family is judged per run (``Family``).
2. A browser search (Magentic-One's WebSurfer, its own tool also named ``web_search``): DuckDuckGo's bot page
   (``static-pages/home-error``, "bots use DuckDuckGo too", a 202/403) fails; a page left on a results URL worked.
3. The project's own gateway tools ``web_search`` (Serper JSON in ``result.raw``) and ``fetch_page``: their content is
   the web's (a page about credits is not our dependency), so they are never scanned for signatures; our
   ``web_search`` is judged by ``found`` (an organic hit, answer box or knowledge graph). A framework's tool that has
   the same name is recorded with mode ``live`` or ``reexecuted``, and is scanned.

Two checks read the agents' own work rather than the dependencies (added 2026-10-18 from the same project):

4. **Contamination** (``LEAK``): GAIA, AssistantBench, Who&When and TraceElephant answers and other agents' run logs
   are published as Hugging Face datasets and spaces and as files in GitHub/GitLab repositories named after the
   benchmark (seen: a GAIA results file of another agent on GitHub, ``evaluated.jsonl`` logs on Hugging Face). A
   search result item from such a URL that holds the gold answer makes the run invalid. Items start at
   ``Search Result N:`` (the search print), a printed Serper ``{'title': …}`` or a ``Title:`` reprint. The nested
   chat's summary (``seek_experts_help``) is model text, not searched. On the project's 140 GAIA/AssistantBench runs
   these rules flagged 6, each read by hand; a window of 100 characters instead of 500 lost 4 of them, no item
   boundaries added 2 false ones, and numbers needed 2 digits (one real leak was "90").
5. **Fabricated observations** (``FABRICATION``): the shapes the project's models are shown as tool output (the search
   print, AG2's ``exitcode: 0 (execution succeeded)``, Magentic-One's WebSurfer pages). On 1709 recorded runs they
   matched one reply, a real fabrication (a WebSurfer reply with no tool call that made up a DuckDuckGo page).

``answer_of`` reads the gold from a JSON-lines table outside the run directory (``HARNESS_GOLD_FILE``; the origin
project uses its benchmark loaders), never from a file the agent could read.

Use it: ``python3 -m harness.lib.health <runs_dir> --signatures harness/lib/signatures_example.py`` (or the module
name), or in code ``health.scan_runs(root, SIGNATURES)``; the key pool with ``keys.pick("SERPER_API_KEY", 100,
balance=serper_balance)``.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if __package__:  # imported as part of a package (the kit's harness.lib, or <project>/src/<pkg>/harness/)
    from .health import DEFAULT, DEFAULT_API_HOSTS, Fabrication, Family, Leak, api_auth_pattern
    from .keys import json_balance
else:  # loaded by path (health.py --signatures FILE): health.py and keys.py sit beside this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from health import DEFAULT, DEFAULT_API_HOSTS, Fabrication, Family, Leak, api_auth_pattern  # type: ignore[no-redef]
    from keys import json_balance  # type: ignore[no-redef]


def serper_found(result) -> bool:
    """Our gateway's search returned at least one hit (Serper's JSON under ``result.raw``)."""
    raw = result.get("raw") if isinstance(result, dict) else None
    return isinstance(raw, dict) and bool(raw.get("organic") or raw.get("answerBox") or raw.get("knowledgeGraph"))


LEAK = Leak(
    sources=r"(?:https?://)?(?:www\.)?(?:huggingface\.co/(?:datasets|spaces)/"
            r"|(?:github\.com|raw\.githubusercontent\.com|gist\.github\.com|gitlab\.com)/\S*"
            r"(?:gaia|assistantbench|assistant_bench|who_and_when|whowhen|traceelephant))",
    item=r"^\s*(?:Search Result \d+:|Result \d+:|Title:)|\{\s*['\"]title['\"]\s*:",
    skip_tools=("seek_experts_help",),
)
FABRICATION = Fabrication(shapes={
    "search_result": r"^[ \t]*Search Result \d+:",
    "code_output": r"^[ \t]*exitcode: -?\d+ \(execution (?:succeeded|failed)\)",
    "browser_typed": r"^[ \t]*I typed '.+' into the browser (?:search|address) bar",
    "browser_page": r"^[ \t]*The web browser is open to the page",
    "browser_viewport": r"^[ \t]*(?:The viewport shows \d+% of the webpage|The following text is visible in the viewport)",
    "browser_scroll": r"^[ \t]*I scrolled (?:up|down) one page",
    "browser_click": r"^[ \t]*I clicked '",
})


def answer_of(run_dir: Path):
    """``(task_id, gold)``: the run's task id from its manifest (``benchmark.task_id``), its gold from the JSON-lines
    table ``$HARNESS_GOLD_FILE`` (``{"task_id": …, "gold": …}`` per line); ``None`` when either is missing."""
    table = os.environ.get("HARNESS_GOLD_FILE")
    try:
        task_id = (json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")).get("benchmark") or {}).get("task_id")
    except (OSError, ValueError, AttributeError):
        return None
    if not table or not task_id:
        return None
    rows = [json.loads(line) for line in Path(table).read_text(encoding="utf-8").splitlines() if line.strip()]
    return task_id, {r["task_id"]: r["gold"] for r in rows}.get(task_id)


SIGNATURES = DEFAULT.extend(
    invalid={
        # 401/403 from the search and browser hosts too, besides the model providers
        "api_auth": api_auth_pattern(DEFAULT_API_HOSTS + ("serper.dev", "duckduckgo", "bing.microsoft")),
    },
    degraded={
        "rate_limited": DEFAULT.degraded["rate_limited"] + "|RatelimitException",  # duckduckgo_search's exception
    },
    families={
        "web_search": Family(
            fail=r"Client Error: [^\n\"]*for url: https?://google\.serper\.dev|duckduckgo[^\n\"]*(Ratelimit|(?<![\w=+%])(202|403)\b)"
                 r"|duckduckgo\.com/static-pages/home-error|bots use DuckDuckGo too",
            ok=r"Search Result \d+:|\"organic\"|\"link\": \"http"
               r"|\"url\": \"https://(duckduckgo\.com/\?q=|www\.bing\.com/search\?q=)",
            call=r"perform_web_search\s*\(",
            tool="web_search",
            found=serper_found,
        ),
    },
    unscanned_tools=("web_search", "fetch_page"),  # the gateway's own web tools
    scanned_modes=("live", "reexecuted"),          # a framework's own tool reported under the same name
    leak=LEAK,
    fabrication=FABRICATION,
    answer_of=answer_of,
)

# The key pool's balance probe for Serper: GET /account -> {"balance": N}.
serper_balance = json_balance("https://google.serper.dev/account", lambda key: {"X-API-KEY": key}, "balance")
