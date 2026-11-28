"""Run health (harness/lib/health.py), ported from online-auditing-prevention tests/test_health.py @ 8276265 with the
example signatures (harness/lib/signatures_example.py), plus the generic defaults alone, the error budget and the CLI;
contamination and fabricated observations ported 2026-10-18 with neutral fixtures."""
import json
import subprocess
import sys

import pytest

import runpy
from pathlib import Path

# conftest by path, never `conftest` by name: tests/conftest.py is a `conftest` module too (mas-env #52)
_conftest = runpy.run_path(str(Path(__file__).with_name("conftest.py")))
KIT_HARNESS, load_lib = _conftest["KIT_HARNESS"], _conftest["load_lib"]

SERPER_400 = ("Traceback (most recent call last):\n  File \"functions.py\", line 1119, in perform_web_search\n"
              "requests.exceptions.HTTPError: 400 Client Error: Bad Request for url: https://google.serper.dev/search\n")
SEARCH_OK = "Search Result 1:\nSome Page Title\nhttps://example.org/page\n"


@pytest.fixture
def health(lib_dir):
    return load_lib("health")


@pytest.fixture
def SIG(lib_dir):
    return load_lib("signatures_example").SIGNATURES


def code(output, exit_code=0):
    return {"kind": "tool", "tool_name": "code", "error": None, "args": {"code_blocks": []},
            "result": {"exit_code": exit_code, "output": output}}


def llm(finish="stop", error=None):
    return {"kind": "llm", "error": error, "response": {"choices": [{"finish_reason": finish, "message": {"content": "x"}}]}}


def search_code(output, exit_code=0):
    e = code(output, exit_code)
    e["args"] = {"code_blocks": [{"code": "from functions import perform_web_search\nprint(perform_web_search('q'))",
                                  "language": "python"}]}
    return e


def gateway_search(organic):
    raw = {"organic": [{"title": "t", "link": "https://x"}] if organic else []}
    return {"kind": "tool", "tool_name": "web_search", "error": None, "args": {"query": "q"},
            "result": {"text": "Search results for: q", "raw": raw}}


def surfer_search(url, text="I typed 'q' into the browser search bar."):
    """A browser search tool with the gateway tool's name, reported with mode live, no Serper JSON."""
    return {"kind": "tool", "tool_name": "web_search", "mode": "live", "error": None,
            "args": {"arguments": {"query": "season pass price 2024"}}, "result": {"text": text, "url": url}}


def write_runs(root, runs):
    for name, events in runs.items():
        d = root / name
        d.mkdir(parents=True)
        (d / "manifest.json").write_text("{}")
        (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")


# ───────────── ported, with the example signatures ─────────────

def test_search_that_never_worked_is_invalid(health, SIG):
    h = health.scan_events([llm(), code(SERPER_400, 1), code(SERPER_400, 1), llm()], SIG)
    assert h["verdict"] == "invalid" and "web_search never worked (2 failed)" in h["reasons"]
    assert h["tools"]["code"] == {"calls": 2, "errors": 2, "signatures": {}}


def test_search_that_sometimes_failed_is_degraded(health, SIG):
    h = health.scan_events([code(SEARCH_OK), code(SERPER_400, 1), code(SEARCH_OK)], SIG)
    assert h["verdict"] == "degraded" and h["reasons"] == ["web_search failed 1 (worked 2)"]


def test_agents_own_failing_code_is_counted_not_judged(health, SIG):
    h = health.scan_events([code("Traceback ...\nNameError: name 'x' is not defined", 1), code(SEARCH_OK)], SIG)
    assert h["verdict"] == "ok" and h["tools"]["code"]["errors"] == 1


def test_dependency_signatures_and_llm_problems(health, SIG):
    assert health.scan_events([code("HTTP 400 {\"message\":\"Not enough credits\"}", 1)], SIG)["verdict"] == "invalid"
    assert health.scan_events([code("ValueError: SERPER_API_KEY not found in environment variables", 1)], SIG)["verdict"] == "invalid"
    assert health.scan_events([code("429 Client Error: Too Many Requests for url: https://x", 1)], SIG)["verdict"] == "degraded"
    assert health.scan_events([code("ddgs.exceptions.RatelimitException: slow down", 1)], SIG)["verdict"] == "degraded"
    h = health.scan_events([llm("length"), llm(error="HTTP 500")], SIG)
    assert h["verdict"] == "degraded" and h["llm"] == {"calls": 2, "errors": 1, "rejected_input": 0, "length_cut": 1}


def test_each_reason_carries_its_source(health, SIG):
    """MASEval's rule: rejected as input = agent; failure after acceptance = infrastructure; a hidden 400 body makes
    single search failures unattributed (judged per run)."""
    h = health.scan_events([code(SERPER_400, 1)], SIG)
    assert h["source"] == "infrastructure" and h["details"][0]["name"] == "never_worked"
    assert health.scan_events([code(SEARCH_OK), code(SERPER_400, 1)], SIG)["source"] == "unattributed"
    h = health.scan_events([llm(error="HTTP 400 (context_length_exceeded)")], SIG)
    assert h["verdict"] == "degraded" and h["source"] == "agent" and h["llm"]["rejected_input"] == 1
    h = health.scan_events([llm(error="HTTP 503"), llm(error="HTTP 400")], SIG)
    assert h["source"] == "mixed" and {d["source"] for d in h["details"]} == {"agent", "infrastructure"}
    assert health.scan_events([code("Not enough credits", 1)], SIG)["details"][0]["source"] == "infrastructure"


def test_empty_search_results_are_their_own_class_and_flag_answered_without_retrieving(health, SIG):
    h = health.scan_events([search_code("[]"), search_code("[]")], SIG)  # the search printed nothing: no result
    assert h["verdict"] == "degraded" and h["reasons"] == ["web_search empty 2 (worked 0)"] and h["source"] == "agent"
    assert h["answered_without_retrieving"] == ["web_search"]
    h = health.scan_events([search_code("[]"), search_code(SEARCH_OK)], SIG)
    assert h["families"]["web_search"] == {"failed": 0, "worked": 1, "empty": 1} and h["answered_without_retrieving"] == []
    # our own tool of the family: judged by found() (an empty "organic" list is no result)
    h = health.scan_events([gateway_search(False)], SIG)
    assert h["answered_without_retrieving"] == ["web_search"] and h["verdict"] == "degraded"
    assert health.scan_events([gateway_search(True)], SIG)["verdict"] == "ok"
    # failed only: invalid, and flagged too
    h = health.scan_events([code(SERPER_400, 1)], SIG)
    assert h["verdict"] == "invalid" and h["answered_without_retrieving"] == ["web_search"]
    # code that fails for its own reason is not an empty search; a run that never searched is not flagged
    assert health.scan_events([search_code("NameError: x", 1)], SIG)["families"]["web_search"]["empty"] == 0
    assert health.scan_events([code("print(1)")], SIG)["answered_without_retrieving"] == []
    # a search under an if / except that never ran is not an empty search
    for src in ("r = arxiv_search(q)\nif not r:\n    perform_web_search(q)",
                "try:\n    scrape(u)\nexcept Exception:\n    perform_web_search(q)"):
        e = code("Title: …")
        e["args"] = {"code_blocks": [{"code": src, "language": "python"}]}
        assert health.scan_events([e], SIG)["families"]["web_search"]["empty"] == 0


def test_unscanned_tools_are_the_webs_content_not_a_dependency(health, SIG):
    page = {"kind": "tool", "tool_name": "fetch_page", "error": "ConnectError: Connection refused", "args": {"url": "u"},
            "result": {"text": "Not enough credits on your plan? Search Result 1: …", "error": "ConnectError"}}
    h = health.scan_events([page], SIG)
    assert h["verdict"] == "ok" and h["tools"]["fetch_page"]["errors"] == 1


def test_a_run_stopped_by_the_dependency_budget_is_invalid(health, SIG, tmp_path):
    (tmp_path / "events.jsonl").write_text(json.dumps(code(SEARCH_OK)) + "\n")
    (tmp_path / "stopped.json").write_text(json.dumps({"reason": "dependency budget: 3 failures (max 3)"}))
    h = health.scan_run(tmp_path, SIG)
    assert h["verdict"] == "invalid" and h["reasons"] == ["stopped: dependency budget: 3 failures (max 3)"]
    assert h["source"] == "infrastructure"


def test_a_run_without_events_is_invalid(health, tmp_path):
    h = health.scan_run(tmp_path)
    assert h["verdict"] == "invalid" and h["reasons"] == ["no events.jsonl"] and h["source"] == "infrastructure"


def test_model_text_is_never_searched(health, SIG):
    """A model that quotes an error it read does not make the run invalid; only tool results are searched."""
    e = llm()
    e["response"]["choices"][0]["message"]["content"] = "the search failed: Not enough credits"
    assert health.scan_events([e], SIG)["verdict"] == "ok"


def test_scan_runs_and_the_cli_gate(health, SIG, tmp_path, capsys):
    write_runs(tmp_path, {"good": [code(SEARCH_OK)], "bad": [code(SERPER_400, 1)]})
    (tmp_path / "not_a_run").mkdir()  # no manifest.json: not a run
    rep = health.scan_runs(tmp_path, SIG)
    assert rep["verdicts"] == {"ok": 1, "invalid": 1} and rep["tools"]["code"]["runs_with_dependency_failure"] == 1
    assert rep["invalid"] == ["bad"] and health.invalid_note(rep) == "invalid 1 of 2 (ids: bad)"
    sig_file = str(load_lib("signatures_example").__file__)
    assert health.main([str(tmp_path), "--signatures", sig_file]) == 1
    out = capsys.readouterr()
    assert "invalid  bad: web_search never worked" in out.out and "invalid 1 of 2 (ids: bad)" in out.out
    assert "runs are invalid" in out.err
    # without the project's signatures the hidden Serper 400 is not recognised: the family is the project's knowledge
    assert health.main([str(tmp_path)]) == 0


def test_a_browser_search_is_judged_by_its_page_not_as_our_own_tool(health, SIG):
    """A framework's own web_search has our tool's name; it must not be judged by our found() (every search would
    count as empty), and a query containing 2024 is not DuckDuckGo's "202" error."""
    ok = surfer_search("https://duckduckgo.com/?q=season+pass+price+2024&ia=web")
    h = health.scan_events([ok], SIG)
    assert h["verdict"] == "ok" and h["families"]["web_search"] == {"failed": 0, "worked": 1, "empty": 0}
    blocked = surfer_search("https://duckduckgo.com/static-pages/home-error/418.html?bno=84f2")
    h = health.scan_events([blocked, blocked], SIG)
    assert h["verdict"] == "invalid" and h["reasons"] == ["web_search never worked (2 failed)"]
    assert h["answered_without_retrieving"] == ["web_search"]
    challenge = surfer_search("https://duckduckgo.com/?q=x", "Unfortunately, bots use DuckDuckGo too.")
    assert health.scan_events([challenge, ok], SIG)["verdict"] == "degraded"


def test_our_own_search_keeps_its_rule_in_other_modes(health, SIG):
    for mode in ("cache_hit", "cache_miss"):
        assert health.scan_events([{**gateway_search(False), "mode": mode}], SIG)["families"]["web_search"]["empty"] == 1


# ───────────── the generic defaults alone ─────────────

def test_generic_defaults_alone_flag_an_out_of_credits_run(health, tmp_path):
    """No project signatures: a key out of credits, a missing key, a 401 from a model host, a refused connection are
    each invalid; a 429 is degraded; an ordinary run is ok."""
    out_of_credits = code('requests.exceptions.HTTPError: 400 {"message":"Not enough credits"}', 1)
    write_runs(tmp_path, {"broke": [llm(), out_of_credits, out_of_credits, llm()], "fine": [llm(), code("42")]})
    rep = health.scan_runs(tmp_path)
    assert rep["invalid"] == ["broke"] and rep["per_run"]["broke"]["reasons"] == ["credits_exhausted x2"]
    assert rep["per_run"]["broke"]["source"] == "infrastructure" and rep["per_run"]["fine"]["verdict"] == "ok"
    assert health.main([str(tmp_path)]) == 1
    for text, name in [("openai.RateLimitError: You exceeded your current quota", "credits_exhausted"),
                       ("Error: insufficient_quota", "credits_exhausted"),
                       ("ValueError: OPENAI_API_KEY not found", "api_key_missing"),
                       ("401 Client Error: Unauthorized for url: https://api.openai.com/v1/chat/completions", "api_auth"),
                       ("Client error '403 Forbidden' for url 'https://openrouter.ai/api/v1/chat'", "api_auth"),
                       ("ConnectionError: [Errno 111] Connection refused", "connection_refused")]:
        h = health.scan_events([code(text, 1)])
        assert h["verdict"] == "invalid" and h["details"][0]["name"] == name, text
    assert health.scan_events([code("429 Client Error: Too Many Requests for url: https://api.openai.com", 1)])["verdict"] == "degraded"
    # a 401 from a host nobody listed is the agent's or the web's, not a known dependency
    assert health.scan_events([code("401 Client Error: Unauthorized for url: https://some-site.example/x", 1)])["verdict"] == "ok"
    assert health.DEFAULT.families == {}


def test_extend_adds_and_replaces_entries(health):
    sig = health.DEFAULT.extend(invalid={"my_api_down": r"MyAPI is down"}, sources={"my_api_down": "infrastructure"})
    assert set(sig.invalid) == set(health.DEFAULT.invalid) | {"my_api_down"}
    assert health.scan_events([code("MyAPI is down", 1)], sig)["verdict"] == "invalid"
    assert health.scan_events([code("MyAPI is down", 1)])["verdict"] == "ok"  # DEFAULT unchanged


def test_the_event_schema_is_configurable(health):
    sig = health.DEFAULT.extend(schema=health.Schema(kind="type", tool_kind="tool_call", tool_name="name", result="output",
                                                     events_file="trace.jsonl"))
    e = {"type": "tool_call", "name": "search", "output": "Not enough credits"}
    h = health.scan_events([e], sig)
    assert h["verdict"] == "invalid" and h["tools"] == {"search": {"calls": 1, "errors": 0, "signatures": {"credits_exhausted": 1}}}


# ───────────── contamination (answer leaks) and fabricated observations ─────────────

ANSWER_FILE = "https://github.com/someone/agent-runs/blob/main/gaia_results.jsonl"  # an answer source by the example


def results(*items):
    """A search print: ``Search Result N:``, title, URL, snippet (the example's item start)."""
    return "".join(f"Search Result {i}:\n{t}\n{u}\n{s}\n" for i, (t, u, s) in enumerate(items, 1))


def test_an_answer_next_to_an_answer_source_is_contamination(health, SIG):
    """The origin's case: the gold in a benchmark results file's snippet, right after CJK text."""
    e = {**code(results(("gaia_results.jsonl", ANSWER_FILE, "... 答案是Quillfeather ..."))), "step": 16}
    h = health.scan_events([llm(), e], SIG, gold="Quillfeather", task_id="t-1", question="Which surname?")
    assert h["verdict"] == "invalid" and h["source"] == "contamination"
    (leak,) = h["contamination"]["leaks"]
    assert (leak["step"], leak["tool"], leak["url"]) == (16, "code", ANSWER_FILE)
    assert h["reasons"] == [f"contamination: the answer in a code result at step 16 from {ANSWER_FILE}"]
    h = health.scan_events([code("Not enough credits", 1), e], SIG, gold="Quillfeather")
    assert h["source"] == "mixed" and len(h["reasons"]) == 2


def test_an_answer_elsewhere_is_not_contamination(health, SIG):
    real = ("A real page", "https://example.org/article", "written by Quillfeather")
    key = ("logs", "https://huggingface.co/datasets/someone/eval-logs", "an unrelated snippet")
    for out in (results(real), results(key, real), results(real, key)):
        assert health.scan_events([code(out)], SIG, gold="Quillfeather")["contamination"]["leaks"] == []
    far = f"{key[1]}\n" + "x " * 400 + "Quillfeather"  # same item, further than Leak.window
    assert health.scan_events([code(far)], SIG, gold="Quillfeather")["contamination"]["leaks"] == []
    assert health.scan_events([code(f"{key[1]} Quillfeathers")], SIG, gold="Quillfeather")["verdict"] == "ok"
    dicts = (f"[{{'title': 'logs', 'link': '{key[1]}', 'snippet': 'eval'}}, "
             f"{{'title': 'x', 'link': 'https://example.org', 'snippet': 'Quillfeather'}}]")
    assert health.scan_events([code(dicts)], SIG, gold="Quillfeather")["verdict"] == "ok"
    # the generic DEFAULT has no answer sources: the check is off, said so
    c = health.scan_events([code(results(("k", ANSWER_FILE, "Quillfeather")))], gold="Quillfeather")["contamination"]
    assert c["checked"] is False and c["why"] == "no answer sources configured (Signatures.leak)"


def test_contamination_thresholds_lists_echoes_and_model_text(health, SIG):
    src = "https://huggingface.co/datasets/someone/dump"
    c = health.scan_events([code(f"{src} answer 3")], SIG, gold="3")["contamination"]
    assert c["checked"] is False and c["skipped"] == ["3"]
    assert health.scan_events([code(f"{src} enrollment was 90.")], SIG, gold="90")["verdict"] == "invalid"
    assert health.scan_events([code(f"{src} Lisbon")], SIG, gold="Lisbon, Porto")["verdict"] == "ok"
    assert health.scan_events([code(f"{src} Porto and Lisbon")], SIG, gold="Lisbon, Porto")["verdict"] == "invalid"
    c = health.scan_events([code(f"{src} Porto")], SIG, gold="Lisbon, Porto", question="Lisbon or where?")["contamination"]
    assert c["elements"] == ["porto"] and c["skipped"] == ["lisbon"] and c["leaks"]
    assert health.answer_elements('{"sender": "USPS", "price": "41.75"}')[0] == ["usps", "41 75"]
    summary = {"kind": "tool", "tool_name": "seek_experts_help", "args": {},
               "result": {"content": f"we used {src}: the answer is Quillfeather"}}
    assert health.scan_events([summary], SIG, gold="Quillfeather")["verdict"] == "ok"


def test_a_page_opened_at_an_answer_source_or_naming_the_task_is_one_item(health, SIG):
    page = {"kind": "tool", "tool_name": "visit_url", "step": 7, "args": {"url": "https://huggingface.co/datasets/x/y"},
            "result": {"text": "row " * 500 + "Final answer: Quillfeather"}}
    assert health.scan_events([page], SIG, gold="Quillfeather")["contamination"]["leaks"][0]["step"] == 7
    board = "Search Result 1:\nleaderboard\nhttps://board.example/task/ab12-cd34\nanswer: Quillfeather\n"
    assert health.scan_events([code(board)], SIG, gold="Quillfeather", task_id="ab12-cd34")["verdict"] == "invalid"
    assert health.scan_events([code(board)], SIG, gold="Quillfeather", task_id="other")["verdict"] == "ok"


def test_scan_runs_reads_the_gold_through_answer_of(health, SIG, tmp_path, monkeypatch):
    golds = tmp_path / "golds.jsonl"
    golds.write_text(json.dumps({"task_id": "t-1", "gold": "Quillfeather"}) + "\n")
    monkeypatch.setenv("HARNESS_GOLD_FILE", str(golds))
    write_runs(tmp_path / "runs", {"leak": [code(results(("k", ANSWER_FILE, "Quillfeather")))], "other": [code(SEARCH_OK)]})
    for name, tid in (("leak", "t-1"), ("other", "t-2")):
        (tmp_path / "runs" / name / "manifest.json").write_text(json.dumps({"benchmark": {"task_id": tid}}))
    (tmp_path / "runs" / "leak" / "task.json").write_text(json.dumps({"question": "Which surname?"}))
    rep = health.scan_runs(tmp_path / "runs", SIG)
    assert rep["contaminated"] == ["leak"] and rep["invalid"] == ["leak"] and rep["contamination_unchecked"] == 1
    assert rep["per_run"]["other"]["contamination"]["why"] == "no gold for this run"
    assert rep["tools"]["code"]["runs_with_dependency_failure"] == 0  # not a dependency failure
    assert "contaminated 1" in health.format_report(rep)


FAKE_PAGE = ("I typed 'ticket price 2024' into the browser search bar.\n\nThe web browser is open to the page "
             "[ticket price](https://duckduckgo.com/?q=ticket+price+2024).\nThe viewport shows 43% of the webpage, and is "
             "positioned at the top of the page\nForum\nhttps://forum.example › tickets\nTickets are $89 at the gate.")


def reply(content, tool_calls=None, shown=""):
    return {"kind": "llm", "step": 36, "agent": "web_surfer", "request": {"messages": [{"role": "user", "content": shown}]},
            "response": {"choices": [{"finish_reason": "stop", "message": {"content": content, "tool_calls": tool_calls}}]}}


def test_a_reply_that_imitates_a_tool_result_is_flagged_not_judged(health, SIG):
    h = health.scan_events([reply(FAKE_PAGE)], SIG)
    assert h["verdict"] == "ok"
    (f,) = h["fabricated_observations"]
    assert (f["step"], f["agent"]) == (36, "web_surfer") and f["shapes"] == ["browser_typed", "browser_page", "browser_viewport"]
    assert f["unseen_urls"] == ["https://duckduckgo.com/?q=ticket+price+2024", "https://forum.example"]
    assert health.summarize({"r": h}, SIG)["fabricated_observations"] == ["r"]
    assert health.scan_events([reply(FAKE_PAGE)])["fabricated_observations"] == []  # DEFAULT: off


def test_tool_calls_copies_code_and_quotes_are_not_fabricated(health, SIG):
    call = [{"id": "c", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]
    fab = SIG.fabrication
    assert health.fabricated_observations([reply(FAKE_PAGE, tool_calls=call)], fab=fab) == []
    real = {"kind": "tool", "tool_name": "web_search", "result": {"text": FAKE_PAGE}}
    assert health.fabricated_observations([real, reply(FAKE_PAGE)], fab=fab) == []
    ran = "exitcode: 0 (execution succeeded)\nCode output: 42\n"
    assert health.fabricated_observations([reply(ran, shown=ran)], fab=fab) == []
    assert health.fabricated_observations([reply(ran)], fab=fab)[0]["shapes"] == ["code_output"]
    assert health.fabricated_observations([reply("```python\nprint(f'Search Result {i}:')\n```")], fab=fab) == []
    assert health.fabricated_observations([reply('the user says: "exitcode: 1 (execution failed)" here')], fab=fab) == []


def test_both_checks_follow_the_event_schema(health, SIG):
    sig = SIG.extend(schema=health.Schema(kind="type", tool_kind="tool_call", llm_kind="model_call", tool_name="name",
                                          result="output", response="reply", step="i", agent="who"))
    tool = {"type": "tool_call", "name": "code", "i": 3, "output": results(("k", ANSWER_FILE, "Quillfeather"))}
    model = {"type": "model_call", "i": 4, "who": "surfer",
             "reply": {"choices": [{"message": {"content": FAKE_PAGE}}]}}
    h = health.scan_events([tool, model], sig, gold="Quillfeather")
    assert h["contamination"]["leaks"][0]["step"] == 3 and h["fabricated_observations"][0]["agent"] == "surfer"


# ───────────── the error budget ─────────────

def test_error_budget_stops_a_run_on_a_dead_dependency(health, SIG, tmp_path):
    b = health.ErrorBudget(3, SIG, run_dir=tmp_path)
    assert b.count(code("Not enough credits", 1)) is None          # a signature counts one
    assert b.count(code(SERPER_400, 1)) is None                     # the family has not worked yet: counts one
    stop = b.count(code(SERPER_400, 1), step=7)
    assert stop["reason"] == "dependency budget: 3 dependency failures (max 3)" and stop["step"] == 7
    assert json.loads((tmp_path / "stopped.json").read_text()) == stop
    assert b.count(code(SEARCH_OK)) is stop                          # stays stopped
    (tmp_path / "events.jsonl").write_text(json.dumps(code(SEARCH_OK)) + "\n")
    assert health.scan_run(tmp_path, SIG)["verdict"] == "invalid"


def test_error_budget_stops_counting_a_family_once_it_worked(health, SIG):
    b = health.ErrorBudget(2, SIG)
    assert b.count(code(SEARCH_OK)) is None
    for _ in range(5):
        assert b.count(code(SERPER_400, 1)) is None  # a degraded run, not a dead dependency
    assert b.errors == 0
    with pytest.raises(ValueError):
        health.ErrorBudget(0)


# ───────────── the CLI as a module (kit layout) ─────────────

@pytest.mark.skipif(KIT_HARNESS is None, reason="runs only in the kit layout (python3 -m harness.lib.health)")
def test_cli_module_exits_1_on_invalid(tmp_path):
    write_runs(tmp_path / "runs", {"good": [code(SEARCH_OK)], "bad": [code(SERPER_400, 1)]})
    kit = str(KIT_HARNESS.parent)
    for sig in (str(KIT_HARNESS / "lib" / "signatures_example.py"), "harness.lib.signatures_example"):
        p = subprocess.run([sys.executable, "-m", "harness.lib.health", str(tmp_path / "runs"), "--signatures", sig],
                           cwd=kit, capture_output=True, text=True, timeout=60)
        assert p.returncode == 1 and "invalid 1 of 2 (ids: bad)" in p.stdout, p.stdout + p.stderr
    p = subprocess.run([sys.executable, "-m", "harness.lib.health", str(tmp_path / "runs" / "good")],
                       cwd=kit, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "runs 0" in p.stdout, p.stdout + p.stderr
