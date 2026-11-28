#!/usr/bin/env python3
"""Run a check and write its run record (registry id RE-RECORD; harness/rules.toml; rules: the kit's
skills/research-evaluation/RESEARCH_EVALUATION_RULES.md sections 3, 5 and 8).

    python3 -I run_record.py --kind KIND --expect pass|fail --out-dir DIR [--contract FILE] [--input PATH …]
                             [--scope synthetic|selected-real|full] [--tuning on|off|na] [--note TEXT] -- COMMAND [ARG …]

Runs COMMAND without a shell, takes its exit code from the process itself (never through a pipe), saves its stdout
and stderr to `<record>.log`, and writes `<DIR>/<kind>-<expect>-<UTC stamp>.json`:
schema, kind, evidence family, expect, command, cwd, exit_code, started/ended (UTC), git HEAD and dirty flag, the
contract path and id (sha256 of its ```eval-contract block, as check_eval_contract.contract_id), the sha256 of every
--input (a file, or every file under a directory), scope, tuning, python, host, the log's sha256, and `digest`
(sha256 of the record's canonical JSON without `digest`). The report gate (harness/checks/check_eval_report.py)
reads these records; it recomputes the digest, the log hash and the input hashes, so a record edited by hand or a
check run on other inputs is caught. It is detection, not proof: someone who recomputes the digests can still forge
a record, which is why the record carries the command and the log for a reviewer.
KIND: leak_test, input_perturbation, prefix_invariance (validity), numerical_recheck (numerical), reproducibility
(reproducibility), doc_numbers (document). The three evidence families of section 5 stay separate kinds.
--expect fail marks a MUST-FAIL canary: COMMAND is the check run on a deliberately bad input and must exit non-zero.
Exit: with --expect pass, COMMAND's own exit code; with --expect fail, 0 when COMMAND failed as it must, 1 when it
passed (the guard does not refuse); 2 usage error. Stdlib only, Python >= 3.8.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

SCHEMA = "run-record/1"
FAMILY = {"leak_test": "validity", "input_perturbation": "validity", "prefix_invariance": "validity",
          "numerical_recheck": "numerical", "reproducibility": "reproducibility", "doc_numbers": "document"}
OPEN_FENCE = re.compile(r"^ {0,3}```+\s*eval-contract\s*$")  # 4+ spaces is an indented code block
CLOSE_FENCE = re.compile(r"^\s*```+\s*$")


def contract_id(path):
    """sha256 of the first ```eval-contract block body of `path` (same normalisation as check_eval_contract), or None."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    for i, line in enumerate(lines):
        if OPEN_FENCE.match(line):
            j = i + 1
            while j < len(lines) and not CLOSE_FENCE.match(lines[j]):
                j += 1
            body = "\n".join(lines[i + 1:j])
            norm = "\n".join(x.rstrip() for x in body.split("\n")).strip("\n")
            return hashlib.sha256(norm.encode("utf-8")).hexdigest()
    return None


DEBRIS_DIRS = ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")
DEBRIS_FILES = (".DS_Store",)
DEBRIS_EXT = (".pyc", ".pyo")
INPUT_HASH = "clean/1"  # inputs hashed without build debris (recorded in every record as `input_hash`)


def is_debris(rel):
    """Build debris that changes without the source changing: caches, bytecode, Finder files."""
    parts = rel.replace(os.sep, "/").split("/")
    return any(p in DEBRIS_DIRS for p in parts[:-1]) or parts[-1] in DEBRIS_FILES or parts[-1].endswith(DEBRIS_EXT)


def digest_path(path, clean=True):
    """sha256 of a file, or of every file under a directory (relative names and contents, sorted; build debris such as
    __pycache__, *.pyc, .pytest_cache and .DS_Store left out when clean); None if absent."""
    if os.path.isfile(path):
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    if not os.path.isdir(path):
        return None
    h = hashlib.sha256()
    files = sorted(os.path.join(d, n) for d, _, ns in os.walk(path) for n in ns)
    for f in files:
        if clean and is_debris(os.path.relpath(f, path)):
            continue
        h.update(os.path.relpath(f, path).encode() + b"\0")
        with open(f, "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()


def record_digest(rec):
    body = {k: v for k, v in rec.items() if k != "digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def git(*args):
    try:
        p = subprocess.run(["git"] + list(args), capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def repo_rel(path):
    """`path` relative to the git top level (how the report gate finds it), else absolute."""
    top = git("rev-parse", "--show-toplevel")
    ap = os.path.realpath(os.path.abspath(path))
    if top:
        top = os.path.realpath(top)
        if ap == top or ap.startswith(top + os.sep):
            return os.path.relpath(ap, top).replace(os.sep, "/")
    return ap


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", required=True, choices=sorted(FAMILY))
    ap.add_argument("--expect", required=True, choices=("pass", "fail"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--contract", default=None, help="the contract file (holds the ```eval-contract block)")
    ap.add_argument("--input", action="append", default=[], help="an input file or directory whose sha256 is recorded")
    ap.add_argument("--scope", choices=("synthetic", "selected-real", "full"), default=None,
                    help="what the check covered (required for validity kinds, rules section 3)")
    ap.add_argument("--tuning", choices=("on", "off", "na"), default="na", help="was tuning enabled inside the check")
    ap.add_argument("--note", default="")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("give -- COMMAND")
    if FAMILY[a.kind] == "validity" and a.scope is None:
        ap.error("--scope is required for %s (synthetic fixtures, selected real cases or the full dataset)" % a.kind)
    cid = None
    if a.contract:
        if not os.path.isfile(a.contract):
            ap.error("--contract %s does not exist" % a.contract)
        cid = contract_id(a.contract)
        if cid is None:
            ap.error("--contract %s has no ```eval-contract block" % a.contract)
    inputs = {}
    for p in a.input:
        d = digest_path(p)
        if d is None:
            ap.error("--input %s does not exist" % p)
        inputs[repo_rel(p)] = d
    os.makedirs(a.out_dir, exist_ok=True)
    started = now()
    stamp = started.replace(":", "").replace("-", "").replace(".", "")
    base = os.path.join(a.out_dir, "%s-%s-%s" % (a.kind, a.expect, stamp))
    try:
        proc = subprocess.run(cmd, capture_output=True)
        code, out, err = proc.returncode, proc.stdout, proc.stderr
    except OSError as e:
        code, out, err = 127, b"", ("run_record: cannot start %s: %s\n" % (cmd[0], e)).encode()
    ended = now()
    log = b"$ " + " ".join(cmd).encode() + b"\n--- stdout\n" + out + b"\n--- stderr\n" + err
    with open(base + ".log", "wb") as fh:
        fh.write(log)
    rec = {
        "schema": SCHEMA, "kind": a.kind, "family": FAMILY[a.kind], "expect": a.expect, "command": cmd,
        "cwd": os.getcwd(), "exit_code": code, "started": started, "ended": ended,
        "git_head": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "contract": {"path": repo_rel(a.contract), "id": cid} if a.contract else None, "inputs": inputs, "input_hash": INPUT_HASH,
        "scope": a.scope, "tuning": a.tuning, "note": a.note, "python": platform.python_version(),
        "host": platform.node(), "log": os.path.basename(base + ".log"), "log_sha256": hashlib.sha256(log).hexdigest(),
    }
    rec["digest"] = record_digest(rec)
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
    ok = (code == 0) if a.expect == "pass" else (code != 0)
    sys.stderr.write("run_record: %s %s exit %d (%s) -> %s.json\n" % (a.kind, "canary" if a.expect == "fail" else "check", code,
                                                                     "as expected" if ok else "NOT as expected", base))
    if a.expect == "pass":
        return code
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
