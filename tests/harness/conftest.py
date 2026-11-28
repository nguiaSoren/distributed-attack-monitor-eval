"""Locate the kit's checks and hooks for the tests, in the kit and in a project after install.sh.

Kit layout: harness/tests/ beside harness/checks/, harness/hooks/, harness/git-hooks/, harness/install.sh.
Project layout (install.sh): tests/harness/ (these tests), harness/checks/, harness/git-hooks/, the library (the kit's
harness/lib/) in src/<pkg>/harness/ or harness/, and the Claude Code hooks in $HOME/.claude/hooks/kit-harness/. Tests
whose files are absent skip.
"""

import importlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _first(*cands):
    for c in cands:
        if c.exists():
            return c
    return None


KIT_HARNESS = HERE.parent if (HERE.parent / "install.sh").exists() else None
CHECKS = _first(HERE.parent / "checks", HERE.parents[1] / "harness" / "checks")
GIT_HOOKS = _first(HERE.parent / "git-hooks", HERE.parents[1] / "harness" / "git-hooks")
HOOKS = _first(HERE.parent / "hooks", Path(os.path.expanduser("~")) / ".claude" / "hooks" / "kit-harness")
LIB = _first(*[d for d in [HERE.parent / "lib", HERE.parents[1] / "harness"] + sorted((HERE.parents[1] / "src").glob("*/harness"))
               if (d / "health.py").exists()])
LIB_PKG = "kit_harness_lib"  # the library loaded as a package under its own name, wherever install.sh put it


def load_lib(name):
    """`health`, `keys` or `signatures_example` from the library, imported as a submodule of LIB_PKG."""
    if LIB_PKG not in sys.modules:
        spec = importlib.util.spec_from_file_location(LIB_PKG, str(LIB / "__init__.py"), submodule_search_locations=[str(LIB)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[LIB_PKG] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module("%s.%s" % (LIB_PKG, name))


@pytest.fixture
def checks_dir():
    if CHECKS is None:
        pytest.skip("harness/checks not found")
    return CHECKS


@pytest.fixture
def hooks_dir():
    if HOOKS is None:
        pytest.skip("kit Claude Code hooks not found")
    return HOOKS


@pytest.fixture
def lib_dir():
    if LIB is None:
        pytest.skip("the harness library (health.py) not found")
    return LIB


@pytest.fixture
def kit_harness():
    if KIT_HARNESS is None:
        pytest.skip("runs only in the kit (needs harness/install.sh)")
    return KIT_HARNESS


def sh(cwd, *args, env=None, check=True):
    p = subprocess.run(list(args), cwd=str(cwd), capture_output=True, text=True, env=env, timeout=120)
    if check and p.returncode != 0:
        raise AssertionError("%s failed (%d): %s %s" % (args, p.returncode, p.stdout, p.stderr))
    return p


@pytest.fixture
def repo(tmp_path):
    """An empty git repository with a committer identity, no global hooks."""
    r = tmp_path / "proj"
    r.mkdir()
    sh(r, "git", "init", "-q")
    sh(r, "git", "config", "user.email", "t@example.com")
    sh(r, "git", "config", "user.name", "t")
    sh(r, "git", "config", "commit.gpgsign", "false")
    sh(r, "git", "config", "core.hooksPath", ".git/hooks")
    return r
