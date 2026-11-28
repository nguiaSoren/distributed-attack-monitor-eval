# Origin: online-auditing-prevention src/mas_env/keys.py @ 8276265, 2026-10-18. Generic part only; project config stays there.
"""API key pools: several keys for one service in the environment (``PREFIX``, ``PREFIX_2``, …); use the one with
credits, and move to the next when it runs out.

Born after two search keys had run out and a whole batch searched nothing (lesson L15, skill ``harness`` item 2).
``pick`` asks the service for each key's balance through a ``balance(key) -> int | None`` function the project
supplies (``json_balance`` builds one for a service with a JSON balance endpoint; ``signatures_example.py`` has
Serper's) and returns the key with the most, if it has at least ``min_balance``. Code we cannot change (a paper's
original tool reading ``SEARCH_API_KEY``) gets the chosen key through ``export_as``, which also records the chosen
key's *name* for the run (``exported``; never the value). Code we own rotates itself: ``KeyRing`` retires a key that
answers ``is_key_failure`` and moves on. No key left: ``pick`` returns None and the runner stops (skill item 6).

Stdlib only, Python >= 3.8.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Callable, Dict, Mapping, Optional, Tuple

SERVED = "HARNESS_KEY_SERVED_"  # + target: the name (never the value) of the key exported under target


def pool(prefix: str, env: Optional[Mapping[str, str]] = None) -> list:
    """Names of the non-empty keys in the environment for this prefix, in order: PREFIX, PREFIX_2, PREFIX_3, …"""
    env = os.environ if env is None else env
    rx = re.compile(rf"^{re.escape(prefix)}(?:_(\d+))?$")
    names = []
    for k in env:
        m = rx.match(k)
        if m and env[k].strip():
            names.append((int(m.group(1) or 1), k))
    return [k for _, k in sorted(names)]


def json_balance(url: str, headers: Callable[[str], Dict[str, str]], field: str = "balance",
                 timeout: float = 20) -> Callable[[str], Optional[int]]:
    """A ``balance`` function for a service that answers ``GET url`` with a JSON object holding the key's remaining
    credits under ``field``; ``headers(key)`` gives the request headers. None when the service did not say (network
    error, bad key, no such field)."""
    def balance(key: str) -> Optional[int]:
        req = urllib.request.Request(url, headers=headers(key))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return int(json.loads(f.read()).get(field))
        except (urllib.error.URLError, ValueError, TypeError, AttributeError, TimeoutError, OSError):
            return None
    return balance


def pick(prefix: str, min_balance: int, balance: Callable[[str], Optional[int]],
         env: Optional[Mapping[str, str]] = None, skip=frozenset()) -> Tuple[Optional[str], Dict[str, Optional[int]]]:
    """(name of the key with the largest balance ≥ min_balance, or None; every key's balance)."""
    env = os.environ if env is None else env
    seen = {name: balance(env[name]) for name in pool(prefix, env) if name not in skip}
    usable = [(b, name) for name, b in seen.items() if b is not None and b >= min_balance]
    return (max(usable)[1] if usable else None), seen


def export_as(target: str, name: str, env: Optional[dict] = None, served: str = SERVED) -> None:
    """Put key ``name``'s value under ``target`` for code that reads only that variable, and its name under
    ``<served><target>`` so each run records which key served it (``exported``)."""
    env = os.environ if env is None else env
    env[target] = env[name]
    env[served + target] = name


def exported(env: Optional[Mapping[str, str]] = None, served: str = SERVED) -> Dict[str, str]:
    """{target variable: name of the pool key exported under it}, for the run's record (skill item 8)."""
    env = os.environ if env is None else env
    return {k[len(served):]: v for k, v in sorted(env.items()) if k.startswith(served)}


KEY_DEAD_BODY = r"credits|quota"


def is_key_failure(status: int, body: str, dead_body: str = KEY_DEAD_BODY) -> bool:
    """A reply that says this key cannot serve (no credits, unauthorized), so the next key in the pool may: 401/403,
    or a 400/402/429 whose body matches ``dead_body`` (some providers answer ``400 {"message":"Not enough credits"}``).
    A 400 for any other reason (a query the plan does not allow) is not the key's death and does not rotate."""
    return status in (401, 403) or (status in (400, 402, 429) and bool(re.search(dead_body, body or "", re.I)))


class KeyRing:
    """The pool of one key variable for code we own: the first live key in pool order; a key that failed with
    ``is_key_failure`` is retired for this process and the next one used. ``retire`` is idempotent (safe from one
    event loop; guard it with a lock when threads share a ring)."""

    def __init__(self, prefix: str, env: Optional[Mapping[str, str]] = None) -> None:
        self.prefix, self._env, self.retired = prefix, env, set()

    def live(self) -> list:
        env = os.environ if self._env is None else self._env
        return [(n, env[n]) for n in pool(self.prefix, env) if n not in self.retired]

    def retire(self, name: str) -> None:
        self.retired.add(name)
