"""Key pools (harness/lib/keys.py), ported from online-auditing-prevention tests/test_health.py @ 8276265; hermetic:
every environment is a dict, the balance probe a fake or a local HTTP server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import runpy
from pathlib import Path

# conftest by path, never `conftest` by name: tests/conftest.py is a `conftest` module too (mas-env #52)
_conftest = runpy.run_path(str(Path(__file__).with_name("conftest.py")))
load_lib = _conftest["load_lib"]


@pytest.fixture
def keys(lib_dir):
    return load_lib("keys")


def test_key_pool_picks_the_key_with_credits_and_rotates(keys):
    env = {"SEARCH_API_KEY": "k1", "SEARCH_API_KEY_2": "k2", "SEARCH_API_KEY_3": "k3", "SEARCH_API_KEY_10": "k10",
           "SEARCH_API_KEY_X": "no", "SEARCH_API_KEY_4": "  ", "OTHER": "no"}
    bal = {"k1": 0, "k2": None, "k3": 2430, "k10": 50}.get
    assert keys.pool("SEARCH_API_KEY", env) == ["SEARCH_API_KEY", "SEARCH_API_KEY_2", "SEARCH_API_KEY_3", "SEARCH_API_KEY_10"]
    name, seen = keys.pick("SEARCH_API_KEY", 100, balance=bal, env=env)
    assert name == "SEARCH_API_KEY_3" and seen["SEARCH_API_KEY_2"] is None
    assert keys.pick("SEARCH_API_KEY", 10, balance=bal, env=env, skip={"SEARCH_API_KEY_3"})[0] == "SEARCH_API_KEY_10"
    assert keys.pick("SEARCH_API_KEY", 5000, balance=bal, env=env)[0] is None
    keys.export_as("SEARCH_API_KEY", "SEARCH_API_KEY_3", env)
    assert env["SEARCH_API_KEY"] == "k3"


def test_the_exported_key_is_recorded_by_name(keys):
    env = {"SEARCH_API_KEY": "k1", "SEARCH_API_KEY_2": "k2"}
    keys.export_as("SEARCH_API_KEY", "SEARCH_API_KEY_2", env)
    assert keys.exported(env) == {"SEARCH_API_KEY": "SEARCH_API_KEY_2"} and env["SEARCH_API_KEY"] == "k2"
    assert keys.pool("SEARCH_API_KEY", env) == ["SEARCH_API_KEY", "SEARCH_API_KEY_2"]  # the record is not a pool key
    keys.export_as("SEARCH_API_KEY", "SEARCH_API_KEY_2", env, served="MYPROJ_SERVED_")
    assert keys.exported(env, served="MYPROJ_SERVED_") == {"SEARCH_API_KEY": "SEARCH_API_KEY_2"}


def test_is_key_failure(keys):
    assert keys.is_key_failure(401, "") and keys.is_key_failure(403, "forbidden")
    assert keys.is_key_failure(400, '{"message":"Not enough credits"}') and keys.is_key_failure(429, "quota exceeded")
    assert not keys.is_key_failure(400, '{"message":"Query pattern not allowed for free accounts"}')
    assert not keys.is_key_failure(500, "credits") and not keys.is_key_failure(200, "")


def test_keyring_retires_dead_keys(keys):
    env = {"K": "a", "K_2": "b", "K_3": "c"}
    ring = keys.KeyRing("K", env)
    assert ring.live()[0] == ("K", "a")
    ring.retire("K")
    ring.retire("K")
    assert [n for n, _ in ring.live()] == ["K_2", "K_3"]


def test_json_balance_reads_a_local_service(keys):
    """The balance probe against a real HTTP server on localhost (no external call): the key's header is sent, the
    field read; a bad key (401) or a missing field is None."""
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            k = self.headers.get("X-API-KEY")
            body = {"good": {"balance": 2430}, "nofield": {"other": 1}}.get(k)
            self.send_response(200 if body else 401)
            self.end_headers()
            self.wfile.write(json.dumps(body or {"message": "Unauthorized"}).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        bal = keys.json_balance("http://127.0.0.1:%d/account" % srv.server_port, lambda k: {"X-API-KEY": k}, timeout=5)
        assert bal("good") == 2430 and bal("bad") is None and bal("nofield") is None
        env = {"S": "bad", "S_2": "good"}
        assert keys.pick("S", 100, balance=bal, env=env) == ("S_2", {"S": None, "S_2": 2430})
    finally:
        srv.shutdown()
        srv.server_close()


def test_example_serper_balance_is_a_probe(lib_dir):
    ex = load_lib("signatures_example")
    assert callable(ex.serper_balance)
