"""Run with: uv run --with pytest --with httpx pytest tests/test_run_vllm_requests.py"""

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "pipeline"))
import run_vllm_requests as runner  # noqa: E402
from build_results import load_results  # noqa: E402


@pytest.fixture
def server(monkeypatch):
    """A stand-in for vLLM. `refuse` lists prompts it fails, `seen` the bodies it got."""
    monkeypatch.setattr(runner, "MAX_ATTEMPTS", 2)
    state = {"refuse": set(), "seen": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["seen"].append(body)
            prompt = body["messages"]
            if prompt in state["refuse"] or "*" in state["refuse"]:
                self.send_response(500)
                self.end_headers()
                return
            n = body.get("n", 1)
            reply = {
                "choices": [{"index": i, "finish_reason": "stop", "message": {"content": f"{prompt} {i}"}}
                            for i in range(n)],
                "usage": {"completion_tokens": 10 * n, "prompt_tokens": 5},
            }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("localhost", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://localhost:{httpd.server_port}/v1"
    yield state
    httpd.shutdown()


def make_root(path, ids, **settings):
    (path / "input").mkdir()
    lines = [json.dumps({"custom_id": c, "body": {"messages": c, **settings}}) for c in ids]
    (path / "input" / "batch_0000.jsonl").write_text("\n".join(lines) + "\n")
    return path


def run(root, server, limit=None):
    return asyncio.run(runner.run_root(root, server["url"], 4, limit))


def test_results_read_back_through_build_results(tmp_path, server):
    assert run(make_root(tmp_path, ["a", "b"]), server)
    results = load_results(tmp_path / "raw")
    assert results["a"]["ocr_text"] == "a 0"
    assert results["b"]["finish_reason"] == "stop"


def test_n_samples_get_the_ids_the_old_separate_requests_had(tmp_path, server):
    run(make_root(tmp_path, ["a"], n=3), server)
    assert sorted(load_results(tmp_path / "raw")) == ["a__s00", "a__s01", "a__s02"]


def test_request_body_is_sent_unchanged(tmp_path, server):
    run(make_root(tmp_path, ["a"], temperature=1.0, max_tokens=4096), server)
    assert server["seen"] == [{"messages": "a", "temperature": 1.0, "max_tokens": 4096}]


def test_rerun_skips_saved_requests(tmp_path, server):
    root = make_root(tmp_path, ["a", "b", "c"])
    run(root, server, limit=2)
    assert len(server["seen"]) == 2
    run(root, server)
    assert len(server["seen"]) == 3
    assert len(load_results(root / "raw")) == 3


def test_half_written_line_is_removed_and_sent_again(tmp_path, server):
    root = make_root(tmp_path, ["a", "b"])
    run(root, server, limit=1)
    with (root / "raw" / "batch_0000_output.jsonl").open("a") as fh:
        fh.write('{"custom_id": "b", "resp')
    run(root, server)
    assert sorted(load_results(root / "raw")) == ["a", "b"]


def test_failed_request_is_recorded_then_retried_on_the_next_run(tmp_path, server):
    root = make_root(tmp_path, ["a", "b"])
    server["refuse"].add("b")
    assert run(root, server)
    assert "HTTP 500" in load_results(root / "raw")["b"]["error"]
    server["refuse"].clear()
    run(root, server)
    results = load_results(root / "raw")
    assert results["b"]["error"] is None and results["b"]["ocr_text"] == "b 0"


def test_run_gives_up_when_everything_fails(tmp_path, server, monkeypatch):
    monkeypatch.setattr(runner, "MAX_FAILURES_IN_A_ROW", 3)
    monkeypatch.setattr(runner, "MAX_ATTEMPTS", 1)
    server["refuse"].add("*")
    root = make_root(tmp_path, [f"r{i}" for i in range(100)])
    assert not run(root, server)
    assert len(server["seen"]) < 20
