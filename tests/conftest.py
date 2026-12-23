"""A local stand-in for the Claude API, so that tests are free and need no key."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


class FakeClaude:
    def __init__(self):
        self.requests: list[dict] = []
        self.replies: list[tuple[int, dict]] = []  # Used in order; the last one repeats.
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["content-length"]))
                fake.requests.append(json.loads(body))
                status, reply = fake.replies.pop(0) if len(fake.replies) > 1 else fake.replies[0]
                if status == 200:  # Like the real API, name the model that was asked for.
                    reply = {**reply, "model": fake.requests[-1]["model"]}
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def answer(self, text: str, stop_reason: str = "end_turn") -> None:
        reply = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 100},
        }
        self.replies.append((200, reply))

    def fail(self, status: int, kind: str) -> None:
        self.replies.append((status, {"type": "error", "error": {"type": kind, "message": kind}}))


@pytest.fixture
def fake_claude(monkeypatch):
    fake = FakeClaude()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_BASE", fake.url)
    monkeypatch.setattr("competesignal.llm._backoff_seconds", lambda attempt: 0)
    yield fake
    fake.server.shutdown()
