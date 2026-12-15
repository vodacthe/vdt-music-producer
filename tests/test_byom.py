"""Unit tests for BYOM client across all 4 API styles, stream=true/false, and User-Agent headers."""
from __future__ import annotations

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import byom


class _MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    recorded: list[dict] = []

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/v1/models":
            self._send_json({"data": [{"id": "gpt-5"}, {"id": "claude-sonnet-4-5"}]})
            return
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _MockHandler.recorded.append({
            "path": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "body": body,
        })

        if self.path == "/v1/chat/completions":
            if body.get("stream"):
                self._send_sse([
                    ("", {"choices": [{"delta": {"content": "Hello "}}]}),
                    ("", {"choices": [{"delta": {"content": "Chat"}}]}),
                    ("", "[DONE]"),
                ])
            else:
                self._send_json({"choices": [{"message": {"content": "Hello Chat"}}]})
        elif self.path == "/v1/responses":
            if body.get("stream"):
                self._send_sse([
                    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "Hello "}),
                    ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "Resp"}),
                    ("response.completed", {"type": "response.completed"}),
                ])
            else:
                self._send_json({"output_text": "Hello Resp"})
        elif self.path == "/v1/messages":
            if body.get("stream"):
                self._send_sse([
                    ("content_block_delta", {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello "}}),
                    ("content_block_delta", {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Claude"}}),
                    ("message_stop", {"type": "message_stop"}),
                ])
            else:
                self._send_json({"content": [{"type": "text", "text": "Hello Claude"}]})
        elif self.path.startswith("/v1/models/") and ":streamGenerateContent" in self.path:
            self._send_sse([
                ("", {"candidates": [{"content": {"parts": [{"text": "Hello "}]}}]}),
                ("", {"candidates": [{"content": {"parts": [{"text": "Gemini"}]}}]}),
            ])
        elif self.path.startswith("/v1/models/") and ":generateContent" in self.path:
            self._send_json({"candidates": [{"content": {"parts": [{"text": "Hello Gemini"}]}}]})
        else:
            self.send_response(404)
            self.end_headers()

    def _send_json(self, obj: dict):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()

    def _send_sse(self, events: list[tuple[str, dict | str]]):
        buf = bytearray()
        for ev, payload in events:
            if ev:
                buf.extend(f"event: {ev}\n".encode("utf-8"))
            line = payload if isinstance(payload, str) else json.dumps(payload)
            buf.extend(f"data: {line}\n\n".encode("utf-8"))
        raw = bytes(buf)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()


def _run(coro):
    if sys.platform == "win32":
        return asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop)
    return asyncio.run(coro)


class ByomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        _MockHandler.recorded.clear()

    def test_all_api_styles_stream_true_and_false_with_user_agent(self):
        cases = [
            ("openai_chat", "Hello Chat", "authorization", "Bearer key-1"),
            ("openai_responses", "Hello Resp", "authorization", "Bearer key-1"),
            ("anthropic_messages", "Hello Claude", "x-api-key", "key-1"),
            ("gemini_generate", "Hello Gemini", "x-goog-api-key", "key-1"),
        ]
        for style, expected_text, auth_hdr, auth_val in cases:
            for stream in (True, False):
                with self.subTest(style=style, stream=stream):
                    _MockHandler.recorded.clear()
                    ua = f"opencode/1.0-{style}-{stream}"
                    profile = {
                        "base_url": f"http://127.0.0.1:{self.port}/v1",
                        "api_key": "key-1",
                        "model": "test-model",
                        "api_style": style,
                        "stream": stream,
                        "user_agent": ua,
                        "extra_headers": {"X-App-Client": "studio-test"},
                    }
                    res = _run(byom.test_connection(profile))
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["preview"], expected_text)
                    self.assertEqual(len(_MockHandler.recorded), 1)
                    req = _MockHandler.recorded[0]
                    self.assertEqual(req["headers"]["user-agent"], ua)
                    self.assertEqual(req["headers"][auth_hdr], auth_val)
                    self.assertEqual(req["headers"]["x-app-client"], "studio-test")
                    if style != "gemini_generate":
                        self.assertIs(req["body"]["stream"], stream)
                    if style == "openai_responses":
                        self.assertIs(req["body"]["store"], False)
                        self.assertIsInstance(req["body"]["input"], list)
                        self.assertEqual(req["body"]["input"][0]["type"], "message")

    def test_url_normalization_and_reasoning_temperature(self):
        self.assertEqual(byom.normalize_base_url("https://api.xingchiapi.com"), "https://api.xingchiapi.com/v1")
        self.assertEqual(byom.normalize_base_url("https://opencode.ai/zen/go"), "https://opencode.ai/zen/go/v1")
        self.assertEqual(byom.normalize_base_url("https://api.xingchiapi.com/v1/responses"), "https://api.xingchiapi.com/v1")
        self.assertEqual(
            byom.build_url({"base_url": "https://api.xingchiapi.com/v1/responses", "api_style": "openai_responses"}, streaming=True),
            "https://api.xingchiapi.com/v1/responses",
        )
        p_reason = byom.build_payload(
            {"api_style": "openai_responses", "model": "gpt-6.3-astra", "temperature": 0.7},
            "sys", "usr", streaming=True,
        )
        self.assertNotIn("temperature", p_reason)

        h_oc = byom.build_headers({"base_url": "https://opencode.ai/zen/go/v1", "api_style": "openai_chat"})
        self.assertIn("x-opencode-session", h_oc)
        self.assertIn("x-opencode-request", h_oc)
        self.assertEqual(h_oc["x-opencode-client"], "cli")

        h_custom = byom.build_headers({
            "base_url": "https://opencode.ai/zen/go/v1",
            "api_style": "openai_chat",
            "extra_headers": {"x-opencode-session": "custom-ses-1"},
        })
        self.assertEqual(h_custom["x-opencode-session"], "custom-ses-1")

        h_other = byom.build_headers({"base_url": "https://api.xingchiapi.com/v1", "api_style": "openai_responses"})
        self.assertNotIn("x-opencode-session", h_other)

    def test_fetch_models_and_song_plan_parser(self):
        profile = {
            "base_url": f"http://127.0.0.1:{self.port}/v1",
            "api_key": "k",
            "model": "gpt-5",
            "api_style": "openai_chat",
            "stream": False,
            "user_agent": "opencode/1.0",
        }
        models = _run(byom.fetch_models(profile))
        self.assertEqual(models, ["claude-sonnet-4-5", "gpt-5"])

        raw = '```json\n{"caption": "trap 130 bpm", "lyrics": "[verse]\\nLine 1\\nLine 2", "bpm": 130, "duration": 60, "vocal_language": "vi"}\n```'
        plan = byom.parse_song_plan(raw)
        self.assertEqual(plan["bpm"], 130)
        self.assertEqual(plan["duration"], 60)
        self.assertEqual(plan["vocal_language"], "vi")
        self.assertEqual(plan["caption"], "trap 130 bpm")
        self.assertEqual(plan["lyrics"], "[verse]\nLine 1\nLine 2")

        plain = (
            "TITLE: anh-chan-go\nBPM: 128\nDURATION: 60\nLANGUAGE: vi\n"
            "CAPTION: Vietnamese trap beat, crisp male flow\n"
            "LYRICS:\n[verse 1]\nAnh Chân Gỗ lên mic\nĐi F1 đứng ngó"
        )
        p_plain = byom.parse_song_plan(plain)
        self.assertEqual(p_plain["title"], "anh-chan-go")
        self.assertEqual(p_plain["bpm"], 128)
        self.assertEqual(p_plain["lyrics"], "[verse 1]\nAnh Chân Gỗ lên mic\nĐi F1 đứng ngó")

        truncated_json = '{"caption": "trap heavy punchline", "lyrics": "[intro]\\nChân Gỗ nghe rõ\\n\\n[verse 1]\\nMày hỏi \\"xe nào?\\"\\nBóng đá đoán sai'
        p_trunc = byom.parse_song_plan(truncated_json)
        self.assertEqual(p_trunc["caption"], "trap heavy punchline")
        self.assertNotIn("\\n", p_trunc["lyrics"])
        self.assertIn("\n", p_trunc["lyrics"])
        self.assertIn('Mày hỏi "xe nào?"', p_trunc["lyrics"])

    def test_reject_invalid_url_scheme(self):
        with self.assertRaises(ValueError):
            byom.validate_base_url("file:///C:/secret")


if __name__ == "__main__":
    unittest.main()
