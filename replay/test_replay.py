"""本機真正 HTTP/SSE 測試，涵蓋並行、過載、串流中斷、timeout 與 SLO 分母。"""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from aiohttp import web

from replay.client import Endpoint, Result, parse_endpoints, replay, summarize
from replay.mock_server import create_app
from replay.trace import TraceRequest, load_trace, parse_row


def req(name="a", prompt="hello", arrival=0, model="small-0"):
    return TraceRequest(name, model, arrival, prompt, 8, ttft_slo_s=1, tpot_slo_s=1)


class TraceTests(unittest.TestCase):
    def test_aliases_and_explicit_units(self):
        r = parse_row({"req_id": "a", "model": "m", "arrival_time": 1,
                       "prompt": "hi", "prompt_len": 2, "output_len": 4, "slo_ttft": .5})
        self.assertEqual((r.arrival_s, r.max_tokens, r.ttft_slo_s), (1, 4, .5))

    def test_bad_schema_and_bad_fields(self):
        base = {"request_id": "a", "model": "m", "arrival_s": 0, "prompt": "hi", "max_tokens": 2}
        for changes in [{"arrival_s": -1}, {"arrival_s": float("nan")}, {"max_tokens": True},
                        {"max_tokens": 0}, {"ttft_slo_s": -1}, {"schema_version": 2},
                        {"arrival_time": 5}, {"unknown": 1}]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse_row(base | changes)

    def test_trace_sort_duplicate_and_line_number(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.jsonl"
            base = {"request_id": "b", "model": "m", "arrival_s": 5, "prompt": "hi", "max_tokens": 2}
            path.write_text(json.dumps(base) + "\n" + json.dumps(base | {"request_id": "a", "arrival_s": 2}),
                            encoding="utf-8")
            self.assertEqual([r.arrival_s for r in load_trace(path)], [2, 5])
            path.write_text(json.dumps(base) + "\n" + json.dumps(base), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, ":2:"):
                load_trace(path)

    def test_launcher_endpoints_and_no_ambiguous_model_path_mapping(self):
        endpoints = parse_endpoints({"mode": "fixed", "models": [
            {"name": "small-0", "model": "Qwen/real", "gpu": 0, "port": 10,
             "url": "http://localhost:10", "pid": 12}]})
        self.assertEqual(endpoints["small-0"].served_model, "small-0")
        self.assertEqual(endpoints["small-0"].chat_url, "http://localhost:10/v1/chat/completions")
        self.assertEqual(Endpoint("http://localhost/v1/", "m").chat_url,
                         "http://localhost/v1/chat/completions")
        with self.assertRaises(ValueError):
            Endpoint("http://user:secret@localhost", "m")


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.runner = web.AppRunner(create_app(.025))
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.endpoint = Endpoint(f"http://127.0.0.1:{port}", "small-0")
        self.endpoints = {"small-0": self.endpoint, "large-0": self.endpoint}

    async def asyncTearDown(self):
        await self.runner.cleanup()

    async def test_real_stream_empty_role_not_ttft_usage_not_chunks(self):
        rows, duration = await replay([req()], self.endpoints)
        r = rows[0]
        self.assertEqual(r.status, "ok")
        self.assertEqual((r.stream_chunks, r.output_tokens, r.input_tokens), (2, 4, 8))
        self.assertGreater(r.ttft_s, .015)
        self.assertGreater(r.tpot_s, 0)
        self.assertTrue(r.ttft_met)
        self.assertGreaterEqual(duration, r.latency_s)

    async def test_failures_retained_in_slo_denominator(self):
        prompts = ["hello", "malformed", "truncated", "http-error", "timeout"]
        rows, duration = await replay([req(str(i), p) for i, p in enumerate(prompts)], self.endpoints,
                                      timeout_s=.5)
        self.assertEqual([r.status for r in rows],
                         ["ok", "protocol_error", "protocol_error", "http_error", "timeout"])
        overall = summarize(rows, duration)["overall"]
        self.assertEqual(overall["total"], 5)
        self.assertEqual(overall["ttft_slo_attainment"], .2)

    async def test_open_loop_records_overload_and_keeps_later_arrival(self):
        rows, _ = await replay([req("a"), req("b"), req("c", arrival=.15)],
                               self.endpoints, max_inflight=1)
        self.assertEqual([r.status for r in rows], ["ok", "client_overload", "ok"])
        self.assertIsNone(rows[1].sent_s)
        self.assertEqual(rows[2].scheduled_s, .15)
        self.assertGreaterEqual(rows[2].sent_s, .15)

    async def test_models_can_overlap(self):
        rows, _ = await replay([req("a"), req("b", model="large-0")], self.endpoints, max_inflight=2)
        self.assertTrue(all(r.status == "ok" for r in rows))
        # 第二筆已送出時，第一筆尚未完成；不是等前一筆回來才送。
        self.assertLess(rows[1].sent_s, rows[0].sent_s + rows[0].latency_s)

    async def test_unknown_token_count_or_single_chunk_has_no_fake_tpot(self):
        rows, _ = await replay([req("a", "missing-usage"), req("b", "single-token"),
                                req("c", "one-chunk")], self.endpoints)
        self.assertTrue(all(r.status == "ok" for r in rows))
        self.assertTrue(all(r.tpot_s is None and r.tpot_met is None for r in rows))
        self.assertIsNone(rows[0].output_tokens)
        summary = summarize(rows, 1)["overall"]
        self.assertEqual(summary["tpot_unmeasurable"], 3)
        self.assertIsNone(summary["tpot_slo_attainment"])
        self.assertEqual(summary["tpot_slo_attainment_lower_bound"], 0)

    async def test_time_scale_changes_schedule_not_slo(self):
        rows, _ = await replay([req(arrival=.1)], self.endpoints, time_scale=.1)
        self.assertAlmostEqual(rows[0].scheduled_s, .01)
        self.assertEqual(rows[0].ttft_slo_s, 1)

    async def test_invalid_parameters_before_network(self):
        for kwargs in [{"max_inflight": 0}, {"time_scale": 0}, {"timeout_s": -1}]:
            with self.assertRaises(ValueError):
                await replay([req()], self.endpoints, **kwargs)
        with self.assertRaises(ValueError):
            await replay([req(model="absent")], self.endpoints)

    async def test_record_callback_failure_is_not_silently_lost(self):
        def fail(_):
            raise OSError("disk full")
        with self.assertRaisesRegex(OSError, "disk full"):
            await replay([req("a"), req("b", arrival=.1)], self.endpoints, on_result=fail)

    async def test_multiline_sse_crlf_and_partial_network_chunks(self):
        async def handler(request):
            r = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await r.prepare(request)
            for piece in [b": comment\r\ndata: {\"choices\":\r\n", b"data: [{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\n",
                          b"data: [DO", b"NE]\r\n\r\n"]:
                await r.write(piece)
                await asyncio.sleep(.002)
            return r
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            port = site._server.sockets[0].getsockname()[1]
            rows, _ = await replay([req()], {"small-0": Endpoint(f"http://127.0.0.1:{port}", "m")})
            self.assertEqual(rows[0].status, "ok")
        finally:
            await runner.cleanup()

    async def run_cli(self, directory, prompt="hello", output_name="run"):
        directory = Path(directory)
        trace = directory / "trace.jsonl"
        endpoints = directory / "endpoints.json"
        trace.write_text(json.dumps({"request_id": "cli", "model": "small-0", "arrival_s": 0,
                                    "prompt": prompt, "max_tokens": 8, "ttft_slo_s": 2}), encoding="utf-8")
        endpoints.write_text(json.dumps({"models": [{"name": "small-0", "url": self.endpoint.url}]}),
                             encoding="utf-8")
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "replay", "--trace", str(trace), "--endpoints", str(endpoints),
            "--out-dir", str(directory / output_name), "--api-key-env", "REPLAY_TEST_KEY",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env=dict(os.environ, REPLAY_TEST_KEY="test-secret-never-log"),
            cwd=Path(__file__).resolve().parents[1])
        stdout, stderr = await proc.communicate()
        return proc.returncode, stdout, stderr

    async def test_cli_writes_complete_artifacts_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            code, stdout, stderr = await self.run_cli(d)
            self.assertEqual(code, 0, stderr)
            out = Path(d) / "run"
            manifest = json.loads((out / "manifest.json").read_text())
            rows = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
            self.assertTrue(manifest["complete"])
            self.assertEqual(manifest["ttft_slo_clock"], "scheduled_arrival")
            self.assertEqual(len(manifest["trace_sha256"]), 64)
            self.assertEqual(rows[0]["requested_max_tokens"], 8)
            original = (out / "requests.jsonl").read_bytes()
            for path in out.iterdir():
                self.assertNotIn(b"test-secret-never-log", path.read_bytes())
            code, _, _ = await self.run_cli(d)
            self.assertEqual(code, 2)
            self.assertEqual((out / "requests.jsonl").read_bytes(), original)

    async def test_cli_failure_still_writes_summary_and_returns_one(self):
        with tempfile.TemporaryDirectory() as d:
            code, _, stderr = await self.run_cli(d, "http-error")
            self.assertEqual(code, 1, stderr)
            summary = json.loads((Path(d) / "run" / "summary.json").read_text())
            self.assertEqual(summary["overall"]["status_counts"], {"http_error": 1})
            self.assertEqual(summary["overall"]["ttft_slo_attainment"], 0)


if __name__ == "__main__":
    unittest.main()
