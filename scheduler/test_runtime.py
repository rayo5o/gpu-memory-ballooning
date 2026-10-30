"""筆電上檢查休眠決策與每張卡的請求佇列。不需要 GPU。"""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from scheduler import GPU, Model, Request, place_models
from scheduler.runtime import GpuQueue, RecordingEngine, VllmEngine, apply_power, power_plan


def model(name, demand=1, weight=10, current=None, group=None):
    return Model(name, weight, demand, 1, 1, current, group)


class PowerTests(unittest.TestCase):
    def test_models_already_on_target_wake(self):
        models = [model("a", current=0), model("b", current=1)]
        plan = place_models(models, [GPU(0, 100), GPU(1, 100)])
        power = power_plan(models, plan)
        self.assertEqual(power.wake, ("a", "b"))
        self.assertEqual(power.sleep, ())
        self.assertEqual(power.pending_migration, ())

    def test_unplaced_model_sleeps(self):
        models = [model("big", weight=90), model("other", weight=90)]
        plan = place_models(models, [GPU(0, 100)])
        power = power_plan(models, plan)
        self.assertEqual(power.wake, ("big",))
        self.assertEqual(power.sleep, ("other",))

    def test_incomplete_shard_group_is_not_half_awake(self):
        models = [model("s0", weight=60, group="tp"), model("s1", weight=60, group="tp")]
        plan = place_models(models, [GPU(0, 100)])
        self.assertIn("s1", plan.unplaced)
        power = power_plan(models, plan)
        self.assertEqual(power.hold, ("s0", "s1"))
        self.assertEqual(power.wake, ())
        self.assertEqual(power.sleep, ("s0", "s1"))

    def test_migration_is_not_treated_as_done(self):
        # a 先佔住 GPU 0，b 目前也在 0，但放到 1 比較不擠。門檻 0 就會建議搬走。
        models = [model("a", demand=10, current=0), model("b", demand=1, current=0)]
        plan = place_models(models, [GPU(0, 100), GPU(1, 100)])
        self.assertEqual(plan.migrations, (("b", 0, 1),))
        power = power_plan(models, plan)
        self.assertEqual(power.wake, ("a",))
        self.assertEqual(power.sleep, ())
        self.assertEqual(power.pending_migration, (("b", 0, 1),))

    def test_apply_calls_sleep_before_wake(self):
        engines = {"a": RecordingEngine(), "b": RecordingEngine()}
        models = [model("a", current=0), model("b", weight=90)]
        plan = place_models(models, [GPU(0, 100)])
        apply_power(engines, power_plan(models, plan))
        self.assertEqual(engines["b"].calls, ["sleep"])
        self.assertEqual(engines["a"].calls, ["wake"])


class QueueTests(unittest.TestCase):
    def test_accepted_requests_are_not_dispatched_again(self):
        queue = GpuQueue()
        queue.add(Request("long", "m", 0, 6, 1, 6))
        queue.add(Request("short", "m", 0, 2, 1, 6))
        first = queue.dispatch(0)
        self.assertEqual([item.request_id for item in first.accepted], ["short"])
        self.assertEqual([item.request_id for item in first.deferred], ["long"])
        self.assertEqual(queue.events[0]["request_id"], "long")
        self.assertEqual(queue.events[0]["action"], "deferred")
        second = queue.dispatch(0)
        self.assertNotIn("short", [item.request_id for item in second.accepted])
        self.assertEqual([item.request_id for item in queue.pending], ["long"])


class VllmHttpTests(unittest.TestCase):
    def test_sleep_and_wake_post_to_vllm_paths(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(self.path)
                body = json.dumps({"ok": True}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            engine = VllmEngine(f"http://127.0.0.1:{port}")
            engine.sleep()
            engine.wake()
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(seen, ["/sleep?level=1", "/wake_up"])


if __name__ == "__main__":
    unittest.main()
