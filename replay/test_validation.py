"""功能驗收必須能識別不完整或被成功 summary 掩蓋的原始結果。"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "experiments/replay-smoke/check.py"
spec = importlib.util.spec_from_file_location("replay_smoke_check", CHECK)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "experiments/replay-smoke/run.py"), "--backend", "mock",
             "--out-dir", str(cls.root / "mock")], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
            timeout=45,
        )
        if proc.returncode:
            raise RuntimeError(proc.stdout + proc.stderr)
        cls.original = {p: p.read_bytes() for p in cls.root.rglob("*") if p.is_file()}

    def setUp(self):
        for path, data in self.original.items():
            path.write_bytes(data)

    def records(self):
        path = self.root / "mock/round-1/requests.jsonl"
        return path, [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def save(self, path, rows):
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    def test_real_cli_mock_artifacts_pass(self):
        self.assertEqual(checker.validate(self.root, ("mock",)), [])

    def test_missing_request_fails_even_with_success_summary(self):
        path, rows = self.records()
        self.save(path, rows[:-1])
        self.assertTrue(any("請求遺失" in e for e in checker.validate(self.root, ("mock",))))

    def test_wrong_model_fails(self):
        path, rows = self.records()
        rows[0]["model"] = "wrong-model"
        self.save(path, rows)
        self.assertTrue(any("模型路由不符" in e for e in checker.validate(self.root, ("mock",))))

    def test_hidden_failure_or_missing_tpot_fails(self):
        path, rows = self.records()
        rows[0]["status"] = "timeout"
        rows[1]["tpot_s"] = None
        self.save(path, rows)
        errors = checker.validate(self.root, ("mock",))
        self.assertTrue(any("請求未成功" in e for e in errors))
        self.assertTrue(any("延遲缺失" in e for e in errors))

    def test_modified_trace_hash_fails(self):
        path = self.root / "mock/round-1/manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["trace_sha256"] = "0" * 64
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertTrue(any("流量檔 hash 不符" in e for e in checker.validate(self.root, ("mock",))))

    def test_mock_does_not_satisfy_gpu_validation(self):
        self.assertTrue(any("gpu" in e for e in checker.validate(self.root)))


if __name__ == "__main__":
    unittest.main()
