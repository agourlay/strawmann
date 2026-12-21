"""Exercise the comparison launcher without binding ports or starting servers."""

import hashlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import model_differential as model


class ComparisonTests(unittest.TestCase):
    def test_digest_identifies_builds_at_the_same_revision(self):
        with tempfile.TemporaryDirectory() as root:
            binary = Path(root) / "server"
            contents = b"a" * (1024 * 1024) + b"b"
            binary.write_bytes(contents)
            before = model.digest(binary)
            self.assertEqual(before, hashlib.sha256(contents).hexdigest())
            binary.write_bytes(contents[:-1] + b"c")
            self.assertNotEqual(before, model.digest(binary))

    def test_seed_campaign_runs_for_a_budget_under_the_runner_timeout(self):
        def plan(*argv):
            args = model.arguments().parse_args(["--qdrant-binary", "q", *argv])
            return model.plan(args, 5)

        self.assertEqual(plan()[-2:], ["--budget", str(model.BUDGET)])
        self.assertLess(model.BUDGET + 3 * 60, model.RUNNER_TIMEOUT)
        self.assertNotIn("--budget", plan("--budget", "0"))
        self.assertEqual(plan("--scenario", "all"), ["--scenario", "all"])

    def test_wrong_revision_aborts_before_trials(self):
        process = Mock()
        process.poll.return_value = None
        with patch.object(model.urllib.request, "build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(b'{"commit":"wrong"}')
            with self.assertRaisesRegex(RuntimeError, "Expected Qdrant"):
                model.ready(process, 1234)

    def test_failed_campaign_is_disposable_even_if_shutdown_times_out(self):
        overrides = {
            "QDRANT__CLUSTER__ENABLED": "true",
            "QDRANT__STORAGE__STORAGE_PATH": "/persistent",
            "QDRANT__SERVICE__HOST": "0.0.0.0",
        }
        with (
            patch.dict(os.environ, overrides),
            patch.object(model, "ports", return_value=(1234, 1235)),
            patch.object(model, "ready"),
            patch.object(model.subprocess, "Popen") as start,
        ):
            process = start.return_value.__enter__.return_value
            process.wait.side_effect = [subprocess.TimeoutExpired("qdrant", 10), 0]
            with (
                self.assertRaisesRegex(RuntimeError, "trial failed"),
                model.reference(Path("qdrant")) as url,
            ):
                self.assertEqual(url, "http://127.0.0.1:1235")
                args = start.call_args.kwargs
                root = Path(args["cwd"])
                env = args["env"]
                self.assertNotIn("QDRANT__CLUSTER__ENABLED", env)
                self.assertEqual(env["QDRANT__SERVICE__HOST"], "127.0.0.1")
                for key in ["STORAGE_PATH", "SNAPSHOTS_PATH"]:
                    directory = (root / env[f"QDRANT__STORAGE__{key}"]).resolve()
                    self.assertEqual(directory.parent, root.resolve())
                    directory.mkdir()
                raise RuntimeError("trial failed")
            process.terminate.assert_called_once_with()
            process.kill.assert_called_once_with()
            self.assertFalse(root.exists())
