"""Exercise the comparison launcher without binding ports or starting servers."""

import hashlib
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual(model.runner_timeout(0), model.BUDGET + model.GRACE)
        self.assertEqual(model.runner_timeout(3600), 3600 + model.GRACE)
        self.assertGreater(model.GRACE, 3 * 60)
        # The job must not cut the nightly off before the script does.
        job = (model.ROOT / ".github/workflows/model-differential.yml").read_text()
        budget = int(re.search(r"--budget (\d+)", job)[1])
        whole, step = (60 * int(n) for n in re.findall(r"timeout-minutes: (\d+)", job))
        self.assertGreater(step, budget + model.GRACE)
        # An hour for the builds before it.
        self.assertGreaterEqual(whole, step + 60 * 60)
        self.assertNotIn("--budget", plan("--budget", "0"))
        self.assertEqual(plan("--scenario", "all"), ["--scenario", "all"])

    def test_a_timed_out_runner_can_clean_up_before_the_kill(self):
        with tempfile.TemporaryDirectory() as root:
            cleaned = Path(root) / "cleaned"
            runner = f"trap 'touch {cleaned}; exit 1' TERM; while :; do sleep 0.05; done"
            with self.assertRaises(subprocess.TimeoutExpired):
                model.supervise(["sh", "-c", runner], dict(os.environ), 0.5)
            self.assertTrue(cleaned.exists())

    def test_runner_owns_a_pinned_qdrant(self):
        command = model.runner_command(
            Path("runner"), Path("server"), Path("qdrant"), ["--seed", "5"]
        )
        qdrant = command.index("--qdrant-binary")
        self.assertTrue(Path(command[qdrant + 1]).is_absolute())
        self.assertEqual(command[command.index("--qdrant-commit") + 1], model.PIN)
        self.assertNotIn("--qdrant", command)
        self.assertEqual(command[-2:], ["--seed", "5"])
