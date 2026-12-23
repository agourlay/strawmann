"""The doctor's verdict names what each dataset still needs."""

import json
import unittest
from unittest import mock

import doctor


def row(name, state="complete", **extra):
    return {"name": name, "status": "available", "state": state, "on_disk_bytes": 1,
            "declared_bytes": 1, "files_present": 1, "files_total": 1, **extra}


class DatasetVerdictTests(unittest.TestCase):
    def verdict(self, *rows):
        listed = json.dumps({"root": "/r", "datasets": list(rows)})
        with mock.patch.object(doctor, "run", return_value=(0, listed)):
            datasets = doctor.section_datasets(quick=True)
        others = [doctor.Section("Toolchain"), doctor.Section("Build artifacts")]
        return datasets, "\n".join(doctor.verdict([*others, datasets], {}, quick=True))

    def test_only_a_missing_download_asks_for_a_fetch(self):
        for state in ("not fetched", "partial"):
            _, text = self.verdict(row("a", state))
            self.assertIn("not fetched", text)
            self.assertNotIn("not ready", text)
        _, text = self.verdict(row("a"))
        self.assertNotIn("Some datasets", text)

    def test_a_fetched_dataset_that_is_not_ready_names_its_own_command(self):
        for extra, hint in (({"not_extracted": 2}, "datasets.py extract a"),
                            ({"unbuilt": "bench/harness/industrial.py"},
                             "bench/harness/industrial.py")):
            section, text = self.verdict(row("a", **extra))
            self.assertIn(hint, [i.hint for i in section.items])
            self.assertIn("not ready", text)
            self.assertNotIn("not fetched", text)


if __name__ == "__main__":
    unittest.main()
