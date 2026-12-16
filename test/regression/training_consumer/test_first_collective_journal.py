"""A failure stays diagnosable without relaxing the two-rank success gate."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import first_collective as gate


class FailureJournal(unittest.TestCase):
    def test_complete_checks_do_not_hide_a_failed_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for rank in range(2):
                rows = [dict(event="start", backend="gloo", device="cpu", rank=rank),
                        dict(event="opening")]
                for count in (8, 2048):
                    for repeat in range(5):
                        for op in ("all_reduce", "all_gather"):
                            for event in ("enter", "checked"):
                                rows.append(dict(event=event, op=op, count=count, repeat=repeat))
                rows.extend([dict(event="closing"), dict(event="closed")])
                (dest / f"rank-{rank}.jsonl").write_text("\n".join(map(json.dumps, rows)))
            self.assertTrue(gate.verify(dest, 0)["launcher_exit_verified"])
            self.assertFalse(gate.verify(dest)["launcher_exit_verified"])
            with self.assertRaisesRegex(ValueError, "launcher exited 1"):
                gate.verify(dest, 1)

    def test_failure_is_synced_before_teardown(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with patch.dict("os.environ", RANK="0", LOCAL_RANK="0", WORLD_SIZE="2"), \
                 patch.object(gate.dist, "init_process_group"), \
                 patch.object(gate.dist, "destroy_process_group"), \
                 patch.object(gate.dist, "all_reduce", side_effect=RuntimeError(
                     "private machine: error code= 702, vendor information")):
                with self.assertRaises(RuntimeError):
                    gate.run(dest, "gloo")
            log = (dest / "rank-0.jsonl").read_text()
            rows = [json.loads(line) for line in log.splitlines()]
            self.assertGreater(rows[-2].pop("host_duration_ns"), 0)
            self.assertEqual(rows[-2], {"event": "failed", "stage": "collective",
                                        "error": "RuntimeError", "vendor_code": 702,
                                        "rank": 0, "group": "world", "group_seq": 0, "bytes": 32,
                                        "op": "all_reduce", "count": 8, "repeat": 0})
            self.assertEqual(rows[-1]["event"], "closing")
            self.assertNotIn("private machine", log)
            with self.assertRaises(ValueError):
                gate.verify(dest)

    def test_init_failure_does_not_claim_an_operation(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            with patch.dict("os.environ", RANK="1", LOCAL_RANK="1", WORLD_SIZE="2"), \
                 patch.object(gate.dist, "init_process_group", side_effect=OSError("setup")):
                with self.assertRaises(OSError):
                    gate.run(dest, "gloo")
            last = json.loads((dest / "rank-1.jsonl").read_text().splitlines()[-1])
            self.assertEqual(last, {"event": "failed", "stage": "init",
                                    "error": "OSError", "vendor_code": None})


if __name__ == "__main__":
    unittest.main()
