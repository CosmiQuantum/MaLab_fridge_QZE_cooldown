import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.analyze_overnight_ramsey import publish


@unittest.skipUnless(sys.platform == "win32", "Requires Windows file sharing semantics")
class RamseyLiveExportTest(unittest.TestCase):
    def test_reader_can_hold_an_export_across_multiple_batches(self):
        rows = [
            dict(row="M1", epoch=1700000000 + i * 30, offset_MHz=i * 0.01,
                 uncertainty_MHz=0.001)
            for i in range(4)
        ]
        for locked_name, other_name in [
            ("ramsey_offsets.png", "ramsey_offsets.csv"),
            ("ramsey_offsets.csv", "ramsey_offsets.png"),
        ]:
            with self.subTest(locked_name=locked_name), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                locked = folder / locked_name
                other = folder / other_name
                publish(folder, rows[:1])
                initial = locked.read_bytes()
                with locked.open("rb") as viewer:
                    for count in (2, 3):
                        previous = other.read_bytes()
                        publish(folder, rows[:count])
                        self.assertNotEqual(other.read_bytes(), previous)
                        self.assertEqual(locked.read_bytes(), initial)
                    self.assertEqual(viewer.read(), initial)
                publish(folder, rows)
                self.assertNotEqual(locked.read_bytes(), initial)
                with (folder / "ramsey_offsets.csv").open(newline="") as stream:
                    exported = list(csv.DictReader(stream))
                self.assertEqual([int(r["epoch"]) for r in exported],
                                 [r["epoch"] for r in rows])
