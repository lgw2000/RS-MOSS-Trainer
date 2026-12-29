"""Rented containers: respect the container memory limit, not the server's total."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rs_moss import staging

GiB = 1 << 30


class HostMemoryTests(unittest.TestCase):
    def folder(self, **files):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, text in files.items():
            path = Path(tmp.name) / name.replace("__", "/").replace("_dot_", ".")
            path.parent.mkdir(exist_ok=True)
            path.write_text(str(text) + "\n")
        return Path(tmp.name)

    def test_version_2(self):
        stat = f"anon {20 * GiB}\ninactive_file {10 * GiB}\nactive_file 5"
        root = self.folder(memory_dot_max=64 * GiB, memory_dot_current=30 * GiB, memory_dot_stat=stat)
        self.assertEqual(staging._container_room(root), 44 * GiB)
        (root / "memory.max").write_text("max\n")
        self.assertIsNone(staging._container_room(root))

    def test_version_1(self):
        root = self.folder(memory__memory_dot_limit_in_bytes=48 * GiB, memory__memory_dot_usage_in_bytes=50 * GiB,
                           memory__memory_dot_stat=f"cache 1\ntotal_inactive_file {GiB}")
        self.assertEqual(staging._container_room(root), 0)

    def test_no_limit_files(self):
        self.assertIsNone(staging._container_room(self.folder()))

    def test_smaller_of_both(self):
        whole = staging.available()
        with patch.object(staging, "_container_room", return_value=None):
            free = staging.available()
        self.assertGreater(free, 0)
        self.assertLessEqual(whole, free * 1.05)
        with patch.object(staging, "_container_room", return_value=GiB // 8):
            self.assertEqual(staging.available(), GiB // 8)


if __name__ == "__main__":
    unittest.main()
