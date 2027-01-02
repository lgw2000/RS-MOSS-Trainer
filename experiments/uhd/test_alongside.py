"""rs_moss.alongside stops a research program before it takes what the trainer needs."""
from argparse import Namespace
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from rs_moss import alongside, staging

GiB = alongside.GiB
CARD = 96 * GiB


def alive(pid):
    """Running, not just dead and waiting to be collected."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    if state == "Z":
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        return False
    return True


def left():
    """Processes still running under this test."""
    return [pid for pid, state, _ in alongside.descendants(os.getpid()) if state != "Z"]


def limits(**kw):
    return Namespace(**dict(dict(vram=14, ram=12, floor=12, vram_floor=0.5, gpu=0, nice=0), **kw))


class AlongsideTests(unittest.TestCase):
    def run_python(self, code, memory=lambda: 100 * GiB, gpu=lambda: None, **kw):
        return alongside.watch([sys.executable, "-c", code], limits(**kw), memory=memory, gpu=gpu, every=0.05)

    def test_passes_the_exit_code(self):
        self.assertEqual(self.run_python("raise SystemExit(5)"), 5)
        self.assertEqual(self.run_python("pass"), 0)

    def test_stops_on_its_own_ram(self):
        code = "import time\nx = bytearray(400 << 20)\nx[::4096] = b'1' * len(x[::4096])\ntime.sleep(30)"
        self.assertEqual(self.run_python(code, ram=0.2), 137)

    def test_stops_when_the_system_runs_low(self):
        self.assertEqual(self.run_python("import time; time.sleep(30)", memory=lambda: 10 * GiB), 137)

    def test_stops_on_vram(self):
        def gpu():  # nvidia-smi sees the program's processes
            return {pid: 15 * GiB for pid in left()}, 20 * GiB, CARD

        self.assertEqual(self.run_python("import time; time.sleep(30)", gpu=gpu), 137)
        # Inside a container nvidia-smi shows other process ids: the free memory of the card decides.
        self.assertEqual(self.run_python("import time; time.sleep(30)", gpu=lambda: ({12345: 1}, GiB // 4, CARD)), 137)
        self.assertEqual(self.run_python("pass", gpu=lambda: ({12345: 1}, 2 * GiB, CARD)), 0)
        # The trainer and this program under ids of another namespace: all but the biggest user count
        self.assertEqual(self.run_python("import time; time.sleep(30)", gpu=lambda: ({1: 70 * GiB, 2: 15 * GiB}, 10 * GiB, CARD)), 137)
        self.assertEqual(self.run_python("pass", gpu=lambda: ({1: 70 * GiB, 2: 10 * GiB}, 14 * GiB, CARD)), 0)

    def test_no_process_listed(self):
        # Where nvidia-smi lists nothing ([N/A], or another process namespace), what the card took since the start counts.
        self.assertEqual(self.run_python("pass", gpu=lambda: ({}, 14 * GiB, CARD)), 0)
        looks = iter([({}, 40 * GiB, CARD)] + [({}, 20 * GiB, CARD)] * 10000)
        self.assertEqual(self.run_python("import time; time.sleep(30)", gpu=looks.__next__), 137)
        looks = iter([({}, 40 * GiB, CARD)] + [({}, 30 * GiB, CARD)] * 10000)  # 10 GiB more: under --vram 14
        self.assertEqual(self.run_python("import time; time.sleep(1)", gpu=looks.__next__), 0)

    def test_background_children_are_watched_and_stopped(self):
        # The command ends at once, but the child it left keeps running: it is watched, and stopped with the rest.
        code = "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])"
        self.assertEqual(self.run_python(code, memory=iter([100 * GiB] * 3 + [GiB] * 1000).__next__), 137)
        self.assertEqual(left(), [])

    def test_children_that_leave_the_group_are_counted(self):
        # A child in a session of its own (setsid, timeout, torchrun workers): its memory counts, and it is stopped too.
        hog = "import time; x = bytearray(400 << 20); x[::4096] = b'1' * len(x[::4096]); time.sleep(30)"
        code = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {hog!r}], start_new_session=True)"
        self.assertEqual(self.run_python(code, ram=0.2), 137)
        self.assertEqual(left(), [])
        code = f"import subprocess, sys; subprocess.Popen(['setsid', sys.executable, '-c', {hog!r}]).wait()"
        self.assertEqual(self.run_python(code, ram=0.2), 137)
        self.assertEqual(left(), [])

    def test_stopping_the_watcher_stops_the_program(self):
        for how in (signal.SIGTERM, signal.SIGHUP, signal.SIGKILL):
            with tempfile.TemporaryDirectory() as tmp:
                pid_file = Path(tmp) / "pid"
                code = f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
                watcher = subprocess.Popen([sys.executable, "-m", "rs_moss.alongside", "--vram", "14", "--floor", "0", "--",
                                            sys.executable, "-c", code], stderr=subprocess.DEVNULL)
                for _ in range(200):
                    if pid_file.is_file() and pid_file.read_text():
                        break
                    time.sleep(0.05)
                program = int(pid_file.read_text())
                self.assertTrue(alive(program))
                watcher.send_signal(how)
                watcher.wait(timeout=10)
                for _ in range(100):  # SIGKILL leaves it to the kernel (the parent-death signal): give it a moment
                    if not alive(program):
                        break
                    time.sleep(0.05)
                self.assertFalse(alive(program), how)

    def test_floor_reads_the_trainer_count(self):
        # Inside a container, /proc/meminfo shows the whole server: the floor reads what the trainer's guard reads.
        self.assertIs(alongside.available, staging.available)

    def test_card(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "nvidia-smi"
            for apps, want in (("11, 70000\n22, 15000\n", {11: 70000 << 20, 22: 15000 << 20}), ("11, [N/A]\n", {}), ("", {})):
                fake.write_text(f"#!/bin/sh\ncase \"$*\" in *compute-apps*) printf '{apps}';; *) echo 12000, 97887;; esac\n")
                fake.chmod(0o755)
                with patch.dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}"):
                    self.assertEqual(alongside.card(0), (want, 12000 << 20, 97887 << 20))
            fake.write_text("#!/bin/sh\nexit 9\n")
            with patch.dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}"):
                self.assertIsNone(alongside.card(0))

    def test_command_line(self):
        with self.assertRaises(SystemExit):
            alongside.main(["--vram", "14"])
        done = subprocess.run([sys.executable, "-m", "rs_moss.alongside", "--vram", "14", "--floor", "0", "--nice", "5", "--",
                               sys.executable, "-c", "import os; print(os.nice(0), open('/proc/self/oom_score_adj').read())"],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        nice, adj = map(int, done.stdout.split()[-2:])
        self.assertGreaterEqual(nice, 5)
        self.assertEqual(adj, 1000)  # The out-of-memory killer takes it before the trainer


if __name__ == "__main__":
    unittest.main()
