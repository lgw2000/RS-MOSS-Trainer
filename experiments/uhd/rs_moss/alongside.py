"""Run a research program next to training without letting it take what the trainer needs.

    python -m rs_moss.alongside --vram 14 --ram 12 -- python my_test.py ...

tune.py --leave-vram N leaves N GiB of the card free. Two CUDA contexts sit in that room as well, the trainer's and the
program's, so a program may use N - 2 GiB. The command starts in its own session at a lower CPU priority, first in line
for the kernel's out-of-memory killer instead of the trainer, and is watched four times a second with everything it
starts: processes that leave its process group or session stay under this one (a child subreaper), so they are counted
and stopped too. All of them are killed, and this ends with exit code 137 while the training goes on, when

- their GPU memory goes over --vram GiB. The trainer is the biggest user of the card, and all the others share the room
  it leaves, so what the others use together counts too: inside containers nvidia-smi often shows process ids of
  another namespace. Where it lists no process at all, what the card uses beyond its use when the command started
  counts instead (the trainer growing after that counts as well, so start research once the training runs). Also when
  the card has less than --vram-floor GiB free;
- their resident memory goes over --ram GiB;
- the system has less than --floor GiB of RAM available, counted as the trainer counts it (the lower of MemAvailable
  and the room left under a container's memory limit). The trainer grows its pinned pages only while more than
  MOSS_GUARD (8 GiB) stays available, and stops with an error if that runs out in the middle of a step.

If this watcher is stopped (SIGTERM, SIGHUP, SIGQUIT, Ctrl-C), it kills the command first; if it is killed outright, the
kernel kills the command's first process.

A watch cannot stop a sudden allocation between two looks, so PyTorch programs should also cap themselves: the
fraction of the card for torch.cuda.set_per_process_memory_fraction, --vram less 1 GiB for the program's own CUDA context,
is in MOSS_ALONGSIDE_FRACTION, and limit() in this module applies it.
"""
import argparse
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .staging import available  # The trainer's own count of the RAM left, so --floor and its guard see one number.

GiB = 1 << 30
PR_SET_PDEATHSIG, PR_SET_CHILD_SUBREAPER = 1, 36


def limit():
    """Call at the start of a research program that uses PyTorch on the GPU."""
    fraction = os.environ.get("MOSS_ALONGSIDE_FRACTION")
    if fraction:
        import torch
        torch.cuda.set_per_process_memory_fraction(float(fraction))


def prctl(option, value):
    try:
        return ctypes.CDLL(None, use_errno=True).prctl(option, value, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def table():
    """{pid: (state, parent pid, process group)} of every process."""
    out = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                out[int(entry.name)] = (fields[0], int(fields[1]), int(fields[2]))
            except (OSError, IndexError, ValueError):
                continue
    return out


def descendants(root, skip=(), procs=None):
    """Processes under root, the dead ones not yet reaped included, but none of `skip` or under it: [(pid, state, group)]."""
    procs = table() if procs is None else procs
    children = {}
    for pid, (state, parent, pgid) in procs.items():
        children.setdefault(parent, []).append(pid)
    out, todo = [], [pid for pid in children.get(root, ()) if pid not in skip]
    while todo:
        pid = todo.pop()
        state, _, pgid = procs[pid]
        out.append((pid, state, pgid))
        todo += [c for c in children.get(pid, ()) if c not in skip]
    return out


def reap(me, skip):
    """Collect the dead orphans left to this process as their subreaper, none of `skip` (the command, which Popen waits for,
    and children this process had before)."""
    for pid, state, _ in descendants(me, skip):
        if state == "Z":
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass


def resident(pids):
    """Bytes of resident memory of the processes."""
    total = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) << 10
        except OSError:
            continue
    return total


def card(gpu):
    """({pid: bytes} of the processes nvidia-smi lists with their memory, free bytes, total bytes of the card), or None if
    it cannot be asked."""
    def ask(*query):
        done = subprocess.run(["nvidia-smi", "-i", str(gpu), *query, "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10)
        if done.returncode:
            raise OSError(done.stderr)
        return [line.split(",") for line in done.stdout.splitlines() if line.strip()]
    try:
        free, total = (int(v) << 20 for v in ask("--query-gpu=memory.free,memory.total")[0][:2])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None
    used = {}
    try:
        for row in ask("--query-compute-apps=pid,used_memory"):
            try:
                used[int(row[0])] = int(row[1]) << 20
            except (ValueError, IndexError):  # [N/A] where the driver does not say
                continue
    except (OSError, subprocess.TimeoutExpired):
        pass
    return used, free, total


def over(pids, limits, memory, gpu, before=None):
    """Why the program must stop, or None. before: bytes the card used when the command started."""
    if (rss := resident(pids)) > limits.ram * GiB:
        return f"RAM {rss / GiB:.1f} GiB > --ram {limits.ram:g}"
    if (left := memory()) < limits.floor * GiB:
        return f"the system has {left / GiB:.1f} GiB of RAM available < --floor {limits.floor:g}"
    if (seen := gpu()) is not None:
        used, free, total = seen
        mine = sum(used[p] for p in pids if p in used)
        others = sum(used.values()) - max(used.values()) if len(used) > 1 else 0  # all but the trainer
        grown = total - free - before if not used and before is not None else 0  # nothing listed: what the card took since
        if max(mine, others, grown) > limits.vram * GiB:
            return (f"VRAM {max(mine, others, grown) / GiB:.1f} GiB > --vram {limits.vram:g}"
                    + ("" if mine >= max(others, grown) else " (all but the biggest user)" if others >= grown
                       else " (what the card took since the command started; nvidia-smi lists no process here)"))
        if free < limits.vram_floor * GiB:
            return f"the card has {free / GiB:.2f} GiB free < --vram-floor {limits.vram_floor:g}"
    return None


def start():
    """In the child before it runs: lower priority, and the first the out-of-memory killer picks."""
    try:
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass


def stop_all(me, skip=()):
    """Kill everything under this process but `skip`, and every process group they are in but this one's own."""
    mine = os.getpgid(0)
    for _ in range(3):  # A process that forks while it is being killed leaves a child: look again.
        found = [(pid, pgid) for pid, state, pgid in descendants(me, skip) if state != "Z"]
        if not found:
            return
        for pgid in {pgid for _, pgid in found if pgid != mine}:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for pid, _ in found:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(0.05)


def watch(command, limits, memory=available, gpu=None, every=0.25):
    """Run the command under the limits. Returns its exit code, or 137 if it was stopped."""
    if gpu is None:
        gpu = lambda: card(limits.gpu)
    env = dict(os.environ)
    seen = gpu()
    if seen:
        env["MOSS_ALONGSIDE_FRACTION"] = f"{max(0.0, min(1.0, (limits.vram - 1) * GiB / seen[2])):.6f}"
    before = seen[2] - seen[1] if seen else None
    nice, me = limits.nice, os.getpid()
    prctl(PR_SET_CHILD_SUBREAPER, 1)  # What the command leaves behind becomes this process's child, so it stays watched.
    foreign = {pid for pid, _, _ in descendants(me)}  # Children this process already had are not the command's.

    def child():
        start()
        if nice:
            os.nice(nice)
        prctl(PR_SET_PDEATHSIG, signal.SIGKILL)  # Dies with this watcher, even if it is killed outright.
        if os.getppid() != me:
            os._exit(137)

    def ended(signum, frame):
        raise SystemExit(128 + signum)

    caught = {}
    for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
        try:
            caught[s] = signal.signal(s, ended)
        except ValueError:  # Not the main thread: nothing to catch there
            pass
    process, warned = None, False
    try:
        process = subprocess.Popen(command, env=env, start_new_session=True, preexec_fn=child)
        asked = 0.0
        while True:  # Until every process under this one has ended, the ones started in the background too.
            reap(me, foreign | {process.pid})
            pids = [pid for pid, state, _ in descendants(me, foreign) if state != "Z"]
            if process.poll() is not None and not pids:
                return process.returncode
            now, got = time.monotonic(), None
            if now - asked >= 1.0:  # nvidia-smi once a second is enough
                asked, got = now, gpu()
                if not warned and got is not None and not got[0]:
                    warned = True
                    print("rs_moss.alongside: nvidia-smi lists no process here, so --vram counts what the card took since the "
                          "command started. PyTorch programs should call rs_moss.alongside.limit()", file=sys.stderr, flush=True)
            reason = over(pids, limits, memory, lambda: got, before)
            if reason:
                print(f"rs_moss.alongside: stopped {command[0]}: {reason}. The training goes on", file=sys.stderr, flush=True)
                return 137
            time.sleep(every)
    finally:
        for s, old in caught.items():
            signal.signal(s, old)
        stop_all(me, foreign)
        if process is not None:
            process.wait()
        reap(me, foreign)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vram", type=float, required=True, metavar="GiB", help="GPU memory the program may use: --leave-vram minus 2")
    p.add_argument("--ram", type=float, default=12, metavar="GiB", help="Resident memory the program may use (default 12)")
    p.add_argument("--floor", type=float, default=12, metavar="GiB",
                   help="Stop it when the system has less RAM available than this (default 12, above the trainer's 8)")
    p.add_argument("--vram-floor", type=float, default=0.5, metavar="GiB",
                   help="Where its GPU memory cannot be seen: stop it when the card has less free (default 0.5)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--nice", type=int, default=10, help="Lower CPU priority, so the trainer's image loading comes first (default 10)")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        p.error("give the command after --")
    if min(a.vram, a.ram, a.floor, a.vram_floor) < 0:
        p.error("limits must not be negative")
    return watch(command, a)


if __name__ == "__main__":
    sys.exit(main())
