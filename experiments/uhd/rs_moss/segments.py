"""Short epochs of --stop-every-rounds: which run comes next, and the state it continues from.

    python -m rs_moss.segments RUNS NAME [LOGS [BYTES [CODE]]]

train.sh asks this every time it starts. It prints, quoted for the shell, the label of the next run, --short-epoch and,
after the first short epoch, --resume and the state to continue from. The first run is NAME; the next ones are NAME_e02,
NAME_e03, ... (the short epoch that run trains). A run that stopped left stopped.json in its folder. A run that was cut off
continues from its newest complete state under the same number with a letter: NAME_e01b, NAME_e03b, NAME_e03c, ... A run
that ended the training left finished.json; then nothing is printed and the exit code is 3. When the chain cannot go on
(a state it needs, or the folder or stopped.json of a run that stopped, is gone, the disk has less than BYTES free for the
next run's saves, or the code in the parent folder of LOGS is not the code whose digest CODE is), the reason goes to
stderr and the exit code is 1.

RUNS/NAME.chain.json keeps every label handed out, every stop seen, the planned stops and the end of the training, so a
run folder or stopped.json lost later is noticed, and a lost log does not stop the chain. Only the state the next run
starts from must exist. Older stop states can be deleted to free disk; the run folders, their stopped.json and
NAME.chain.json must stay until the training has finished.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import string
import sys

FINAL = "moss_lora.safetensors"
DONE = "finished.json"  # train.py writes it once the training has ended and the final LoRA is saved.
PLANNED = "stop_at.json"  # train.py writes the step a run will stop at, and every planned stop, when it starts.
MARK = "--stop-every-rounds: stopped at step"  # train.py prints it once stopped.json is written.
CODE = ("train.py", "run.sh", "tiled_dataset.py", "bootstrap.py", "moss.patch", "rs_moss", "rs_packets", ".runtime")
KINDS = {".py", ".sh", ".cu", ".cuh", ".cpp", ".h", ".patch", ".npy", ".npz"}


class Finished(Exception):
    pass


def labels_of(name, epoch):
    """The first run of the short epoch, then its retries. Every retry has _eNN, as no name may end (tune.py refuses it)."""
    base = name if epoch == 1 else f"{name}_e{epoch:02d}"
    return [base] + [f"{name}_e{epoch:02d}{letter}" for letter in string.ascii_lowercase[1:]]


def epoch_of(name, label):
    """The short epoch of a run of this name, or None if the label is not one."""
    found = re.fullmatch(re.escape(name) + r"(?:_e(\d{2})[b-z]?)?", label)
    return None if found is None else int(found[1] or 1)


def exists(runs, logs, label):
    return (runs / label).exists() or (logs / f"{label}.log").exists()


def stopped_by_log(logs, label):
    try:
        return MARK in (logs / f"{label}.log").read_text(errors="replace")
    except OSError:
        return False


def runs_of(runs, logs, name):
    """Folders and logs of earlier runs of this name, in any short epoch."""
    found = [p for p in (runs.iterdir() if runs.is_dir() else ()) if p.is_dir() and epoch_of(name, p.name)]
    found += [p for p in (logs.iterdir() if logs.is_dir() else ()) if p.suffix == ".log" and epoch_of(name, p.stem)]
    return sorted(found)


def taken(runs, logs, name):
    """What an earlier training of this name left: a new run of the name would join its chain."""
    return runs_of(runs, logs, name) + [p for p in [chain(runs, name)] if p.exists()]


def chain(runs, name):
    return runs / f"{name}.chain.json"


def read_chain(path):
    try:
        record = json.loads(path.read_text()) if path.is_file() else {}
        if not isinstance(record, dict) or not all(isinstance(record.get(k, {}), dict) for k in ("stopped", "plan")):
            raise ValueError("not a record of a chain")
        return dict(record, stopped=dict(record.get("stopped", {})), handed=list(record.get("handed", [])))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError(f"{path} cannot be read: {exc!r}") from None


def planned(runs, logs, name, record):
    """The stops train.py plans, {"stops": [[step, rounds done], ...], "of": rounds}, from the record or any run of the
    chain. The same in every run, as the schedule may not change."""
    if record.get("plan"):
        return record["plan"]
    for folder in runs_of(runs, logs, name):
        try:
            found = json.loads((folder / PLANNED).read_text())
            return dict(stops=[list(s) for s in found["stops"]], of=found["of"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def tried(runs, logs, name, record=None, plan=None):
    """([(label, folder, short epoch)] of the runs that exist, in order; the label of the next run; its short epoch)."""
    handed = set((record or {}).get("handed", []))
    used_by = lambda label: exists(runs, logs, label) or label in handed
    out, epoch = [], 1
    later = {epoch_of(name, p.name if p.is_dir() else p.stem) for p in runs_of(runs, logs, name)}
    later |= {epoch_of(name, label) for label in handed}
    while True:
        labels = labels_of(name, epoch)
        used = [label for label in labels if used_by(label)]
        if not used:
            if any(e > epoch for e in later if e):  # Training this short epoch again would throw the later ones away
                raise RuntimeError(f"Every run of short epoch {epoch} is missing, but later short epochs have runs. "
                                   "Keep the run folders and their stopped.json until the training has finished")
            return out, labels[0], epoch
        if used != labels[:len(used)]:
            raise RuntimeError(f"Runs of short epoch {epoch} are missing before {used[-1]}: keep every run folder")
        for label in used:  # A run that stopped is where the chain goes on from. Losing it would train a short epoch again.
            if not (runs / label / "stopped.json").is_file() and stopped_by_log(logs, label):
                raise RuntimeError(f"{label} stopped (its log says so), but {runs / label / 'stopped.json'} is gone. "
                                   "Keep the run folders and their stopped.json until the training has finished")
        for label in used[:-1]:  # Else the later one went on from the stop and trained the next short epoch
            if (runs / label / "stopped.json").is_file():
                raise RuntimeError(f"{label} stopped, but {used[-1]}, a later run of short epoch {epoch}, exists too. "
                                   "Two runs of the chain ran at once. Tell the user before anything is deleted")
        out += [(label, runs / label, epoch) for label in used]
        if len(used) == len(labels):
            raise RuntimeError(f"Every label of short epoch {epoch} is taken")
        if not (runs / used[-1] / "stopped.json").is_file() and not recover(runs / used[-1], plan, epoch):
            if any(used_by(label) for label in labels_of(name, epoch + 1)):
                raise RuntimeError(f"{runs / used[-1] / 'stopped.json'} is missing, but short epoch {epoch + 1} has runs. "
                                   "Keep the run folders and their stopped.json until the training has finished")
            return out, labels[len(used)], epoch
        epoch += 1


def newest_state(folder):
    states = sorted(p for p in folder.glob("moss_lora-step????????-state") if (p / "train_state.json").is_file())
    return states[-1] if states else None


def write(path, value):
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(partial, path)


def whole(path):
    """Whether a .safetensors file was written to its end: the header reads and the file ends where its last tensor does."""
    try:
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(size)) if 2 <= size <= 100 << 20 else None
        end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
        return path.stat().st_size == 8 + size + end
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError):
        return False


def recover(folder, plan=None, epoch=None):
    """A run that saved the state of its stop but ended before writing stopped.json: write it as train.py would have.
    The stop is the one the folder's stop_at.json plans, or else the chain's plan for this short epoch. Returns the path,
    or None if the run did not get that far."""
    try:
        found = json.loads((folder / PLANNED).read_text())
        step, rounds, of = found["step"], found["rounds"], found["of"]
    except (OSError, ValueError, KeyError, TypeError):
        if not plan or not epoch or epoch > len(plan["stops"]):
            return None
        (step, rounds), of = plan["stops"][epoch - 1], plan["of"]
    newest = newest_state(folder)
    if newest is None or int(newest.name[14:22]) != step:
        return None
    lora = folder / f"moss_lora-step{step:08d}.safetensors"
    there = lora.is_file()
    write(folder / "stopped.json", dict(step=step, rounds=rounds, of=of, lora=str(lora) if there else None, state=str(newest)))
    print(f"{folder.name} saved its stop at step {step} but ended before writing stopped.json. Written now"
          + ("" if there else f". The LoRA of this stop ({lora.name}) is missing; the state holds the same weights"),
          file=sys.stderr)
    return folder / "stopped.json"


def following(runs, logs, name):
    """(label, state or None, short epoch) of the next run."""
    record = read_chain(chain(runs, name))
    if record.get("finished"):  # Also once the run folders have gone
        raise Finished(f"The training has finished: {record['finished']}")
    plan = planned(runs, logs, name, record)
    done, label, epoch = tried(runs, logs, name, record, plan)
    if done and not (last := done[-1][1] / DONE).is_file() and not (done[-1][1] / PLANNED).exists() and whole(done[-1][1] / FINAL):
        write(last, dict(lora=str(done[-1][1] / FINAL)))  # The last run had no stop and saved its final LoRA
        print(f"{done[-1][0]} saved its final LoRA but ended before writing {DONE}. Written now", file=sys.stderr)
    for _, folder, _ in done:
        if (folder / DONE).is_file():
            if not whole(folder / FINAL):
                raise RuntimeError(f"{folder / DONE} says the training has finished, but {folder / FINAL} is missing or "
                                   "not whole. Tell the user")
            write(chain(runs, name), dict(record, finished=str(folder / FINAL)))
            raise Finished(f"The training has finished: {folder / FINAL}")
    seen = record["stopped"]
    for old in seen:  # The logs live with the code, not on the volume: this notices a lost run all the same
        if not (runs / old / "stopped.json").is_file():
            raise RuntimeError(f"{old} stopped at step {seen[old]} ({chain(runs, name)}), but {runs / old / 'stopped.json'} "
                               "is gone. Keep the run folders and their stopped.json until the training has finished")
    state, source, stops = None, None, {}
    for run, folder, _ in done:  # Walk forward: each run starts from where the one before it got to.
        stopped = folder / "stopped.json"
        if stopped.is_file():
            try:
                info = json.loads(stopped.read_text())
                state, source, stops[run] = Path(info["state"]), stopped, info["step"]
            except (ValueError, KeyError, TypeError) as exc:
                raise RuntimeError(f"{stopped} cannot be read: {exc!r}") from None
        else:
            newest = newest_state(folder)  # Cut off. Nothing saved means it starts again from the same place
            state, source = (newest, folder) if newest else (state, source)
    # Only the state the next run starts from has to exist: older stop states may have been deleted to free disk.
    if state is not None and not (state / "train_state.json").is_file():
        raise RuntimeError(f"The state to continue from is missing: {state} (named by {source})")
    if epoch > 1 and state is None:
        raise RuntimeError(f"No state to continue short epoch {epoch} from")
    if stops.keys() - seen.keys() or plan and not record.get("plan"):
        write(chain(runs, name), dict(record, stopped=seen | stops, **({"plan": plan} if plan else {})))
    return label, state, epoch


def code_digest(root):
    """The code a run trains with, as it is on the disk: the trainer, its modules and the sd-scripts trees. Built files
    and caches are left out."""
    digest = hashlib.sha256()
    for top in CODE:
        path = root / top
        files = [path] if path.is_file() else sorted(
            p for p in path.rglob("*") if p.is_file() and (p.suffix in KINDS or p.name == "revision")
            and not {"build", "__pycache__"} & set(p.relative_to(root).parts)) if path.is_dir() else []
        for f in files:
            digest.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


def main(argv):
    runs, name = Path(argv[1]), argv[2]
    logs = Path(argv[3]) if len(argv) > 3 else Path(__file__).resolve().parents[1] / "logs"
    need = float(argv[4]) if len(argv) > 4 else 0
    if len(argv) > 5 and (now := code_digest(logs.parent)) != argv[5]:
        print(f"Cannot continue: the training code in {logs.parent} is not the code train.sh was written for ({now}, not "
              f"{argv[5]}). See git status and git diff there. Put it back, or run the CPU checks and then tune.py with the "
              "same command and --continue (STYLE_3K.md)", file=sys.stderr)
        return 1
    try:
        label, state, epoch = following(runs, logs, name)
    except Finished as done:
        print(done, file=sys.stderr)
        return 3
    except RuntimeError as exc:
        print(f"Cannot continue: {exc}", file=sys.stderr)
        return 1
    if (free := shutil.disk_usage(runs).free) < need:  # Else it fails at a save, an hour or more later
        print(f"Cannot continue: {runs} has {free / 1e9:.0f} GB free, and the next short epoch saves about {need / 1e9:.0f} GB. "
              "Free some disk first (older stop states may go, once the user agrees)", file=sys.stderr)
        return 1
    try:  # Before it starts: a run that leaves nothing, or only a log that is lost later, still used its label
        record = read_chain(chain(runs, name))
        write(chain(runs, name), dict(record, handed=[*record["handed"], label]))
    except (OSError, RuntimeError) as exc:
        print(f"Cannot continue: {exc}", file=sys.stderr)
        return 1
    print(shlex.join([label, "--short-epoch", str(epoch), *(["--resume", str(state)] if state else [])]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
