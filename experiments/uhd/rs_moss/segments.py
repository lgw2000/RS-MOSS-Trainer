"""Short epochs of --stop-every-rounds: which run comes next, and the state it continues from.

    python -m rs_moss.segments RUNS NAME [LOGS [BYTES]]

train.sh asks this every time it starts. It prints, quoted for the shell, the label of the next run and, after the first
short epoch, --resume and the state to continue from. The first run is NAME; the next ones are NAME_e02, NAME_e03, ...
(the short epoch that run trains). A run that stopped left stopped.json in its folder. A run that was cut off continues
from its newest complete state under the same number with a letter: NAME_e01b, NAME_e03b, NAME_e03c, ... A run that
ended the training left finished.json; then nothing is printed and the exit code is 3. When the chain cannot go on (a
state it needs, or the folder or stopped.json of a run that stopped, is gone, or the disk has less than BYTES free for
the next run's saves), the reason goes to stderr and the exit code is 1.

Every stop it has seen is kept in RUNS/NAME.chain.json, so a run folder lost later is noticed even without the logs.
Only the state the next run starts from must exist. Older stop states can be deleted to free disk; the run folders,
their stopped.json, NAME.chain.json and the logs must stay until the training has finished.
"""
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
PLANNED = "stop_at.json"  # train.py writes the step a run will stop at when it starts.
MARK = "--stop-every-rounds: stopped at step"  # train.py prints it once stopped.json is written.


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


def taken(runs, logs, name):
    """Folders and logs of earlier runs of this name, in any short epoch: a new run of the name would join their chain."""
    found = [p for p in (runs.iterdir() if runs.is_dir() else ()) if p.is_dir() and epoch_of(name, p.name)]
    found += [p for p in (logs.iterdir() if logs.is_dir() else ()) if p.suffix == ".log" and epoch_of(name, p.stem)]
    return sorted(found)


def tried(runs, logs, name):
    """([(label, folder, short epoch)] of the runs that exist, in order; the label of the next run; its short epoch)."""
    out, epoch = [], 1
    later = {epoch_of(name, p.name if p.is_dir() else p.stem) for p in taken(runs, logs, name)}
    while True:
        labels = labels_of(name, epoch)
        used = [label for label in labels if exists(runs, logs, label)]
        if not used:
            if any(e > epoch for e in later):  # Training this short epoch again would throw the later ones away
                raise RuntimeError(f"Every run of short epoch {epoch} is missing, but later short epochs have runs. "
                                   "Keep the run folders, their stopped.json and the logs until the training has finished")
            return out, labels[0], epoch
        if used != labels[:len(used)]:
            raise RuntimeError(f"Runs of short epoch {epoch} are missing before {used[-1]}: keep every run folder and log")
        for label in used:  # A run that stopped is where the chain goes on from. Losing it would train a short epoch again.
            if not (runs / label / "stopped.json").is_file() and stopped_by_log(logs, label):
                raise RuntimeError(f"{label} stopped (its log says so), but {runs / label / 'stopped.json'} is gone. "
                                   "Keep the run folders, their stopped.json and the logs until the training has finished")
        out += [(label, runs / label, epoch) for label in used]
        if len(used) == len(labels):
            raise RuntimeError(f"Every label of short epoch {epoch} is taken")
        if not (runs / used[-1] / "stopped.json").is_file() and not recover(runs / used[-1]):
            if any(exists(runs, logs, label) for label in labels_of(name, epoch + 1)):
                raise RuntimeError(f"{runs / used[-1] / 'stopped.json'} is missing, but short epoch {epoch + 1} has runs. "
                                   "Keep the run folders, their stopped.json and the logs until the training has finished")
            return out, labels[len(used)], epoch
        epoch += 1


def newest_state(folder):
    states = sorted(p for p in folder.glob("moss_lora-step????????-state") if (p / "train_state.json").is_file())
    return states[-1] if states else None


def write(path, value):
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=1) + "\n")
    os.replace(partial, path)


def recover(folder):
    """A run that saved the state of its stop but ended before writing stopped.json: write it as train.py would have.
    Returns the path, or None if the run did not get that far."""
    stop = folder / "stopped.json"
    try:
        planned = json.loads((folder / PLANNED).read_text())
    except (OSError, ValueError):
        return None
    newest, lora = newest_state(folder), folder / f"moss_lora-step{planned['step']:08d}.safetensors"
    if newest is None or int(newest.name[14:22]) != planned["step"] or not lora.is_file():
        return None
    write(stop, dict(step=planned["step"], rounds=planned["rounds"], of=planned["of"], lora=str(lora), state=str(newest)))
    print(f"{folder.name} saved its stop at step {planned['step']} but ended before writing stopped.json. Written now",
          file=sys.stderr)
    return stop


def chain(runs, name):
    return runs / f"{name}.chain.json"


def following(runs, logs, name):
    """(label, state or None) of the next run."""
    done, label, epoch = tried(runs, logs, name)
    for _, folder, _ in done:
        if (folder / DONE).is_file():
            raise Finished(f"The training has finished: {folder / FINAL}")
    record = chain(runs, name)
    try:
        seen = json.loads(record.read_text())["stopped"] if record.is_file() else {}
    except (ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"{record} cannot be read: {exc!r}") from None
    for old in seen:  # The logs live with the code, not on the volume: this notices a lost run all the same
        if not (runs / old / "stopped.json").is_file():
            raise RuntimeError(f"{old} stopped at step {seen[old]} ({record}), but {runs / old / 'stopped.json'} is gone. "
                               "Keep the run folders and their stopped.json until the training has finished")
    state, source, stops = None, None, {}
    for run, folder, _ in done:  # Walk forward: each run starts from where the one before it got to.
        stopped = folder / "stopped.json"
        if stopped.is_file():
            try:
                info = json.loads(stopped.read_text())
                state, source, stops[run] = Path(info["state"]), stopped, info["step"]
            except (ValueError, KeyError) as exc:
                raise RuntimeError(f"{stopped} cannot be read: {exc!r}") from None
        else:
            newest = newest_state(folder)  # Cut off. Nothing saved means it starts again from the same place
            state, source = (newest, folder) if newest else (state, source)
    # Only the state the next run starts from has to exist: older stop states may have been deleted to free disk.
    if state is not None and not (state / "train_state.json").is_file():
        raise RuntimeError(f"The state to continue from is missing: {state} (named by {source})")
    if epoch > 1 and state is None:
        raise RuntimeError(f"No state to continue short epoch {epoch} from")
    if stops != seen:
        write(record, dict(stopped=seen | stops))
    return label, state


def main(argv):
    runs, name = Path(argv[1]), argv[2]
    logs = Path(argv[3]) if len(argv) > 3 else Path(__file__).resolve().parents[1] / "logs"
    need = float(argv[4]) if len(argv) > 4 else 0
    try:
        label, state = following(runs, logs, name)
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
    print(shlex.join([label, *(["--resume", str(state)] if state else [])]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
