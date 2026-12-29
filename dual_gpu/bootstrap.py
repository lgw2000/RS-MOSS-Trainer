"""Install a verified, project-local sd-scripts runtime without editing the user's checkout."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
COMMIT = "11d8cedd0c67b93a10f8b2d75f43554f6f12c794"
REMOTE = "https://github.com/kohya-ss/sd-scripts.git"


def configure(source):
    if RUNTIME.exists():
        raise SystemExit(".runtime already exists. Move it aside or use a fresh directory.")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        base = work / "stock"
        subprocess.run(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "clone",
                "--depth=1",
                "--no-local",
                "--branch",
                "v0.12.2",
                source,
                str(base),
            ],
            check=True,
        )
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base, text=True).strip()
        if commit != COMMIT:
            raise SystemExit(f"Unexpected upstream commit {commit}")
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=base):
            raise SystemExit("Unexpected changes after checkout")
        for family in ("moss", "anima"):
            fast = work / family
            shutil.copytree(base, fast, ignore=shutil.ignore_patterns(".git"))
            patch = (ROOT / f"{family}.patch").read_bytes().replace(b"\r\n", b"\n")
            # Inside another Git work tree, git silently skips "diff --git" hunks
            # outside the current folder. Stop it from finding the parent repository.
            env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(work.resolve()))
            subprocess.run(["git", "apply", "--no-index", "-"], input=patch, cwd=fast, env=env, check=True)
            applied = re.findall(rb"^\+\+\+ b/(\S+)", patch, re.M)
            if not applied or any(
                (base / name.decode()).is_file()
                and (base / name.decode()).read_bytes() == (fast / name.decode()).read_bytes()
                for name in applied
            ):
                raise SystemExit(f"{family}.patch was not applied")
        shutil.copyfile(ROOT / "moss_ada/rs_moss/ops/moss_training_ops.py", work / "moss/library/moss_training_ops.py")
        (work / "revision").write_text(COMMIT + "\n")
        work.rename(RUNTIME)
    print("Ready", COMMIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Local sd-scripts Git repository that contains the tag")
    args = parser.parse_args()
    configure(args.local.resolve().as_uri() if args.local else REMOTE)
