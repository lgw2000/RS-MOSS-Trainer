"""Write a 4K bucketed dataset TOML for train.py.

Usage: python runpod/make_dataset.py OUT.toml DIR [DIR ...]

Each DIR is either an image folder or a parent whose subfolders hold images.
Append ":N" to a folder to repeat it N times per epoch (default 1).
Bucket settings follow the author's examples/dataset.toml; the resolution
follows the author's 4K experiment (3840x2160 area). Images smaller than
that area are not upscaled.
"""

import json
from pathlib import Path
import sys

IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
HEADER = """[general]
caption_extension = ".txt"
shuffle_caption = false

[[datasets]]
resolution = [3840, 2160]
batch_size = 1
enable_bucket = true
bucket_no_upscale = true
bucket_reso_steps = 16
min_bucket_reso = 256
max_bucket_reso = 4096
"""


def has_images(folder):
    return any(p.suffix.lower() in IMAGES for p in folder.iterdir() if p.is_file())


def split_repeats(arg):
    head, sep, tail = arg.rpartition(":")
    if sep and tail.isdigit() and int(tail) > 0:
        return Path(head), int(tail)
    return Path(arg), 1


def folders(args):
    found = []
    for arg in args:
        path, repeats = split_repeats(arg)
        path = path.expanduser().resolve()
        if not path.is_dir():
            raise SystemExit(f"Not a folder: {path}")
        if has_images(path):
            found.append((path, repeats))
            continue
        subs = sorted(p for p in path.iterdir() if p.is_dir() and has_images(p))
        if not subs:
            raise SystemExit(f"No images in {path} or its subfolders")
        found += [(p, repeats) for p in subs]
    return found


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    parts = [HEADER]
    for path, repeats in folders(sys.argv[2:]):
        images = sum(1 for p in path.iterdir() if p.suffix.lower() in IMAGES)
        captions = sum(1 for p in path.iterdir() if p.suffix == ".txt")
        if captions < images:
            print(f"warning: {path} has {images} images but {captions} captions", file=sys.stderr)
        parts.append(f"\n[[datasets.subsets]]\nimage_dir = {json.dumps(str(path))}\nnum_repeats = {repeats}\n")
        print(f"{path}: {images} images x{repeats}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(parts))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
