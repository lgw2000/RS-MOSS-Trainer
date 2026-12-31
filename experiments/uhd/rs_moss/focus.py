"""--focus: count errors inside marked areas of some pictures more, such as skin with faint veins.

The folder comes from focus.py: focus.json holds {picture path: mask file}, and a mask is a grey PNG with
the shape of its picture, white where errors count --focus-weight times. Pictures that are not listed
train exactly as without --focus. Caches do not change.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

TOKEN = 16  # Image pixels per DiT latent.


def read(folder):
    """{picture path: mask path}, after checking that every mask is there."""
    folder = Path(folder)
    table = json.loads((folder / "focus.json").read_text())
    if not isinstance(table, dict) or not table or not all(isinstance(x, str) for x in table.values()):
        raise ValueError(f"{folder / 'focus.json'}: expected {{picture: mask file}}")
    masks = {picture: folder / name for picture, name in table.items()}
    if lost := [m for m in masks.values() if not m.is_file()]:
        raise ValueError(f"{len(lost)} masks are missing, such as {lost[0]}")
    return masks


def shares(mask, resized, size):
    """[H/16, W/16]: how much of each latent is marked, after the resize and centre cut of the picture."""
    # The mask may be a pixel off for rounding.
    if abs(mask.width * resized[1] - mask.height * resized[0]) > max(.02 * mask.width * resized[1], resized[0] + resized[1]):
        raise ValueError(f"a {mask.width}x{mask.height} mask does not have the shape of a {resized[0]}x{resized[1]} picture")
    left, top = ((r - s) // 2 for r, s in zip(resized, size))
    full = np.asarray(mask.convert("L").resize(tuple(resized), Image.BILINEAR), np.float32) / 255
    full = full[top:top + size[1], left:left + size[0]]
    return torch.from_numpy(full.reshape(size[1] // TOKEN, TOKEN, size[0] // TOKEN, TOKEN).mean((1, 3)))


class Focus:
    def __init__(self, folder, weight, below):
        self.masks, self.weight, self.below = read(folder), weight, below
        # A resumed run must use the same masks.
        digest = hashlib.sha256()
        for picture, mask in sorted(self.masks.items()):
            digest.update(picture.encode() + b"\0" + mask.read_bytes())
        self.text = f"{weight:g} below {below:g} in {digest.hexdigest()[:16]}"

    def install(self, stack):
        """Hand each training item its map. The loader works one item ahead, so it must travel with the item."""
        from library import dataset

        original = dataset.BaseDataset.__getitem__

        def item(data, index):
            place = data.buckets_indices[index]
            key = data.bucket_manager.buckets[place.bucket_index][place.batch_index * place.bucket_batch_size]
            info = data.image_data[key]
            example = original(data, index)
            mask = self.masks.get(info.absolute_path)
            if mask is not None:
                with Image.open(mask) as image:
                    marked = shares(image, info.resized_size, info.bucket_reso)
                example["focus"] = marked.flip(1) if example["flippeds"][0] else marked
            return example

        stack.callback(setattr, dataset.BaseDataset, "__getitem__", original)
        dataset.BaseDataset.__getitem__ = item

    def bind(self, group):
        """Try every mask now, not in the middle of a run. Masks for none of the pictures are refused as well:
        a moved folder would otherwise switch this off silently."""
        infos = {info.absolute_path: info for d in group.datasets for info in d.image_data.values()}
        paths, bad = infos.keys(), []
        found = len(paths & self.masks.keys())
        for path in sorted(paths & self.masks.keys()):
            try:
                with Image.open(self.masks[path]) as image:
                    image.load()
                    shares(image, infos[path].resized_size, infos[path].bucket_reso)
            except (OSError, SyntaxError, ValueError) as exc:
                bad.append(f"{self.masks[path]}: {exc}")
        if bad:
            raise ValueError(f"--focus: {len(bad)} masks cannot be used, such as {bad[0]}")
        if not found:
            raise ValueError("--focus: focus.json lists none of the training pictures. Were they moved?")
        print(f"--focus: {found} of {len(paths)} pictures have a mask, errors there count {self.weight:g} times "
              f"at noise levels below {self.below:g}", flush=True)

    def apply(self, weighting, timesteps, batch):
        """The loss weights of this step. The same object where nothing is marked."""
        marked = batch.get("focus")
        if marked is None or self.below < 1 and float(timesteps.max()) >= 1000 * self.below:
            return weighting
        extra = 1 + (self.weight - 1) * marked.to(timesteps.device, torch.float32)[None, None]
        return extra if weighting is None else weighting * extra
