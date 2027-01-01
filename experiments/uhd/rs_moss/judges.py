"""Numbers for a picture: whose character, which outfit, whose style, how much vein and what skin.

Four small public networks on the CPU, none of which ever saw this LoRA. Checked on 38 pictures of the user: the most
similar other picture showed the same character for 25 of 27 and the same outfit for 24 of 26, also without a face.
In other clothes the whole picture found the character for 4 of 6, the head alone for 5 of 6.
Style is weaker: one picture does not tell two artists apart, so only means over many pictures are used.
"""
import csv
import hashlib
import os
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .veins import blurred

FILES = {  # name: (repository, file, revision, sha256)
    "ccip": ("deepghs/ccip_onnx", "ccip-caformer-24-randaug-pruned/model_feat.onnx", "eb2acdd29af1703388d3d0c04221add322bc9110",
             "4ea118d16496274f4f6e08d3afc768cc592389e8f7f32f8732ce2215c228ac5f"),
    "csd": ("yuxi-liu-wired/CSD", "csd_clip_model.onnx", "cd2dac3ad9398e42906127bc44988a6de47abe68", "9c77894ed3387034e0e08360258e610bc40531b99496771ceb3ea5cae09a5dd8"),
    "face": ("deepghs/anime_face_detection", "face_detect_v1.1_s/model.onnx", "784dc4c0bb692351ddcdbe6131a050b17d3025d5",
             "5ac333ce11805828f25d7abfaba543d4efbac4c1c68b82d0ec3f2890271b8df5"),
    "tags": ("SmilingWolf/wd-swinv2-tagger-v3", "model.onnx", "627aef95638667ddcaa3ac8ae625e88ea5b02f51", "e6774bff34d43bd49f75a47db4ef217dce701c9847b546523eb85ff6dbba1db1"),
    "names": ("SmilingWolf/wd-swinv2-tagger-v3", "selected_tags.csv", "627aef95638667ddcaa3ac8ae625e88ea5b02f51", "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217")}
MEAN, STD = np.float32((.48145466, .4578275, .40821073)), np.float32((.26862954, .26130258, .27577711))
CLOTHES = re.compile(
    r"dress|skirt|shirt|bikini|swimsuit|leotard|thigh|glove|boot|shoe|heel|hat|cap$|bow|ribbon|choker|collar|jacket|coat|belt|strap|armor|uniform"
    r"|panties|bra$|stocking|pantyhose|sock|sleeve|apron|kimono|cape|hood|goggles|visor|bandage|jewelry|earring|necklace|bracelet|garter|harness"
    r"|vest|pants|shorts|headband|hairband|headset|mask|glasses|eyepatch|flower|bell|horns|ears$|tail|tie$|scarf|frill|lace|fur_trim|pouch"
    r"|holster|clothes|wear|suit|costume|hair_ornament|chain|ring$|corset|pasties|crown|tiara|veil|detached|highleg|cutout|buckle|leather|latex")
BANDS = ((.7, 1.5), (1.5, 4), (4, 12))  # Widths of skin detail at half size, in pixels.


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def fetch(name):
    """The file of one network: $MOSS_MODELS/judge/<name>, or a checked download."""
    repo, file, revision, sha = FILES[name]
    path = Path(os.environ.get("MOSS_MODELS", "")) / "judge" / (name + Path(file).suffix)
    if not os.environ.get("MOSS_MODELS") or not path.is_file():
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(repo, file, revision=revision))
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"{path} is not {file} of {repo}")
    return path


class Judges:
    def __init__(self, threads=0):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.nets = {n: onnxruntime.InferenceSession(str(fetch(n)), options, providers=["CPUExecutionProvider"]) for n in ("ccip", "csd", "face", "tags")}
        with open(fetch("names"), newline="") as file:
            table = list(csv.DictReader(file))
        self.names = [t["name"] for t in table]
        self.clothes = np.array([t["category"] == "0" and bool(CLOTHES.search(t["name"])) for t in table])

    def run(self, name, x):
        net = self.nets[name]
        return net.run(None, {net.get_inputs()[0].name: x})

    def head(self, image):
        """The largest head of a picture with its hair, or None."""
        small = image.copy()
        small.thumbnail((1280, 1280), Image.LANCZOS)
        padded = np.full((-(-small.height // 32) * 32, -(-small.width // 32) * 32, 3), 114, np.uint8)
        padded[:small.height, :small.width] = np.asarray(small)
        found = self.run("face", padded.transpose(2, 0, 1)[None].astype(np.float32) / 255)[0][0].T  # Centre, size, certainty.
        found = found[found[:, 4] > .3]
        if not len(found):
            return None
        x, y, width, height, _ = found[(found[:, 2] * found[:, 3] * found[:, 4]).argmax()] * (image.width / small.width)
        side = max(width, height)
        return image.crop([round(float(v)) for v in (x - 1.1 * side, y - 1.25 * side, x + 1.1 * side, y + .95 * side)])

    def __call__(self, image):
        """{"who", "head", "style", "tags"}: one vector each, head None without a face. image: RGB, any size."""
        def clip(size, how, kind, image=image):
            x = (np.asarray(image.resize((size, size), how), np.float32) / 255 - MEAN) / STD
            return x.transpose(2, 0, 1)[None].astype(kind)

        side = max(image.size)
        whole = Image.new("RGB", (side, side), "white")
        whole.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        tags = np.asarray(whole.resize((448, 448), Image.BICUBIC), np.float32)[None, ..., ::-1]
        head = self.head(image)
        return dict(head=None if head is None else unit(self.run("ccip", clip(384, Image.BILINEAR, np.float32, head))[0][0]),
                    who=unit(self.run("ccip", clip(384, Image.BILINEAR, np.float32))[0][0]),
                    style=unit(self.run("csd", clip(224, Image.BICUBIC, np.float16))[2][0].astype(np.float32)),
                    tags=self.run("tags", np.ascontiguousarray(tags))[0][0])


def skin_detail(half, on):
    """Spread of the brightness of open skin in every band, in levels of 255. None with too little skin."""
    if on.sum() < 2000:
        return None
    light, mask = half.astype(np.float32).mean(-1), on.astype(np.float32)
    return [float((blurred(light, mask, a) - blurred(light, mask, b))[on].std()) for a, b in BANDS]


def nearest(one, groups, clothes=None, body=True, key="who"):
    """Which group of real pictures a picture belongs to: the one that holds the most similar picture.

    one and the members of groups {name: [vectors, ...]} come from Judges. With clothes, the tags of what is worn count too,
    and without body nothing else: somebody in the clothes of another. key "head" looks at the head instead of the whole picture."""
    def like(a, b):
        score = float(a[key] @ b[key]) if body else 0.
        return score if clothes is None else score + float(unit(a["tags"][clothes]) @ unit(b["tags"][clothes]))
    return max(groups, key=lambda name: max(like(one, b) for b in groups[name]))
