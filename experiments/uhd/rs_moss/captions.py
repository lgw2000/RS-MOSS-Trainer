"""--code-first: train 'artist, code, name, tags' wherever a caption says the outfit code.

The text encoder reads from left to right, so a code that follows a name also carries the name. Read before it, the
code stands for the outfit alone. It stays behind the artist, whose name would otherwise carry every outfit and read
differently in prompts without a code. A code is a part between commas with six digits and nothing else, or with a short
ending as in 003393_c. Only what the encoder reads changes, never a caption file, and captions without a code stay as
they are. sd-scripts keeps the caption text in each cache and makes the cache again when it differs. Caches from
sd-scripts 0.12.1 or older hold no text, so they must not be reused.
"""
from collections import Counter
import re

NAME = "code-first"
CODE = re.compile(r"\d{6}(?:_[A-Za-z0-9]{1,3}| [A-Za-z])?")


def parts(caption):
    """([text, separator, text, ...], number of the text that is the code or None)."""
    pieces = re.split(r"(\s*,\s*)", caption)
    return pieces, next((i for i in range(0, len(pieces), 2) if CODE.fullmatch(pieces[i].strip())), None)


def code_first(caption):
    if "\n" in caption:  # Lines can be captions of their own.
        return "\n".join(map(code_first, caption.split("\n")))
    pieces, at = parts(caption)
    if at in (None, 2) or len(pieces) < 3:
        return caption
    texts = pieces[::2]
    texts.insert(1, texts.pop(at // 2))  # The separators keep their places.
    pieces[::2] = texts
    return "".join(pieces)


def count(captions):
    """Numbers only: captions with a code, those that change, and those that start with the most common artist."""
    coded = [c.strip() for c in captions if c and parts(c)[1] is not None]
    first = Counter(parts(code_first(c))[0][0].strip() for c in coded)
    return dict(coded=len(coded), moved=sum(code_first(c) != c for c in coded), artist=max(first.values(), default=0))


def read(path):
    """The line that sd-scripts takes from a caption file, None without a file. ValueError where it would stop."""
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        raise ValueError("not UTF-8") from None  # The original error holds the text.
    if not lines:
        raise ValueError("empty")
    return lines[0].strip()


def has_code(path):
    return parts(read(path) or "")[1] is not None


def install(stack):
    from library import dataset

    original = dataset.BaseDataset.process_caption_candidates_for_cache

    def captions(data, subset, caption):
        return original(data, subset, code_first(caption))  # Before sd-scripts adds a prefix, as bind() counts.

    stack.callback(setattr, dataset.BaseDataset, "process_caption_candidates_for_cache", original)
    dataset.BaseDataset.process_caption_candidates_for_cache = captions


def bind(group):
    """Count, and refuse when no caption has a code: the run would silently train the captions as written."""
    infos = {info.absolute_path: info for d in group.datasets for info in d.image_data.values()}
    found = count(info.caption for info in infos.values())
    if not found["coded"]:
        raise ValueError("--code-first: no caption has an outfit code of six digits between commas")
    print(f"--code-first: {found['coded']} of {len(infos)} captions have a code, and it moves behind the artist in {found['moved']}. "
          f"{found['artist']} of them start with the same artist. The others stay as they are", flush=True)
