"""--code-first: train 'artist, code, name, tags' where a caption says 'artist, name, code, tags'.

The text encoder reads from left to right, so a code that follows a name also carries the name. Put first, it
stands for the outfit alone. Only what the encoder reads changes, never a caption file. Captions without a code of
at least five digits in third place, such as those of other datasets, stay as they are. sd-scripts keeps the
caption text in each cache and makes the cache again when it differs. Caches from sd-scripts 0.12.1 or older hold
no text, so they must not be reused.
"""
import re

NAME = "code-first"
PLACES = re.compile(r"^([^,\n]*,(?![^\S\n]*\d{5,}[^\S\n]*,)[^\S\n]*)([^,\n]*[^,\s])([^\S\n]*,[^\S\n]*)(\d{5,})(?=[^\S\n]*(?:,|\n|$))")


def code_first(caption):
    return PLACES.sub(r"\1\4\3\2", caption, count=1)


def has_code(path):
    """Whether --code-first would change the caption in this file."""
    text = path.read_text(encoding="utf-8", errors="replace").strip() if path.is_file() else ""
    return bool(PLACES.match(text))


def install(stack):
    from library import dataset

    original = dataset.BaseDataset.process_caption_candidates_for_cache

    def captions(data, subset, caption):
        return original(data, subset, code_first(caption))  # Before sd-scripts adds a prefix, as bind() counts.

    stack.callback(setattr, dataset.BaseDataset, "process_caption_candidates_for_cache", original)
    dataset.BaseDataset.process_caption_candidates_for_cache = captions


def bind(group):
    """Count, and refuse when nothing changes: the run would silently train the old order."""
    infos = {info.absolute_path: info for d in group.datasets for info in d.image_data.values()}
    found = sum(bool(PLACES.match(info.caption or "")) for info in infos.values())
    if not found:
        raise ValueError("--code-first: no caption has the form 'artist, name, code, tags'")
    print(f"--code-first: the code comes before the name in {found} of {len(infos)} captions, the others stay as they are", flush=True)
