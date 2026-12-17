"""Experimental MOSS-Image Base mixed 1K training on NVIDIA Ada."""

from pathlib import Path

# Image patches plus the caption. The fused reductions have only been
# qualified at these lengths (including their different partial tiles).
ROWS = (4046, 4047, 4110, 4111)


def configure(env):
    """Pin the tested raw transfer profile before the trainer parses its flags."""
    settings = {
        "MOSS_SWAP": "18",
        "MOSS_BWD": "wide",
        "MOSS_DQ_HEADS": "24",
        "MOSS_ROUTE": "r",
        "MOSS_SITU": "base",
        "MOSS_SPLIT_REPLAY": "0",
        "MOSS_PROJ": "off",
        "MOSS_QKV": "off",
        "MOSS_HOST": "0",
        "MOSS_FUSE_QK": "0",
        "MOSS_RAM": "13312",
    }
    for key, value in settings.items():
        if env.get(key, value) != value:
            raise ValueError(f"--ada-1k requires {key}={value}")
    env.update(settings)


def check_device(torch):
    if torch.cuda.get_device_capability() != (8, 9) or torch.version.cuda != "13.0":
        raise SystemExit("--ada-1k requires Ada SM 8.9 and the cu130 PyTorch build")
    build = Path(__file__).resolve().parents[1] / "build"
    for name in ("kv.so", "ada_dstream.so"):
        if not (build / name).is_file():
            raise SystemExit(f"Missing {name}. Run both build commands in ADA.md.")
