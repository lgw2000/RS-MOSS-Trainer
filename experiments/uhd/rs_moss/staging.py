"""Host headroom for the active page and weight stores."""
from pathlib import Path


def _container_room(root=Path("/sys/fs/cgroup")):
    """Bytes left under a container memory limit, or None. /proc/meminfo shows the whole server."""
    for folder, limit, used, cache in (
        (root, "memory.max", "memory.current", "inactive_file"),
        (root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
    ):
        try:
            cap = (folder / limit).read_text().strip()
            if cap == "max":
                return None
            stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
            # File cache is reclaimed before the limit is enforced.
            return max(0, int(cap) - int((folder / used).read_text()) + int(stat.get(cache, 0)))
        except OSError:
            continue
    return None


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            free = int(line.split()[1]) * 1024
            room = _container_room()
            return free if room is None else min(free, room)
    raise RuntimeError("unable to check host headroom")
