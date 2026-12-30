"""Prepare the next images in other processes while the VAE works. sd-scripts opens one original at a time
here, so a 15,000 pixel PNG leaves the GPU idle for seconds. Order, VAE inputs and cache files stay the same.
Processes, because Pillow blocks every thread while it puts an image on a colour.
MOSS_PREFETCH=N allows at most N of them, 0 turns this off."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, suppress
import multiprocessing
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from .staging import available

PIXEL = 24            # Peak bytes per original pixel. An RGBA image on a colour needs about 21.
WORKER = 800 << 20    # Libraries in one worker.
RESERVE = 8 << 30     # Left for the trainer and the rest of the machine.


def cpus(root=Path("/sys/fs/cgroup")):
    """CPUs this container may use. os.cpu_count() shows the whole server."""
    count = len(os.sched_getaffinity(0))
    try:
        quota, period = (root / "cpu.max").read_text().split()
    except OSError:
        try:
            quota, period = ((root / "cpu" / f"cpu.cfs_{name}_us").read_text() for name in ("quota", "period"))
        except OSError:
            return count
    return count if quota == "max" or int(quota) <= 0 else max(1, min(count, int(quota) // int(period)))


def limits(mean, count, room):
    """Workers, and original pixels that may be open at once."""
    workers = max(1, min(count - 1, (room - RESERVE) // (WORKER + int(PIXEL * mean))))
    return workers, max(0, room - RESERVE - workers * WORKER) // PIXEL


def plan(mean):
    """The limits on this machine for originals of this many pixels."""
    workers, pixels = limits(mean, cpus(), available())
    return min(workers, int(os.getenv("MOSS_PREFETCH", workers))), pixels


def start(background, max_pixels):
    """Set up a worker like the trainer, but without the GPU."""
    import signal
    import threading

    def follow():
        multiprocessing.parent_process().join()
        os._exit(1)

    threading.Thread(target=follow, daemon=True).start()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    # If memory runs out after all, lose a worker and not the training.
    with suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text("1000")
    import torch
    from library import caching  # noqa: F401 - picks real OpenCV or its stand-in
    import cv2
    from PIL import Image

    torch.set_num_threads(1)
    getattr(cv2, "setNumThreads", int)(1)
    Image.MAX_IMAGE_PIXELS = max_pixels
    if background:
        from . import background as solid
        solid.install(ExitStack(), background)


def prepare(info, alpha):
    from library import caching

    image, masks, *rest = caching.load_images_and_masks_for_caching([info], alpha, False)
    # As arrays: tensors would travel through /dev/shm, which is small in containers.
    return image.numpy(), [None if m is None else m.numpy() for m in masks], *rest


def pending(dataset, strategy):
    """Images without a cache, in the order of new_cache_latents. It still makes every decision itself."""
    seen = set()
    for info in sorted(dataset.image_data.values(), key=lambda i: i.bucket_reso[0] * i.bucket_reso[1]):
        subset = dataset.image_to_subset[info.image_key]
        if info.latents_npz is not None or info.image is not None or subset.random_crop:
            continue
        path = strategy.get_latents_npz_path(info.absolute_path, info.image_size)
        if os.path.realpath(path) in seen:  # The first one writes the cache of both.
            continue
        seen.add(os.path.realpath(path))
        try:
            cached = strategy.is_disk_cached_latents_expected(info.bucket_reso, path, subset.flip_aug, subset.alpha_mask)
        except Exception:  # Raised again when its turn comes.
            continue
        if not cached:
            yield info, subset.alpha_mask


def stop(pool):
    """End a pool whose results are no longer needed. A worker killed while it sends an image leaves the pool
    reading the rest forever, so close our end of that pipe too."""
    queue = pool._result_queue
    for worker in list((pool._processes or {}).values()):
        worker.kill()
    if queue is not None:
        queue._writer.close()


class Ahead:
    def __init__(self, dataset, strategy, stock, setup):
        sizes = [i.image_size[0] * i.image_size[1] for i in dataset.image_data.values()]
        self.workers, self.pixels = plan(sum(sizes) / max(1, len(sizes)))
        self.stock, self.setup = stock, setup
        self.todo, self.next = pending(dataset, strategy), None
        self.jobs, self.pool = deque(), None
        self.done, self.waited, self.here, self.opening = 0, 0.0, 0, 0.0

    def lost(self):
        """A worker died, most likely from lack of memory. Go on with half of them."""
        stop(self.pool)
        self.pool.shutdown()
        self.pool, self.workers, self.pixels = None, self.workers // 2, self.pixels // 2
        print(f"Prefetch lost a worker, going on with {self.workers}", flush=True)

    def fill(self):
        while len(self.jobs) < 2 * self.workers:
            self.next = self.next or next(self.todo, None)
            if self.next is None:
                return
            info, alpha = self.next
            kept = info.bucket_reso[0] * info.bucket_reso[1]
            cost = info.image_size[0] * info.image_size[1] + kept
            used = sum(j.kept if j.future.done() else j.cost for j in self.jobs)
            if self.jobs and used + cost > self.pixels:
                return
            if self.pool is None:
                self.pool = ProcessPoolExecutor(self.workers, multiprocessing.get_context("spawn"), start, self.setup)
            item = SimpleNamespace(image=None, **{k: getattr(info, k) for k in (
                "absolute_path", "bucket_reso", "resized_size", "resize_interpolation")})
            try:
                future = self.pool.submit(prepare, item, alpha)
            except BrokenProcessPool:
                self.lost()
                continue
            info.image = SimpleNamespace(info=info, future=future, pool=self.pool, cost=cost, kept=kept)
            self.jobs.append(info.image)
            self.next = None

    def open_here(self, *args):
        began = time.perf_counter()
        result = self.stock(*args)
        self.here, self.opening = self.here + 1, self.opening + time.perf_counter() - began
        return result

    def load(self, infos, alpha, random_crop):
        job = infos[0].image
        if not isinstance(job, SimpleNamespace):
            return self.open_here(infos, alpha, random_crop)
        while self.jobs[0] is not job:  # The trainer skipped these.
            self.jobs.popleft().info.image = None
        infos[0].image = None
        began = time.perf_counter()
        while not job.future.done():
            wait([j.future for j in self.jobs if not j.future.done()], timeout=2, return_when=FIRST_COMPLETED)
            if not job.future.done() and any(p.exitcode is not None for p in list((job.pool._processes or {}).values())):
                stop(job.pool)
                wait([job.future])
            if job.future.done() and job.future.exception() is not None:
                break  # Starting others now would compete with opening this one here.
            self.fill()
        self.waited += time.perf_counter() - began
        self.jobs.popleft()
        try:
            image, masks, *rest = job.future.result()
        except Exception as error:
            print(f"Prefetch failed, opening {infos[0].absolute_path} here: {error!r}", flush=True)
            if isinstance(error, BrokenProcessPool) and job.pool is self.pool:
                self.lost()
            result = self.open_here(infos, alpha, random_crop)  # A bad image fails here with its usual error.
            self.fill()
            return result
        self.done += 1
        self.fill()
        import torch
        return torch.from_numpy(image), [None if m is None else torch.from_numpy(m) for m in masks], *rest

    def close(self):
        for job in self.jobs:
            job.info.image = None
        if self.pool is not None:
            stop(self.pool)
            self.pool.shutdown(cancel_futures=True)
        if self.done or self.here:
            print(f"Prefetch: {self.done} images, {self.workers} workers, waited {self.waited:.0f} s for them. "
                  f"Opened {self.here} here in {self.opening:.2f} s", flush=True)


def install(stack, background=None):
    from library import caching, dataset, strategy_base
    from PIL import Image

    if sys.platform != "linux":
        return
    stock = dataset.BaseDataset.new_cache_latents

    def new_cache_latents(self, model, accelerator):
        strategy = strategy_base.LatentsCachingStrategy.get_strategy()
        if not strategy.cache_to_disk or strategy.batch_size != 1 or accelerator.num_processes != 1:
            return stock(self, model, accelerator)
        load = caching.load_images_and_masks_for_caching
        ahead = Ahead(self, strategy, load, (background, Image.MAX_IMAGE_PIXELS))
        caching.load_images_and_masks_for_caching = ahead.load
        try:
            ahead.fill()
            return stock(self, model, accelerator)
        finally:
            caching.load_images_and_masks_for_caching = load
            ahead.close()

    stack.callback(setattr, dataset.BaseDataset, "new_cache_latents", stock)
    dataset.BaseDataset.new_cache_latents = new_cache_latents
