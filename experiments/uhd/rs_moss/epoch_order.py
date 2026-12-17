"""Training order that depends only on the seed and the epoch.

sd-scripts builds the training DataLoader with shuffle=True, so each epoch's
order is drawn from torch's global random stream. A run resumed from a step
state restores that stream at the save point, not at the epoch start, and would
skip a different set of batches than the interrupted run trained on. With this
sampler the order of epoch e is randperm(seed, e), so the resumed run skips
exactly the batches that were already used. Bucket order inside sd-scripts is
already seeded by seed + epoch.
"""

from contextlib import contextmanager

TRAIN_DATASET = "DatasetGroup"


def order(seed, epoch, n):
    import torch

    g = torch.Generator()
    g.manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n, generator=g).tolist()


def first_epoch(resumed_updates, batches, processes=1):
    """Epoch of the first iteration after `resumed_updates` finished updates.

    With several processes Accelerate gives each one every processes-th batch
    (padded to equal length), so an epoch has ceil(batches / processes) updates.
    """
    return resumed_updates // -(-batches // processes)


@contextmanager
def epoch_order(seed, resumed_updates=0, processes=1, dataset_type=TRAIN_DATASET):
    """Replace RandomSampler for DataLoaders created inside the block.

    resumed_updates is the number of finished updates (gradient accumulation 1),
    which sets the epoch of the first iteration after a resume. Every process
    draws the same order, which Accelerate then shards.
    """
    from torch.utils.data import RandomSampler, dataloader

    class EpochOrder(RandomSampler):
        def __iter__(self):
            if (
                type(self.data_source).__name__ != dataset_type
                or self.replacement
                or self._num_samples is not None
            ):
                yield from super().__iter__()
                return
            n = len(self.data_source)
            if not hasattr(self, "epoch"):
                self.epoch = first_epoch(resumed_updates, n, processes)
            epoch = self.epoch
            self.epoch += 1
            yield from order(seed, epoch, n)

    original = dataloader.RandomSampler
    dataloader.RandomSampler = EpochOrder
    try:
        yield EpochOrder
    finally:
        dataloader.RandomSampler = original
