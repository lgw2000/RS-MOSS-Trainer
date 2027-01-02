"""--even-noise: every skin is trained at every part of the noise-level range.

sd-scripts draws the noise level of each step by itself. With about 100 steps per skin, a run then has a skin with about
14 of them at the highest levels and another with about 36, some get none at the lowest, and one picture in six never
meets, in its two epochs, the middle levels in which faint lines take shape. Here every item has its place in the
distribution (schedule.Plan.level): spread evenly over each skin, over its largest pictures, over the copies of a repeated
picture and over the epochs of one picture. A single step still has exactly the distribution of --noise-levels pretrain,
so no level counts more than before.

Only the level changes. The stock draw is still made and dropped, so the order of the pictures, their noise and their
captions are those of the same run without this option.
"""
from collections import deque

NAME = "even"
EDGE = 1e-6  # Nearer to 0 or 1 would ask for a level that the stock draw gives once in a million steps.
KEY = "noise_place"


class Even:
    text = NAME  # For the metadata and for resuming.

    def __init__(self):
        self.ahead, self.now, self.used = deque(), None, 0

    def put(self, place, path):
        """The sampler says what it hands out next."""
        self.ahead.append((place, path))

    def take(self, batch):
        """Before the trainer draws the level of this batch."""
        self.now = batch.get(KEY)
        if self.now is None:
            raise RuntimeError("--even-noise: a training item came without its noise level")

    def check(self):
        """After it. A trainer that draws its level some other way must not go on silently."""
        if self.now is not None:
            raise RuntimeError("--even-noise: the trainer did not draw the noise level as expected")

    def install(self, stack, utils):
        """utils is sd-scripts' flux_train_utils, as the trainer imported it."""
        import torch
        from library import dataset

        fetch, draw = dataset.BaseDataset.__getitem__, utils.compute_density_for_timestep_sampling

        def item(data, index):
            example = fetch(data, index)
            if not self.ahead:  # Not fetched for training.
                return example
            # The loader works one item ahead, so the place must travel with the item.
            spot = data.buckets_indices[index]
            key = data.bucket_manager.buckets[spot.bucket_index][spot.batch_index * spot.bucket_batch_size]
            place, path = self.ahead.popleft()
            if path != data.image_data[key].absolute_path or len(example["captions"]) != 1:
                raise RuntimeError(f"--even-noise: expected {path} alone, the loader fetched {data.image_data[key].absolute_path}")
            example[KEY] = place
            return example

        def density(weighting_scheme, batch_size, logit_mean=None, logit_std=None, mode_scale=None):
            # The signature of the stock function, so that callers may pass its arguments by name or by position.
            drawn = draw(weighting_scheme=weighting_scheme, batch_size=batch_size, logit_mean=logit_mean,
                         logit_std=logit_std, mode_scale=mode_scale)  # Every later random number stays where it was.
            place, self.now = self.now, None
            if place is None:
                return drawn
            if drawn.numel() != 1 or weighting_scheme != "logit_normal":
                raise ValueError("--even-noise needs --noise-levels pretrain and batch_size = 1")
            z = torch.special.ndtri(torch.tensor([place], dtype=torch.float64).clamp(EDGE, 1 - EDGE))
            self.used += 1
            return torch.sigmoid(logit_mean + logit_std * z).to(drawn.dtype)

        stack.callback(setattr, dataset.BaseDataset, "__getitem__", fetch)
        stack.callback(setattr, utils, "compute_density_for_timestep_sampling", draw)
        dataset.BaseDataset.__getitem__, utils.compute_density_for_timestep_sampling = item, density
