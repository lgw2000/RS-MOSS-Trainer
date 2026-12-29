"""Train on random windows of large latents, at their true position in the whole image.

Attention cost grows with the square of the token count. MOSS reads positions from
RoPE coordinates, so a window keeps the coordinates it has inside the full image.
"""
from contextlib import contextmanager

import torch

PATCH = 16  # Image pixels per DiT token.
FLAT = 0.15  # Tokens below this share of the image's strongest detail count as empty.
KEEP = 0.5  # A window needs this share of the content in the fullest window.


def content(latents, mask=None):
    """[H, W] on the CPU: 1 where a token differs from its neighbours and is not transparent."""
    x = latents[0].detach().float()
    detail = torch.zeros(x.shape[1:], device=x.device)
    down = (x[:, 1:] - x[:, :-1]).abs().mean(0)
    right = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(0)
    detail[1:] += down
    detail[:-1] += down
    detail[:, 1:] += right
    detail[:, :-1] += right
    detail = detail.cpu()
    strongest = detail.flatten().sort().values[int(0.995 * (detail.numel() - 1))]
    active = detail > FLAT * strongest
    if mask is not None:
        scale = mask.shape[-2] // x.shape[1]
        visible = torch.nn.functional.avg_pool2d(mask[:1].float().cpu()[None], scale)[0, 0]
        active &= visible > 0.5
    return active


def positions(active, h, w):
    """Top-left corners of all windows with enough content. All of them if nothing stands out."""
    total = torch.zeros(active.shape[0] + 1, active.shape[1] + 1, dtype=torch.int64)
    total[1:, 1:] = active.long().cumsum(0).cumsum(1)
    inside = total[h:, w:] - total[:-h, w:] - total[h:, :-w] + total[:-h, :-w]
    return (inside >= KEEP * inside.max()).nonzero()


class Windows:
    def __init__(self, pixels, rate):
        self.side = pixels // PATCH
        self.rate = rate
        self.window = None
        self.batch = {}  # The current training batch, for its transparency mask.

    def pick(self, latents):
        """Crop DiT latents [B, C, H, W], or return them whole."""
        self.window = None
        height, width = latents.shape[-2:]
        if height * width <= self.side**2:
            return latents
        # Like a bucket of that resolution: the same area, with this image's aspect ratio.
        scale = self.side / (height * width) ** 0.5
        h, w = max(1, int(height * scale)), max(1, int(width * scale))
        # The CPU generator is part of saved states, so resumed runs pick the same windows.
        use, where = torch.rand(2).tolist()
        if use >= self.rate:
            return latents
        mask = self.batch.get("alpha_masks")
        choices = positions(content(latents, mask), h, w)
        top, left = choices[int(where * len(choices))].tolist()
        if mask is not None:
            # The loss resizes this mask to the latents, so it must cover the same window.
            scale = mask.shape[-2] // height
            self.batch["alpha_masks"] = mask[:, top * scale:(top + h) * scale, left * scale:(left + w) * scale]
        self.window = (height, width, top, left, h, w)
        return latents[..., top:top + h, left:left + w].contiguous()

    @contextmanager
    def attach(self, rope):
        original = rope.forward

        def forward(height, width, text_length, text_lens):
            # Used once per training step. In-training sampling must see whole images.
            window, self.window = self.window, None
            if window is None:
                return original(height, width, text_length, text_lens)
            full_h, full_w, top, left, h, w = window
            if (height, width) != (h, w):
                raise ValueError(f"expected a {h}x{w} window, got {height}x{width}")
            whole = original(full_h, full_w, text_length, text_lens)
            image = whole[:, :full_h * full_w].unflatten(1, (full_h, full_w))
            image = image[:, top:top + h, left:left + w].flatten(1, 2)
            return torch.cat((image, whole[:, full_h * full_w:]), 1)

        rope.forward = forward
        try:
            yield
        finally:
            del rope.forward
