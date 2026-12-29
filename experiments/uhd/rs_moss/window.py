"""Train on random windows of large latents, at their true position in the whole image.

Attention cost grows with the square of the token count. MOSS reads positions from
RoPE coordinates, so a window keeps the coordinates it has inside the full image.
"""
from contextlib import contextmanager

import torch

PATCH = 16  # Image pixels per DiT token.


class Windows:
    def __init__(self, pixels, rate):
        self.side = pixels // PATCH
        self.rate = rate
        self.window = None

    def pick(self, latents):
        """Crop DiT latents [B, C, H, W], or return them whole."""
        self.window = None
        height, width = latents.shape[-2:]
        h, w = min(self.side, height), min(self.side, width)
        if (h, w) == (height, width):
            return latents
        # The CPU generator is part of saved states, so resumed runs pick the same windows.
        use, y, x = torch.rand(3).tolist()
        if use >= self.rate:
            return latents
        top, left = int(y * (height - h + 1)), int(x * (width - w + 1))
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
