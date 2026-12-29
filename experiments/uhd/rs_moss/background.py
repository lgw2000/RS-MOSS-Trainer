"""Put transparent images on a solid colour. sd-scripts drops the alpha channel, which
exposes whatever colour is stored under transparent pixels (often black)."""
import sys

import numpy as np
from PIL import Image, ImageColor


def loader(original, colour):
    colour = ImageColor.getrgb(colour)[:3]

    def load_image(path, alpha=False):
        with Image.open(path) as image:
            if "A" in image.getbands() or "a" in image.getbands() or "transparency" in image.info:
                image = image.convert("RGBA")
                flat = Image.new("RGBA", image.size, (*colour, 255))
                flat.alpha_composite(image)
                if alpha:  # alpha_mask = true still leaves these areas out of the loss.
                    flat.putalpha(image.getchannel("A"))
                return np.array(flat if alpha else flat.convert("RGB"), np.uint8)
        return original(path, alpha)

    return load_image


def install(stack, colour):
    from library import utils

    original = utils.load_image
    replacement = loader(original, colour)
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] == "library" and getattr(module, "load_image", None) is original:
            stack.callback(setattr, module, "load_image", original)
            module.load_image = replacement
