from dataclasses import dataclass
from PIL import Image, ImageOps


@dataclass(frozen=True)
class Transform:
    source: tuple
    region: tuple
    policy: str


def prepare(image, policy="stretch"):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    if policy == "stretch":
        size = (512, 512)
    elif policy == "fit":
        size = tuple(max(1, round(x * 512 / max(w, h))) for x in (w, h))
    else:
        raise ValueError("Unknown preprocessing policy")
    small = rgb.resize(size, Image.Resampling.BILINEAR)
    x, y = ((512 - size[0]) // 2, (512 - size[1]) // 2)
    canvas = Image.new("RGB", (512, 512), "white")
    canvas.paste(small, (x, y))
    return canvas, Transform((w, h), (x, y, x + size[0], y + size[1]), policy)


def restore(mask, transform):
    return mask.crop(transform.region).resize(
        transform.source, Image.Resampling.NEAREST
    )
