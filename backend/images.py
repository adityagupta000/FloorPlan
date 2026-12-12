import warnings
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

NAMES = ("background", "wall", "door", "window", "floor")
PALETTE = np.array(
    [
        [246, 246, 243],
        [184, 192, 204],
        [199, 107, 67],
        [56, 189, 248],
        [229, 211, 179],
    ],
    dtype=np.uint8,
)


class Problem(Exception):
    def __init__(self, code, status=400):
        self.code, self.status = code, status
        super().__init__(code)


def decode_upload(stream, name, cfg):
    suffix = Path(name or "").suffix.lower()
    expected = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}.get(suffix)
    if not expected:
        raise Problem("unsupported_format", 415)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(stream) as image:
                if image.format != expected:
                    raise Problem("format_mismatch", 415)
                if (
                    max(image.size) > cfg.side
                    or image.width * image.height > cfg.pixels
                ):
                    raise Problem("image_limit", 413)
                if getattr(image, "n_frames", 1) != 1:
                    raise Problem("multiframe_unsupported", 415)
                image.verify()
            stream.seek(0)
            with Image.open(stream) as original:
                rgba = ImageOps.exif_transpose(original).convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
                return rgb
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise Problem("image_limit", 413) from None
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError):
        raise Problem("invalid_image", 422) from None


def validate_labels(array):
    if (
        array.ndim != 2
        or array.dtype != np.uint8
        or not array.size
        or array.max() >= len(NAMES)
    ):
        raise Problem("invalid_labels", 422)
    return array


def read_mask(path, size=None):
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "L" or (size and size != image.size):
            raise Problem("invalid_mask_format", 422)
        return validate_labels(np.array(image))


def render_labels(labels):
    validate_labels(labels)
    return Image.fromarray(labels), Image.fromarray(PALETTE[labels])
