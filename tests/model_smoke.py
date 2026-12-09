"""Offline model integration check with an explicitly untrained checkpoint."""

import hashlib
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
import torch
from backend.model import ResNet50_UNet_Attention
from backend.inference import Predictor


def main():
    torch.manual_seed(12)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "fixture.pth"
        net = ResNet50_UNet_Attention()
        torch.save({"model_state_dict": net.state_dict()}, path)
        del net
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        try:
            Predictor.load(path, "wrong")
        except ValueError:
            pass
        else:
            raise AssertionError("An untrusted checkpoint was accepted")
        model = Predictor.load(path, sha.upper(), policy="fit", rotations=4)
        img = Image.new("RGB", (96, 53), "white")
        a = model.predict(img)
        b = model.predict(img)
        assert (
            a.shape == (53, 96)
            and a.dtype == np.uint8
            and a.max() < 5
            and np.array_equal(a, b)
        )
        print(
            "PASS: strict hash and state load; offline four-rotation CPU inference repeated at 96x53"
        )


if __name__ == "__main__":
    main()
