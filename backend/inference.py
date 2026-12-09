"""Trusted model lifecycle. Importing this module performs no model or file IO."""

import hashlib
import os
from pathlib import Path
import numpy as np
from PIL import Image
from .images import validate_labels
from .preprocessing import prepare, restore


class Predictor:
    def __init__(self, model, device, policy, rotations, identity):
        self.model, self.device, self.policy, self.rotations, self.identity = (
            model,
            device,
            policy,
            rotations,
            identity,
        )

    @classmethod
    def load(cls, path, expected_sha, device="cpu", policy="stretch", rotations=4):
        import torch
        from .model import ResNet50_UNet_Attention

        if rotations not in (1, 4) or policy not in ("stretch", "fit"):
            raise ValueError("Invalid model configuration")
        with Path(path).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != expected_sha.lower():
                raise ValueError("Checkpoint hash mismatch")
            stream.seek(0)
            state = torch.load(stream, map_location="cpu", weights_only=True)
        model = ResNet50_UNet_Attention(num_classes=5, weights=None)
        model.load_state_dict(state.get("model_state_dict", state), strict=True)
        model.to(device).eval()
        obj = cls(
            model, device, policy, rotations, f"{actual}:{policy}:{rotations}:{device}"
        )
        obj.predict(Image.new("RGB", (32, 48), "white"))
        return obj

    @classmethod
    def env(cls):
        return cls.load(
            os.environ["FP_CHECKPOINT"],
            os.environ["FP_CHECKPOINT_SHA256"],
            os.getenv("FP_DEVICE", "cpu"),
            os.getenv("FP_PREPROCESS", "stretch"),
            int(os.getenv("FP_TTA", "4")),
        )

    def predict(self, image):
        import torch
        from torchvision.transforms.functional import normalize, to_tensor

        canvas, transform = prepare(image, self.policy)
        x = (
            normalize(to_tensor(canvas), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            .unsqueeze(0)
            .to(self.device)
        )
        total = None
        with torch.inference_mode():
            for k in range(self.rotations):
                logits = self.model(torch.rot90(x, k, (-2, -1)))
                if (
                    logits.ndim != 4
                    or logits.shape[:2] != (1, 5)
                    or not torch.isfinite(logits).all()
                ):
                    raise ValueError("Invalid model output")
                logits = torch.nn.functional.interpolate(
                    logits, (512, 512), mode="bilinear", align_corners=False
                )
                probs = torch.rot90(logits.softmax(1), -k, (-2, -1))
                total = probs if total is None else total.add_(probs)
            mask = total.argmax(1)[0].to(torch.uint8).cpu().numpy()
        return validate_labels(np.array(restore(Image.fromarray(mask), transform)))


def run_segmentation(input_image_path, output_mask_path, predictor=None):
    with Image.open(input_image_path) as image:
        labels = (predictor or Predictor.env()).predict(image)
    Image.fromarray(labels).save(output_mask_path, format="PNG")
    return True
