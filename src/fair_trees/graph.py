"""The serving graph: RGB window in, candidate boxes out. Run by torch here and exported to ONNX."""

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.detection import RetinaNet
from torchvision.models.detection._utils import _topk_min
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import clip_boxes_to_image

from fair_trees.params import IMAGE_MEAN, IMAGE_STD, SIZE_DIVISIBLE

TOPK_CANDIDATES = 1000  # per class and pyramid level


class ServingGraph(nn.Module):
    """Normalise, zero-pad to a multiple of 32, backbone, FPN, heads, anchors, sigmoid, top-k, box decoding.

    Takes ``preprocess.resize_window`` batches, (B, 3, H, W) RGB in [0, 1], and returns ``boxes`` (B, N, 4)
    XYXY in input pixels clipped to H x W, ``scores`` (B, N) and ``labels`` (B, N), class index + 1. The N
    candidates run level by level, class by class within a level, best score first. Every class keeps its
    own top-k, so each has candidates in every image. No confidence threshold or NMS is applied.
    """

    def __init__(self, model: RetinaNet) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.head = model.head
        self.box_coder = model.box_coder
        # Its own generator: one that ran under bfloat16 autocast keeps cell anchors rounded by up to 2 px.
        self.anchor_generator = AnchorGenerator(
            model.anchor_generator.sizes, model.anchor_generator.aspect_ratios
        )
        self.register_buffer("mean", torch.tensor(IMAGE_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGE_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        height, width = image.shape[-2:]
        x = (image - self.mean) / self.std
        x = F.pad(x, (0, -width % SIZE_DIVISIBLE, 0, -height % SIZE_DIVISIBLE))
        features = list(self.backbone(x).values())
        out = self.head(features)
        # every image of a batch has the same anchors, so one image's are enough
        one_image = ImageList(x[:1], [(0, 0)])  # the generator reads the padded size, not the image sizes
        anchors = self.anchor_generator(one_image, [f[:1] for f in features])[0]

        all_scores = out["cls_logits"].sigmoid().transpose(1, 2)  # (B, K, anchors)
        num_classes = self.head.classification_head.num_classes
        class_labels = torch.arange(1, num_classes + 1, device=image.device).view(1, -1, 1)
        boxes, scores, labels = [], [], []
        start = 0
        for f, per_location in zip(features, self.anchor_generator.num_anchors_per_location(), strict=True):
            stop = start + f.shape[-2] * f.shape[-1] * per_location
            level_scores = all_scores[..., start:stop]
            # _topk_min keeps k = min(1000, anchors) dynamic in the traced graph; min() would freeze it
            top, idx = level_scores.topk(_topk_min(level_scores, TOPK_CANDIDATES, -1), dim=-1)
            picked = idx.flatten(1)  # (B, K * k)
            deltas = out["bbox_regression"][:, start:stop]
            deltas = deltas.gather(1, picked.unsqueeze(-1).expand(-1, -1, 4))
            decoded = self.box_coder.decode_single(
                deltas.reshape(-1, 4), anchors[start:stop][picked.reshape(-1)]
            )
            boxes.append(decoded.reshape(deltas.shape))
            scores.append(top.flatten(1))
            labels.append(class_labels.expand_as(idx).flatten(1))
            start = stop
        return (
            clip_boxes_to_image(torch.cat(boxes, 1), (height, width)),
            torch.cat(scores, 1),
            torch.cat(labels, 1),
        )
