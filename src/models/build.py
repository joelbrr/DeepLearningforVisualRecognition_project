"""Model construction: torchvision backbones, optionally with a 9-way head."""
import torch
import torch.nn as nn
from torchvision import models


def build_model(arch='resnet50', weights=None, num_classes=1000, checkpoint=None):
    """Build a torchvision classifier.

    weights:     torchvision weight name ('IMAGENET1K_V1', 'IMAGENET1K_V2') or
                 None for random init. Always pin the exact name: V1 and V2 are
                 different models (V2 was trained with heavy augmentation).
    num_classes: 1000 keeps the ImageNet head; predictions are then mapped to
                 IN-9 at evaluation time. 9 replaces `fc` with a fresh head.
    checkpoint:  path to a {'model': state_dict, ...} file saved by our trainer.
    """
    model = getattr(models, arch)(weights=weights)
    if num_classes != 1000:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location='cpu')
        model.load_state_dict(state['model'])
    return model
