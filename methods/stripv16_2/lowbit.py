"""Unchanged V16 binary representation; require V16.2 provenance on reload."""
import torch

from methods.stripv16.lowbit import (
    FORMAT, FAMILIES, PROJECTIONS, MixedProjection, dense_weight, geometry,
    query_coordinates, install_attention, protected_digest, projection_bytes,
    nonpersistent_buffers, restore_checkpoint as _restore_checkpoint,
)
from . import ALGORITHM


def restore_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('algorithm') != ALGORITHM:
        raise ValueError('Not a V16.2 output/DEU checkpoint')
    del saved
    return _restore_checkpoint(path, device)
