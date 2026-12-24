"""Reuse V16 tensor packing; require a distinct allocation identity on reload."""
import torch
from methods.stripv16.lowbit import (FORMAT, FAMILIES, PROJECTIONS, geometry, dense_weight,
    query_coordinates, install_attention, protected_digest, nonpersistent_buffers)
from methods.stripv16.lowbit import restore_checkpoint as _restore

ALGORITHM = 'stripv16_1_joint_package_allocation_v1'


def restore_checkpoint(path, device='cpu'):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('algorithm') != ALGORITHM:
        raise ValueError('Expected V16.1 joint-package allocation checkpoint')
    del saved
    return _restore(path, device)
