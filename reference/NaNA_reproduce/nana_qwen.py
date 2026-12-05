"""NaNA down-projection SVD and causal interventions for Qwen3 SwiGLU MLPs."""
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def decompose(weight, driver="gesvd"):
    """W[out,in] = U diag(s) Vh. Compute FP32, reduced, full-rank SVD."""
    matrix = weight.detach().float()
    kwargs = {"driver": driver} if matrix.is_cuda else {}
    # cuSOLVER gesvd expects the tall orientation.
    left, singular, right = torch.linalg.svd(matrix.T.contiguous(), full_matrices=False, **kwargs)
    return right.T.contiguous(), singular, left.T.contiguous()


def contributions(factors, activation, target_direction):
    u, singular, vh = factors
    detector = singular * (vh @ activation.float())
    effector = u.T @ target_direction.float()
    return detector * effector, detector, effector


def positive_indices(scores, k):
    count = min(k, int((scores > 0).sum().item()))
    return torch.topk(scores, count).indices


def projected_output(factors, activation, indices):
    u, singular, vh = factors
    return u[:, indices] @ (singular[indices] * (vh[indices] @ activation.float()))


@contextmanager
def capture_inputs(model):
    activations = {}
    handles = []
    for layer_id, layer in enumerate(model.model.layers):
        def capture(module, inputs, layer_id=layer_id):
            activations[layer_id] = inputs[0][0, -1].detach().float().clone()
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(capture))
    try:
        yield activations
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def intervene(model, factors, selection, mode, method="sca", alpha=0.0):
    """Change only the final position. Fixed clean-pass indices, live activations.

    All attention, residual connections, RMSNorm, gate and up projections execute
    normally. Rank-one contributions are evaluated without materializing W_k.
    """
    handles = []
    for layer_id, indices in selection.items():
        layer = model.model.layers[layer_id]
        def hook(module, inputs, output, layer_id=layer_id, indices=indices):
            activation = inputs[0][0, -1].float()
            if method == "neuron":
                selected = F.linear(activation[indices], module.weight[:, indices].float())
            else:
                selected = projected_output(factors[layer_id], activation, indices)
            bias = module.bias.float() if module.bias is not None else 0.0
            if mode == "reconstruct":
                modified = selected + bias
            elif mode == "ablate":
                modified = output[0, -1].float() - selected
            elif mode == "scale":
                modified = output[0, -1].float() + alpha * selected
            else:
                raise ValueError(f"Unknown intervention mode {mode}")
            result = output.clone()
            result[0, -1] = modified.to(output.dtype)
            return result
        handles.append(layer.mlp.down_proj.register_forward_hook(hook))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
