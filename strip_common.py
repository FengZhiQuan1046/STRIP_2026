"""Shared infrastructure for STRIP experiments."""
import json
import logging
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def make_logger(args, *, mode='stripv4'):
    logger = logging.getLogger(mode)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handler = logging.FileHandler(Path(args.log_dir) / f'logging_{mode}.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.addHandler(handler)
    return logger


def log_record(logger, event_type, **fields):
    logger.info(json.dumps(dict(type=event_type, **fields), default=str))


class FactorizedLinear(nn.Module):
    def __init__(self, left, right, bias):
        super().__init__()
        self.register_buffer('left', left)
        self.register_buffer('right', right)
        self.register_buffer('bias', bias)

    def forward(self, inputs):
        return F.linear(F.linear(inputs, self.right.T), self.left, self.bias)


def margins(logits, labels):
    logits = logits.float()
    target = logits.gather(-1, labels[:, None]).squeeze(-1)
    others = logits.scatter(-1, labels[:, None], -torch.inf)
    return target - others.logsumexp(-1)


@torch.no_grad()
def evaluate(model, loader, device, reference=None):
    logits, targets = [], []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits.append(model(**batch).logits.float().cpu())
        targets.append(batch['labels'].cpu())
    logits, targets = torch.cat(logits), torch.cat(targets)
    result = dict(accuracy=(logits.argmax(-1) == targets).float().mean().item(),
                  margin=margins(logits, targets).mean().item(), samples=len(targets))
    if reference is not None:
        result['max_logit_difference'] = (logits - reference).abs().max().item()
    return result, (logits, targets)


@torch.no_grad()
def collect_guide(model, modules, loader, device):
    records = {name: [] for name in modules}
    handles = []
    mask = None
    for name, module in modules.items():
        def capture(layer, inputs, name=name):
            records[name].append(inputs[0].detach()[mask].cpu())

        handles.append(module.base_layer.register_forward_pre_hook(capture))
    try:
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items() if isinstance(value, torch.Tensor)}
            mask = batch['attention_mask'].bool()
            if hasattr(model, 'guide_attention_mask'):
                mask = model.guide_attention_mask(mask)
            model(**batch)
    finally:
        for handle in handles:
            handle.remove()
    return records


