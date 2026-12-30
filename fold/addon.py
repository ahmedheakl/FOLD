"""The 2-bit add-on Q(Delta). Each weight is stored as -1, 0 or 1, with one fp16 scale per group of 128 weights."""
import math
from collections import defaultdict
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

GROUP, MIN_SIZE = 128, 4096
SCALES = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1)  # relative to the largest weight of the group


def quantize(delta):
    x = F.pad(delta.float().flatten(), (0, -delta.numel() % GROUP)).view(-1, GROUP)
    top = x.abs().amax(1, keepdim=True).clamp_min(1e-20)
    best = torch.full_like(top, math.inf)
    q, scale = torch.zeros_like(x), top.clone()
    for f in SCALES:
        s = top * f
        level = (x / s).round().clamp(-1, 1)
        error = (level * s - x).square().sum(1, keepdim=True)
        better = error < best
        q, scale, best = torch.where(better, level, q), torch.where(better, s, scale), torch.where(better, error, best)
    q = (q + 1).to(torch.uint8).view(-1, 4)
    return q[:, 0] | q[:, 1] << 2 | q[:, 2] << 4 | q[:, 3] << 6, scale.flatten().half()


def dequantize(packed, scale, shape):
    q = torch.stack([packed >> k & 3 for k in (0, 2, 4, 6)], 1).view(-1, GROUP).float() - 1
    return (q * scale.float()[:, None]).flatten()[:math.prod(shape)].view(shape)


def build(decision, task):
    """Add-on that turns the task weights into the decision weights. Tensors below 4,096 entries are kept as they are."""
    addon, shapes = {}, {}
    for name, w in decision.items():
        if torch.equal(w, task[name]):
            continue
        if w.numel() < MIN_SIZE:
            addon[f"{name}.x"] = w.contiguous()
        else:
            addon[f"{name}.q"], addon[f"{name}.s"] = quantize(w.float() - task[name].float())
            shapes[name] = list(w.shape)
    return addon, shapes


@contextmanager
def applied(model, addon, shapes):
    """Compute with theta_t + Q(Delta) inside the context. Each layer is converted just before it runs and restored after."""
    layers, saved = defaultdict(list), {}
    for name in {key[:-2] for key in addon}:
        module, _, attr = name.rpartition(".")
        layers[model.get_submodule(module)].append((name, attr))

    def add(module, _):
        for name, attr in layers[module]:
            w = getattr(module, attr)
            saved[name] = module, attr, w
            new = addon.get(f"{name}.x")
            if new is None:
                new = (w.float() + dequantize(addon[f"{name}.q"], addon[f"{name}.s"], shapes[name])).to(w.dtype)
            setattr(module, attr, nn.Parameter(new, requires_grad=False))

    def restore(module, *_):
        for name, attr in layers[module]:
            setattr(module, attr, saved.pop(name)[2])

    hooks = [h for m in layers for h in (m.register_forward_pre_hook(add), m.register_forward_hook(restore))]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()
        for module, attr, w in saved.values():  # only after an error inside a layer
            setattr(module, attr, w)
