"""Two-bit add-on Q(Delta) of Delta = theta_decision - theta_specialist: three levels {-s, 0, s}, one fp16 scale per group."""
import math
from contextlib import contextmanager
import torch
from torch import nn

GROUP, MIN_SIZE = 128, 4096
FRACTIONS = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1)


def quantize(delta, group=GROUP):
    """delta -> (packed uint8, fp16 scales). The scale of each group minimises the squared error over FRACTIONS of max|delta|."""
    x = delta.float().reshape(-1)
    x = nn.functional.pad(x, (0, -x.numel() % group)).view(-1, group)
    amax = x.abs().amax(1, keepdim=True)
    best = err = scale = None
    for f in FRACTIONS:
        s = (amax * f).clamp_min(1e-20)
        q = torch.clamp(torch.round(x / s), -1, 1)
        e = ((q * s - x) ** 2).sum(1, keepdim=True)
        if best is None:
            best, err, scale = q, e, s
        else:
            m = e < err
            best, err, scale = torch.where(m, q, best), torch.minimum(e, err), torch.where(m, s, scale)
    c = (best + 1).to(torch.uint8).view(-1, 4)
    return c[:, 0] | c[:, 1] << 2 | c[:, 2] << 4 | c[:, 3] << 6, scale.view(-1).half()


def dequantize(packed, scales, shape, group=GROUP):
    c = torch.stack([(packed >> k) & 3 for k in (0, 2, 4, 6)], 1).view(-1, group).float() - 1
    return (c * scales.float()[:, None]).view(-1)[:math.prod(shape)].view(shape)


def build(decision, specialist):
    """State dicts -> add-on tensors: '<name>.q' / '<name>.s' for quantized tensors, '<name>.x' for small ones kept exact."""
    out, shapes = {}, {}
    for k, w in decision.items():
        s = specialist[k]
        if torch.equal(w, s):
            continue
        if w.numel() < MIN_SIZE or not w.is_floating_point():
            out[k + ".x"] = w.contiguous()
            continue
        out[k + ".q"], out[k + ".s"] = quantize(w.float() - s.float())
        shapes[k] = list(w.shape)
    return out, shapes


@contextmanager
def applied(model, addon, shapes):
    """Inside the context, every module with an add-on computes with theta_s + Q(Delta). Its weights are swapped
    right before its forward and restored right after, so only one module's decision weights exist at a time."""
    params = {k[:-2] for k in addon}
    owners = {}
    for name in params:
        mod, _, attr = name.rpartition(".")
        owners.setdefault(model.get_submodule(mod), []).append((name, attr))

    def swap_in(m, args):
        m._fold_saved = []
        for name, attr in owners[m]:
            w = getattr(m, attr)
            v = addon[name + ".x"] if name + ".x" in addon else \
                (w.float() + dequantize(addon[name + ".q"], addon[name + ".s"], shapes[name])).to(w.dtype)
            m._fold_saved.append((attr, w))
            setattr(m, attr, nn.Parameter(v, requires_grad=False))

    def swap_out(m, args, out):
        for attr, w in m._fold_saved:
            setattr(m, attr, w)
        del m._fold_saved

    hooks = [h for m in owners for h in (m.register_forward_pre_hook(swap_in), m.register_forward_hook(swap_out))]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()
