"""Train the decision pass of one domain and write its add-on.   python train.py --domain ocr --out runs/ocr"""
import argparse, glob, json, math, os
import torch
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor

from fold.addon import build
from fold.model import hidden

DATA, BATCH, LR = "ahmedheakl/fold-data", 32, 1e-4


class LoRA(nn.Module):
    def __init__(self, base, r=32, alpha=64):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + (F.linear(F.linear(x.float(), self.A), self.B) * self.s).to(y.dtype)

    def merged(self, scale=1.0):
        return (self.base.weight.float() + scale * self.s * self.B @ self.A).to(self.base.weight.dtype)


def tensors(repo):
    d = snapshot_download(repo, allow_patterns=["model*.safetensors"])
    sd = {k.removeprefix("model."): v for f in sorted(glob.glob(f"{d}/model*.safetensors")) for k, v in load_file(f).items()}
    return {k: v for k, v in sd.items() if "mtp" not in k}


def main(domain, out, device="cuda"):
    cfg = yaml.safe_load(open("domains.yaml"))[domain]
    model = AutoModelForImageTextToText.from_pretrained(cfg["specialist"], dtype=torch.bfloat16)
    bb = model.model
    spec = {k: v.clone() for k, v in bb.state_dict().items()}
    if cfg.get("start", "task_vector") == "task_vector":  # theta_s + tau_d, tau_d = theta_d - theta_0
        d3, base = tensors(cfg["decision_model"]), tensors(cfg["base"])
        bb.load_state_dict({k: (v.float() + d3[k].float() - base[k].float()).to(v.dtype)
                            for k, v in spec.items() if k in d3 and k in base}, strict=False)
    bb.requires_grad_(False).to(device)
    head0 = load_file(hf_hub_download(cfg["decision_model"], "readout.safetensors"))["weight"].float().to(device)
    W = nn.Parameter(head0.clone())
    labels = json.load(open(hf_hub_download(cfg["decision_model"], "decision_config.json")))["codes"]
    proc = AutoProcessor.from_pretrained(cfg["decision_model"])

    loras = {}
    for name, m in list(bb.language_model.layers.named_modules()):
        for child, lin in list(m.named_children()):
            if isinstance(lin, nn.Linear):
                loras[f"language_model.layers.{name}.{child}"] = l = LoRA(lin)
                setattr(m, child, l)

    data = load_dataset(DATA, domain, split="train").shuffle(seed=0)
    order = [i % len(data) for i in range(int(len(data) * cfg.get("epochs", 1)))]
    steps, warm = len(order) // BATCH, max(1, len(order) // BATCH // 20)
    params = [p for l in loras.values() for p in (l.A, l.B)] + [W]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    lr = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    for step in range(steps):
        total = 0.0
        for i in order[step * BATCH:(step + 1) * BATCH]:
            ex = data[i]
            h = hidden(model, proc, ex["state"], ex["question"], ex["options"], labels, ex["images"], device)
            loss = F.cross_entropy(h.float() @ W[:len(ex["options"])].T, torch.tensor([ex["label"]], device=device)) / BATCH
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        if step % 10 == 0:
            print(f"step {step}/{steps} loss {total:.4f}", flush=True)

    scale = cfg.get("scale", 1.0)  # WiSE-FT style interpolation of the trained difference
    decision = {k.replace(".base.", "."): v for k, v in bb.state_dict().items() if not k.endswith((".A", ".B"))}
    decision.update({f"{k}.weight": l.merged(scale) for k, l in loras.items()})
    addon, shapes = build({f"model.{k}": v.cpu() for k, v in decision.items()}, {f"model.{k}": v for k, v in spec.items()})
    os.makedirs(out, exist_ok=True)
    save_file({**addon, "head": (head0 + scale * (W.detach() - head0)).cpu()}, f"{out}/addon.safetensors")
    json.dump(dict(domain=domain, kind=cfg["kind"], specialist=cfg["specialist"], decision_model=cfg["decision_model"], labels=labels,
                   shapes=shapes), open(f"{out}/config.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--domain", required=True)
    p.add_argument("--out", required=True)
    main(**vars(p.parse_args()))
