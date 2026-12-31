"""Train the decision pass of one domain and store its 2-bit add-on.

python train.py safety data/safety/train.jsonl runs/safety
"""
import argparse, glob, json, math, os, random

import torch
import torch.nn.functional as F
import yaml
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoProcessor

from fold.addon import build
from fold.model import log_probs
from fold.task_model import load_task_model

DECISION = {"0.8B": "vllm-sr/d3-lite", "2B": "vllm-sr/d3-nano", "4B": "vllm-sr/d3-mini"}
BATCH, LR = 32, 1e-4


class LoRA(nn.Module):
    def __init__(self, base, r=32, alpha=64):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        y = self.base(x)
        return y + (self.scale * (x.float() @ self.A.T @ self.B.T)).to(y.dtype)

    def merged(self):
        return (self.base.weight.float() + self.scale * self.B @ self.A).to(self.base.weight.dtype)


def weights(repo):
    path = snapshot_download(repo, allow_patterns="*.safetensors")
    files = sorted(glob.glob(f"{path}/model*.safetensors"))
    return {k.removeprefix("model."): v.float() for f in files for k, v in load_file(f).items()}


def add_task_vector(body, decision_model, base_model):
    """theta_t + tau_d, where tau_d = theta_d - theta_0."""
    theta_d, theta_0 = weights(decision_model), weights(base_model)
    body.load_state_dict({k: (v + theta_d[k] - theta_0[k]).to(v.dtype) for k, v in body.state_dict().items()
                          if k in theta_d and k in theta_0}, strict=False)


def load_rows(path):
    from PIL import Image
    rows = [json.loads(line) for line in open(path)]
    for r in rows:
        r["images"] = [Image.open(p).convert("RGB") for p in r.get("images") or []]
    return rows


def main(domain, data, out, micro):
    cfg = yaml.safe_load(open("domains.yaml"))[domain]
    d3 = DECISION[cfg["size"]]
    model = load_task_model(cfg)
    body = model.model
    task = {k: v.clone() for k, v in body.state_dict().items()}

    if cfg.get("start") != "task_model":
        add_task_vector(body, d3, f"Qwen/Qwen3.5-{cfg['size']}")
    model.requires_grad_(False).cuda()
    W = nn.Parameter(load_file(hf_hub_download(d3, "readout.safetensors"))["weight"].float().cuda())
    codes = json.load(open(hf_hub_download(d3, "decision_config.json")))["codes"]
    processor = AutoProcessor.from_pretrained(d3)

    loras = {}
    for name, module in list(body.language_model.layers.named_modules()):
        for child, layer in list(module.named_children()):
            if isinstance(layer, nn.Linear):
                loras[f"language_model.layers.{name}.{child}"] = lora = LoRA(layer)
                setattr(module, child, lora)

    rows = load_rows(data)
    order = [i for e in range(cfg.get("epochs", 1)) for i in random.Random(e).sample(range(len(rows)), len(rows))]
    steps = len(order) // BATCH
    warmup = max(1, steps // 20)
    params = [p for l in loras.values() for p in (l.A, l.B)] + [W]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup else
                                                 0.5 + 0.5 * math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
    for step in range(steps):
        batch = [rows[i] for i in order[step * BATCH:(step + 1) * BATCH]]
        total = 0
        for part in (batch[i:i + micro] for i in range(0, BATCH, micro)):
            label = torch.tensor([r["label"] for r in part]).cuda()
            loss = F.nll_loss(log_probs(model, processor, codes, W, part), label, reduction="sum") / BATCH
            loss.backward()
            total += loss.item()
        nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step(), schedule.step(), optimizer.zero_grad()
        if step % 10 == 0:
            print(f"step {step}/{steps}  loss {total:.4f}", flush=True)

    decision = {k.replace(".base.", "."): v for k, v in body.state_dict().items() if not k.endswith((".A", ".B"))}
    decision |= {f"{k}.weight": l.merged() for k, l in loras.items()}
    addon, shapes = build({f"model.{k}": v.detach() for k, v in decision.items()},
                          {f"model.{k}": v.cuda() for k, v in task.items()})
    os.makedirs(out, exist_ok=True)
    save_file({"W": W.detach(), **addon}, f"{out}/addon.safetensors")
    source = {k: cfg[k] for k in ("task_model", "base", "subfolder", "tokenizer") if k in cfg}
    json.dump(dict(source, decision_model=d3, codes=codes, shapes=shapes), open(f"{out}/config.json", "w"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domain")
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--micro", type=int, default=8, help="rows per forward pass")
    main(**vars(p.parse_args()))
