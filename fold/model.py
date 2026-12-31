import json, os

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoProcessor

from .addon import applied
from .d3 import encode, prompt
from .task_model import load_processor, load_task_model


class Fold:
    """A task model that writes with its own weights and decides with a 2-bit add-on and the decision head W."""

    def __init__(self, path, device="cuda"):
        if not os.path.isdir(path):  # name of a released add-on, for example "safety"
            path = f"{snapshot_download('ahmedheakl/FOLD', allow_patterns=f'{path}/*')}/{path}"
        self.cfg = json.load(open(f"{path}/config.json"))
        self.addon = load_file(f"{path}/addon.safetensors", device=device)
        self.W = self.addon.pop("W").float()
        self.model = load_task_model(self.cfg).to(device).eval()
        self.task_processor = load_processor(self.cfg)
        self.decision_processor = AutoProcessor.from_pretrained(self.cfg["decision_model"])

    @torch.no_grad()
    def write(self, messages, images=None, max_new_tokens=512, **sampling):
        """LM-head pass. Returns the answer and the log-probability of each token."""
        text = self.task_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        x = self.task_processor(text=[text], images=images, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=bool(sampling), **sampling,
                                  output_logits=True, return_dict_in_generate=True)
        ids = out.sequences[0, x.input_ids.shape[1]:]
        logp = torch.cat(out.logits).float().log_softmax(-1).gather(1, ids[:, None])[:, 0]
        return self.task_processor.decode(ids, skip_special_tokens=True), logp

    def decide(self, state, question, options, images=None):
        """Decision pass. Returns u(o) = log p(o | x, y, q) for each option."""
        return self.decide_batch([dict(state=state, question=question, options=options, images=images)])[0]

    @torch.no_grad()
    def decide_batch(self, rows):
        with applied(self.model, self.addon, self.cfg["shapes"]):
            u = log_probs(self.model, self.decision_processor, self.cfg["codes"], self.W, rows)
        return [v[:len(r["options"])] for v, r in zip(u, rows)]


def log_probs(model, processor, codes, W, rows):
    """Softmax of W h over the options of each row, where h is the last hidden state of the prompt."""
    images = [i for r in rows for i in r.get("images") or []]
    text = [processor.apply_chat_template(prompt(r["state"], r["question"], r["options"], codes, len(r.get("images") or [])),
                                          tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    processor.tokenizer.padding_side = "left"
    x = processor(text=text, images=images or None, padding=True, return_tensors="pt").to(W.device)
    body, mrope = model.model, None
    emb = body.get_input_embeddings()(x.input_ids)
    if images:
        at = x.input_ids == model.config.image_token_id
        feat = torch.cat(list(body.get_image_features(x.pixel_values, x.image_grid_thw, return_dict=True).pooler_output))
        emb = emb.masked_scatter(at[..., None], feat.to(emb.dtype))
        mrope = body.compute_3d_position_ids(input_ids=x.input_ids, image_grid_thw=x.image_grid_thw, inputs_embeds=emb,
                                             attention_mask=x.attention_mask, mm_token_type_ids=at.long())
    h = encode(body.language_model, emb, x.attention_mask, mrope)[:, -1]
    n = torch.tensor([len(r["options"]) for r in rows], device=W.device)
    logits = h.float() @ W.T
    return logits.masked_fill(torch.arange(len(W), device=W.device) >= n[:, None], -torch.inf).log_softmax(-1)
