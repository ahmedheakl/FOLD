"""Fold: one specialist that writes with its own weights and decides with theta_s + Q(Delta) and a linear head W."""
import json
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor

from .addon import applied
from .encoder import encode
from .prompt import messages


class Fold:
    def __init__(self, repo, domain, device="cuda"):
        get = lambda f: hf_hub_download(repo, f"{domain}/{f}")
        self.cfg = json.load(open(get("config.json")))
        self.model = AutoModelForImageTextToText.from_pretrained(self.cfg["specialist"], dtype=torch.bfloat16).to(device).eval()
        self.writer = AutoProcessor.from_pretrained(self.cfg["specialist"])
        self.decider = AutoProcessor.from_pretrained(self.cfg["decision_model"])
        addon = load_file(get("addon.safetensors"), device=device)
        self.W = addon.pop("head").float()  # [255, d]
        self.addon, self.shapes = addon, self.cfg["shapes"]
        self.labels, self.device = self.cfg["labels"], device

    @torch.no_grad()
    def write(self, msgs, images=None, max_new_tokens=512, **sampling):
        """The specialist's answer and its token log-probabilities (greedy unless sampling args are given)."""
        text = self.writer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        x = self.writer(text=[text], images=images, return_tensors="pt").to(self.device)
        out = self.model.generate(**x, max_new_tokens=max_new_tokens, do_sample=bool(sampling), **sampling,
                                  output_scores=True, return_dict_in_generate=True)
        ids = out.sequences[0, x.input_ids.shape[1]:]
        lp = torch.stack([s[0].log_softmax(-1)[t] for s, t in zip(out.scores, ids)])
        keep = ids != self.writer.tokenizer.eos_token_id
        return self.writer.decode(ids[keep], skip_special_tokens=True), lp[keep]

    @torch.no_grad()
    def decide(self, state, question, options, images=None):
        """log p(o_k | x, y, q) for every option: one forward pass of theta_s + Q(Delta), then softmax(W h) over k <= n."""
        with applied(self.model, self.addon, self.shapes):
            h = hidden(self.model, self.decider, state, question, options, self.labels, images, self.device)
        return (h.float() @ self.W[:len(options)].T).log_softmax(-1)[0]


def hidden(model, proc, state, question, options, labels, images, device):
    """Final-layer hidden state of the last prompt token, h = phi(T(x, y, q); theta)."""
    msgs = messages(state, question, options, labels[:len(options)], len(images or []))
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    x = proc(text=[text], images=images or None, return_tensors="pt").to(device)
    bb = model.model
    emb = bb.get_input_embeddings()(x.input_ids)
    mrope = None
    if images:
        img = x.input_ids == model.config.image_token_id
        feat = torch.cat(list(bb.get_image_features(x.pixel_values, x.image_grid_thw, return_dict=True).pooler_output))
        emb = emb.masked_scatter(img[..., None], feat.to(emb.dtype))
        mrope = bb.compute_3d_position_ids(input_ids=x.input_ids, image_grid_thw=x.image_grid_thw, video_grid_thw=None,
                                           inputs_embeds=emb, attention_mask=x.attention_mask, past_key_values=None,
                                           mm_token_type_ids=img.long())
    return encode(bb.language_model, emb, x.attention_mask, mrope)[:, -1]
