# Prompt encoder of the d3 decision models (vllm-sr/d3, Apache-2.0), see NOTICE.
# Full-attention layers read the whole prompt (no causal mask), Gated DeltaNet layers stay causal.
import torch
from transformers.masking_utils import create_recurrent_attention_mask


def encode(lm, embeds, mask, mrope=None):
    """lm: Qwen3.5 text model, embeds [B, L, D], mask [B, L] (left padding), mrope [3, B, L] or None -> [B, L, D]."""
    B, L = mask.shape
    pos = None
    if mrope is None:
        ramp = torch.arange(L, device=embeds.device).view(1, 1, -1).expand(4, B, -1)
        pos, mrope = ramp[0], ramp[1:]
    rope = lm.rotary_emb(embeds, mrope)
    keys = mask.bool()[:, None, None, :]
    scan = create_recurrent_attention_mask(config=lm.config, inputs_embeds=embeds, attention_mask=mask,
                                           past_key_values=None, position_ids=pos)
    h = embeds
    for layer, kind in zip(lm.layers, lm.config.layer_types):
        h = layer(h, position_embeddings=rope, attention_mask=keys if kind == "full_attention" else scan,
                  position_ids=pos, past_key_values=None, use_cache=False)
    return lm.norm(h)
