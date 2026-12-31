"""Load the task model of a domain. Some releases hold only language weights or a LoRA adapter and are placed on top of `base`."""
import glob, json, os

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer


def load_task_model(cfg):
    kwargs = dict(dtype=torch.bfloat16)
    if "base" not in cfg:
        return AutoModelForImageTextToText.from_pretrained(cfg["task_model"], subfolder=cfg.get("subfolder", ""), **kwargs)
    model = AutoModelForImageTextToText.from_pretrained(cfg["base"], **kwargs)
    path = snapshot_download(cfg["task_model"], allow_patterns=["*.safetensors", "*.json"], ignore_patterns="*/*")
    new = {}
    for file in glob.glob(f"{path}/*.safetensors"):
        for name, w in load_file(file).items():
            name = name.removeprefix("vlm.").removeprefix("base_model.model.")
            if not name.startswith(("model.language_model.", "model.visual.", "lm_head.")):
                name = name.replace("model.", "model.language_model.", 1)
            new[name] = w
    if os.path.exists(f"{path}/adapter_config.json"):
        lora = json.load(open(f"{path}/adapter_config.json"))
        scale, old = lora["lora_alpha"] / lora["r"], model.state_dict()
        names = [n.removesuffix(".lora_A.weight") for n in new if n.endswith(".lora_A.weight")]
        new = {f"{n}.weight": old[f"{n}.weight"].float() + scale * new[f"{n}.lora_B.weight"].float() @ new[f"{n}.lora_A.weight"].float()
               for n in names}
    head = new.pop("lm_head.weight", None)
    model.load_state_dict(new, strict=False)
    if head is not None:
        model.lm_head.weight = nn.Parameter(head.to(torch.bfloat16))
    return model


def load_processor(cfg):
    """Tokenizer and chat template of the task model. Releases without an image processor use the one of the decision model."""
    tokenizer = AutoTokenizer.from_pretrained(cfg["task_model"], subfolder=cfg.get("tokenizer", cfg.get("subfolder", "")))
    try:
        processor = AutoProcessor.from_pretrained(cfg["task_model"], subfolder=cfg.get("subfolder", ""))
        processor.image_processor
    except (OSError, ValueError, AttributeError):
        processor = AutoProcessor.from_pretrained(cfg["decision_model"])
    processor.tokenizer = tokenizer
    processor.chat_template = tokenizer.chat_template or processor.chat_template
    return processor
