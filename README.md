<h1 align="center">
  <img src="assets/logo.svg" height="64" align="middle" alt="Fold logo, an origami crane with one green wing">
  Fold: Adding Decision Capabilities to LLMs with 2&#8209;Bit Weight Deltas
</h1>

<p align="center">
  <a href="https://ahmedheakl.github.io/">Ahmed Heakl</a>,
  <a href="https://python-arch.github.io/">Abdelrahman Elsayed</a>,
  <a href="https://rania-hossam.github.io/">Rania Elbadry</a>,
  <a href="https://amshaker.github.io/">Abdelrahman Shaker</a>,
  <a href="https://sites.google.com/view/fahadkhans">Fahad Khan</a>,
  <a href="https://salman-h-khan.github.io/">Salman Khan</a><br>
  <a href="https://mbzuai.ac.ae/">Mohamed bin Zayed University of Artificial Intelligence</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/arXiv-soon-b31b1b?logo=arxiv&logoColor=white" alt="Paper, soon on arXiv">
  <a href="https://huggingface.co/ahmedheakl/FOLD"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Add--ons-24-ffcc4d" alt="24 add-ons on Hugging Face"></a>
  <a href="domains.yaml"><img src="https://img.shields.io/badge/Task%20models-29-4f46e5" alt="29 task models"></a>
  <a href="#%EF%B8%8F-install"><img src="https://img.shields.io/badge/PyTorch-2.9-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.9"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-1b7256" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Fold in multiple choice, looped verification and candidate selection, with its accuracy gain over the task model">
</p>

A decision model checks the answers of a task model or picks the best of several candidates. Fold stores it inside the task model. The LM head writes with the unchanged weights, and the decision head uses the same weights with a 2-bit add-on that takes 8 to 13% of their memory. On 127 test sets from 28 domains, Fold improves the task accuracy by 8.4% over the task model and by 4.7% over the task model combined with a separate decision model, with more than 40% less weight memory.

## 📢 News

- **31 Dec 2026** The code and [24 add-ons](https://huggingface.co/ahmedheakl/FOLD) are released.

## 📑 Contents

[Method](#-method) · [Install](#%EF%B8%8F-install) · [Data](#%EF%B8%8F-data) · [Train](#-train) · [Use](#-use) · [Evaluate](#-evaluate) · [Citation](#-citation) · [License](#-license)

## 💡 Method

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Two separate models next to Fold with a 2-bit add-on">
</p>

## ⚙️ Install

```bash
git clone https://github.com/ahmedheakl/FOLD && cd FOLD
pip install -e .
```

The code is tested with PyTorch 2.9, Transformers 5.21 and one 40 GB GPU.

## 🗂️ Data

Each line of a JSONL file is one decision with the index of its correct option. Add `"images": ["path.png"]` for visual inputs.

```json
{"state": "Question: What was the revenue in 2019?\nProposed answer: 398", "question": "Is the proposed answer correct for this image?", "options": ["No / false", "Yes / true"], "label": 1}
```

## 🔥 Train

```bash
python train.py safety data/safety/train.jsonl runs/safety
```

The script starts from the task model plus the task vector of the decision model, trains a LoRA adapter and the decision head on the labels, and stores the result in 2 bits. The 29 task models of the paper are listed in `domains.yaml`.

## 🚀 Use

```python
from fold import Fold

fold = Fold("runs/safety")
answer, logprobs = fold.write(messages)          # LM head, weights of the task model
u = fold.decide(state, question, options)        # decision head, log-probability of each option
```

`fold/combine.py` merges the two heads for multiple choice, looped verification and candidate selection.

## 📊 Evaluate

```bash
python evaluate.py runs/safety data/safety/val.jsonl data/safety/test.jsonl
```

The weights of the two heads are fitted on the validation file, and the task accuracy is reported on the test file. The docstrings of `evaluate.py` describe the two extra fields that carry the signal of the LM head.

## 📝 Citation

```bibtex
@article{heakl2026fold,
  title  = {Adding Decision Capabilities to LLMs with 2-Bit Weight Deltas},
  author = {Heakl, Ahmed and Elsayed, Abdelrahman and Elbadry, Rania and Shaker, Abdelrahman and Khan, Fahad and Khan, Salman},
  year   = {2026}
}
```

## 📄 License

Apache-2.0. The prompt and the encoder in `fold/d3.py` follow the [Decision 3.0](https://huggingface.co/vllm-sr/d3) models, see `NOTICE`. The chest X-ray in the figure comes from the SLAKE dataset. Each task model keeps its own license.
