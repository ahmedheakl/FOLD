<p align="center">
  <img src="assets/logo.svg" width="150" alt="Fold logo, an origami crane with one green wing">
</p>

<h1 align="center">Fold</h1>

<p align="center">
  <b>Adding Decision Capabilities to LLMs with 2-Bit Weight Deltas</b><br>
  Ahmed Heakl, Abdelrahman Elsayed, Rania Elbadry, Abdelrahman Shaker, Fahad Khan, Salman Khan<br>
  Mohamed bin Zayed University of Artificial Intelligence
</p>

A model that writes answers is often paired with a second model that checks them. Fold keeps only the first model and stores the second as a small weight difference. The LM head writes with the unchanged weights of the task model. The decision head uses the same weights with a 2-bit add-on that takes 8 to 13% of the memory of the task model.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Two separate models next to Fold with a 2-bit add-on">
</p>

On 127 test sets from 28 domains, Fold improves the task accuracy by 8.4% over the task model and by 4.7% over the task model combined with a separate decision model, with more than 40% less weight memory.

## Install

```bash
git clone https://github.com/ahmedheakl/FOLD && cd FOLD
pip install -e .
```

The code is tested with PyTorch 2.9, Transformers 5.21 and one 40 GB GPU.

## Data

Each line of a JSONL file is one decision with the index of its correct option. Add `"images": ["path.png"]` for visual inputs.

```json
{"state": "Question: What was the revenue in 2019?\nProposed answer: 398", "question": "Is the proposed answer correct for this image?", "options": ["No / false", "Yes / true"], "label": 1}
```

## Train

```bash
python train.py safety data/safety/train.jsonl runs/safety
```

The script starts from the task model plus the task vector of the decision model, trains a LoRA adapter and the decision head on the labels, and stores the result in 2 bits. The 29 task models of the paper are listed in `domains.yaml`.

## Use

```python
from fold import Fold

fold = Fold("runs/safety")
answer, logprobs = fold.write(messages)          # LM head, weights of the task model
u = fold.decide(state, question, options)        # decision head, log-probability of each option
```

`fold/combine.py` merges the two heads for multiple choice, looped verification and candidate selection.

## Evaluate

```bash
python evaluate.py runs/safety data/safety/val.jsonl data/safety/test.jsonl
```

The weights of the two heads are fitted on the validation file, and the task accuracy is reported on the test file. The docstrings of `evaluate.py` describe the two extra fields that carry the signal of the LM head.

## Citation

```bibtex
@article{heakl2026fold,
  title  = {Adding Decision Capabilities to LLMs with 2-Bit Weight Deltas},
  author = {Heakl, Ahmed and Elsayed, Abdelrahman and Elbadry, Rania and Shaker, Abdelrahman and Khan, Fahad and Khan, Salman},
  year   = {2026}
}
```

## License

Apache-2.0. The prompt and the encoder in `fold/d3.py` follow the [Decision 3.0](https://huggingface.co/vllm-sr/d3) models, see `NOTICE`. The chest X-ray in the figure comes from the SLAKE dataset. Each task model keeps its own license.
