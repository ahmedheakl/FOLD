# Fold

Code for *Folding a Decision Model into a Task Specialist* (ICML 2027 submission).

A task specialist writes answers with its own weights. Fold adds a 2-bit add-on `Q(Δ)` and a linear head `W`, so the
same weights also run a decision pass that scores the specialist's answer or picks one of several options. The add-on
starts from the task vector of a decision model (d3) and is trained on decision labels; it takes about 12% of the
specialist's size.

## Install

```bash
pip install -e .
```

## Use

```python
from fold import Fold

fold = Fold("ahmedheakl/fold", "drive")          # downloads the specialist and the add-on
answer, logprobs = fold.write(messages, images)  # the specialist, unchanged
u = fold.decide(state, question, options, images)  # log p(o | x, y, q) for every option
```

## Train and evaluate

```bash
python train.py --domain drive --out runs/drive    # one domain, one epoch, LoRA r32 on top of theta_s + tau_d
python evaluate.py --domain drive                  # task accuracy on the full test split
```

Training and evaluation read `ahmedheakl/fold-data`, one subset per domain with `train`, `validation` and `test`
splits. `domains.yaml` lists the specialist, the decision model and the training settings of every domain.

## Layout

```
fold/prompt.py    prompt template T(x, y, q) of the decision pass
fold/encoder.py   prompt encoder (full attention over the prompt)
fold/addon.py     2-bit add-on: quantize, apply layer by layer
fold/model.py     Fold: write() and decide()
fold/combine.py   combination with the writer's signals, regeneration of low-confidence answers
train.py          training of the decision pass, export of the add-on
evaluate.py       task accuracy
domains.yaml      the 29 domains of the paper
```

## License

Apache-2.0. The prompt format and the prompt encoder follow the d3 models (vllm-sr/d3, Apache-2.0), see NOTICE.
Each specialist keeps its own license; Fold's add-ons do not contain specialist weights.
