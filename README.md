# able-origin

A 29.9M-parameter language model built from a blank file — architecture, tokenizer, and weights all original. Trained in 9 hours on one gaming GPU.

**[Try it live](https://huggingface.co/spaces/ibteka/able-origin)** · **[Download the weights](https://github.com/insomniac-asif/able-origin/releases/tag/v1.0)** · **[Read how it was built](https://absentbornlabs.org/writing/model-from-scratch/)**

![params](https://img.shields.io/badge/params-29.9M-DC143C)
![tokens](https://img.shields.io/badge/training_tokens-2.0B-DC143C)
![val loss](https://img.shields.io/badge/val_loss-1.341-DC143C)
![gpu](https://img.shields.io/badge/GPU-1x_RTX_3070_Ti_8GB-DC143C)
![license](https://img.shields.io/badge/license-Apache--2.0-DC143C)

## What this is

A decoder-only transformer where every line was written from scratch: no forked code, no base model, no inherited weights. The tokenizer is a byte-level BPE (vocab 8192) trained on the raw corpus. The architecture uses standard published techniques — RMSNorm, RoPE, SwiGLU, tied embeddings — implemented originally, not copied.

This is the open track of the lab. A separate closed finetune (Able 1.0) powers internal tools and is not this repo.

Trained on [TinyStories](https://arxiv.org/abs/2305.07759) (Eldan & Li, 2023): 458.3M tokens encoded with our own tokenizer, ~2.0B tokens seen over 61,894 steps.

## Sample output

> Once upon a time there was a little girl named Jane. She was three years old and liked to play in the garden. One day, Jane and her daddy went to the park. Jane saw a tall tree with lots of leaves and she was excited. She ran up to the tree and started to climb it. She went higher and higher until she reached the top. As she looked around, she noticed something shiny on the ground.

Unedited, from the final checkpoint.

## Architecture

| Component | Value |
|---|---|
| Type | Decoder-only transformer |
| Parameters | 29.9M |
| Layers | 8 |
| d_model | 512 |
| Attention heads | 8 |
| Context length | 512 |
| Vocab | 8192 (own byte-level BPE) |
| Norm | RMSNorm (pre-norm) |
| Positional encoding | RoPE |
| FFN | SwiGLU |
| Embeddings | Tied input/output |

## Training pipeline

```mermaid
flowchart LR
    A[TinyStories corpus] --> B[Own byte-level BPE<br/>vocab 8192]
    B --> C[458.3M tokens<br/>uint16 memmap]
    C --> D[train.py<br/>9.0h on 1x RTX 3070 Ti<br/>64-87k tok/s]
    D --> E[checkpoints<br/>best val loss 1.341]
```

Training config: bf16 autocast, fused AdamW, cosine schedule with warmup, batch 32 × seq 512 × grad accum 2, gradient clipping at 1.0. The run hit its `--max-hours 9` stop cleanly at step 61,894.

## Reproduce

```bash
pip install torch numpy tokenizers
python prepare_data.py            # trains the BPE tokenizer, encodes the corpus to memmap bins
python train.py --max-hours 9     # resume-safe; checkpoints every 500 steps
```

Data prep takes roughly an hour (tokenizer training plus encoding 458M tokens). Training ran 9.0 hours on a 3070 Ti at 64–87k tok/s; slower cards scale proportionally.

## Run the trained weights

The [v1.0 release](https://github.com/insomniac-asif/able-origin/releases/tag/v1.0) carries `able-origin-fp16.pt` (68MB): the state dict in fp16 plus the config, step, and validation loss. Cast back to float32 on load — at a fixed seed it generates identically to the fp32 checkpoint.

```python
import torch
from model import AbleOrigin, OriginConfig

ckpt = torch.load("able-origin-fp16.pt", map_location="cpu")
model = AbleOrigin(OriginConfig(**ckpt["cfg"]))
model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
model.eval()
```

The tokenizer lives in `tokenizer/` (`vocab.json` + `merges.txt`); load it with `ByteLevelBPETokenizer`. It runs at roughly 48 tokens/second on a plain CPU, so no GPU is needed to try it.

## Results

| Step | Val loss |
|---|---|
| 500 | 2.379 |
| 1,000 | 1.964 |
| 1,500 | 1.837 |
| 42,000 | 1.374 |
| 61,894 (final) | 1.344 |
| best | **1.341** |

Coherent multi-sentence prose emerged around step 2,000 (~16 minutes in).

## Honest limits

- **Register.** TinyStories only. It writes children's stories. It does not answer questions, follow instructions, or know facts about the world.
- **Originality scope.** The *implementation* is original; the architectural blocks (RMSNorm, RoPE, SwiGLU) are standard published techniques, not novel math. No model on earth invents its own math from scratch, and this one does not claim to.
- **Scale.** 30M parameters is a research artifact, not an assistant.

## Roadmap

- **able-bench** — a seeded benchmark harness for 8GB-scale architecture research, with a published noise floor so small deltas can be honestly interpreted.
- **honest-drift** — a controlled study of how delta-rule linear attention degrades under quantization.
- **The Child** — ONNX in-browser deployment: the model living on the lab's website, asleep whenever the home GPU is training.

---

Built at Absent Born Labs — [absentbornlabs.org](https://absentbornlabs.org)
