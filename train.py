"""Pretrain able-origin from random initialization on one retail GPU.

Usage:
  python3 train.py                    # default ~30M config
  python3 train.py --max-hours 8     # stop cleanly after N hours
  python3 train.py --resume          # continue from last checkpoint
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from model import AbleOrigin, OriginConfig

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CKPT = os.path.join(HERE, "checkpoints")

p = argparse.ArgumentParser()
p.add_argument("--batch", type=int, default=32)
p.add_argument("--accum", type=int, default=2)
p.add_argument("--seq", type=int, default=512)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--max-steps", type=int, default=200_000)
p.add_argument("--max-hours", type=float, default=9.0)
p.add_argument("--eval-every", type=int, default=500)
p.add_argument("--sample-every", type=int, default=2000)
p.add_argument("--resume", action="store_true")
args = p.parse_args()

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device = "cuda"
os.makedirs(CKPT, exist_ok=True)

train_data = np.memmap(os.path.join(DATA, "train.bin"), dtype=np.uint16, mode="r")
val_data = np.memmap(os.path.join(DATA, "val.bin"), dtype=np.uint16, mode="r")
print(f"corpus: {len(train_data)/1e6:.1f}M train tokens, {len(val_data)/1e6:.1f}M val tokens")


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - args.seq - 1, (args.batch,))
    x = torch.stack([torch.from_numpy(data[i:i + args.seq].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + args.seq].astype(np.int64)) for i in ix])
    return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)


cfg = OriginConfig(max_seq=args.seq)
model = AbleOrigin(cfg).to(device)
n_params = sum(x.numel() for x in model.parameters())
print(f"able-origin: {n_params/1e6:.1f}M parameters")

decay, no_decay = [], []
for name, param in model.named_parameters():
    (no_decay if param.dim() < 2 else decay).append(param)
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95), fused=True)

start_step = 0
ckpt_path = os.path.join(CKPT, "latest.pt")
if args.resume and os.path.exists(ckpt_path):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    start_step = state["step"]
    print(f"resumed from step {start_step}")


def lr_at(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.max_steps - args.warmup)
    return args.lr * 0.1 + 0.5 * args.lr * 0.9 * (1 + math.cos(math.pi * min(t, 1.0)))


@torch.no_grad()
def val_loss(iters=30):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch("val")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def sample_text():
    try:
        from tokenizers import ByteLevelBPETokenizer
        tok = ByteLevelBPETokenizer(os.path.join(HERE, "tokenizer", "vocab.json"),
                                    os.path.join(HERE, "tokenizer", "merges.txt"))
        idx = torch.tensor([[tok.token_to_id("<|end|>")]], device=device)
        out = model.generate(idx, max_new_tokens=150)
        return tok.decode(out[0].tolist()).replace("<|end|>", " ").strip()[:400]
    except Exception as e:
        return f"(sample failed: {e})"


t0 = time.time()
best_val = float("inf")
log = open(os.path.join(HERE, "train.log"), "a")
tokens_per_step = args.batch * args.accum * args.seq
model.train()

for step in range(start_step, args.max_steps):
    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    for _ in range(args.accum):
        x, y = get_batch("train")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        (loss / args.accum).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()

    if step % 25 == 0:
        elapsed = time.time() - t0
        tps = (step - start_step + 1) * tokens_per_step / max(elapsed, 1e-9)
        msg = (f"step {step} loss {loss.item():.3f} lr {lr:.1e} "
               f"{tps/1e3:.0f}k tok/s {elapsed/60:.0f}min")
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    if step > 0 and step % args.eval_every == 0:
        vl = val_loss()
        log.write(f"VAL step {step} loss {vl:.4f}\n")
        log.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "cfg": cfg.__dict__, "val_loss": vl}, ckpt_path)
        if vl < best_val:
            best_val = vl
            torch.save({"model": model.state_dict(), "step": step,
                        "cfg": cfg.__dict__, "val_loss": vl},
                       os.path.join(CKPT, "best.pt"))

    if step > 0 and step % args.sample_every == 0:
        s = sample_text()
        log.write(f"SAMPLE step {step}: {s}\n")
        log.flush()

    if time.time() - t0 > args.max_hours * 3600:
        print("max-hours reached, stopping cleanly")
        break

vl = val_loss()
torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
            "step": step, "cfg": cfg.__dict__, "val_loss": vl}, ckpt_path)
summary = {"final_step": step, "final_val_loss": vl, "best_val_loss": min(best_val, vl),
           "params_m": round(n_params / 1e6, 1),
           "hours": round((time.time() - t0) / 3600, 2)}
json.dump(summary, open(os.path.join(HERE, "run_summary.json"), "w"), indent=2)
print("DONE", summary)
log.write("DONE " + json.dumps(summary) + "\nFINAL SAMPLE: " + sample_text() + "\n")
log.close()
