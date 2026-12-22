"""Time HuBERT-base training steps on this machine and extrapolate to the baseline run.

Needs no data and no download: random waveforms, hubert-base architecture with random weights
(the cost per step is the same as with the pretrained weights).

    python bench_cpu.py                      # batch 8, 3.0 s clips, CPU
    python bench_cpu.py --batch 4 --sec 2.5
"""
import argparse
import math
import time

import torch
from transformers import HubertConfig, HubertModel

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--sec", type=float, default=3.0, help="clip length in seconds (see cache_audio output)")
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--train_clips", type=int, default=860, help="training clips per fold")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--folds", type=int, default=5)
args = ap.parse_args()

torch.manual_seed(0)
print("torch", torch.__version__, "| threads:", torch.get_num_threads())

model = HubertConfig()                      # default config = hubert-base-ls960 architecture
model = HubertModel(model)
for p in model.feature_extractor.parameters():   # freeze the CNN, same as MODEL.FREEZE_FEATURE_ENCODER True
    p.requires_grad = False             # same as MODEL.FREEZE_FEATURE_ENCODER True
model.train()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=3e-5)
x = torch.randn(args.batch, int(16000 * args.sec))


def step():
    out = model(x).last_hidden_state        # (B, frames, 768)
    loss = out.mean()                       # dummy loss: only the cost matters
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


step()                                      # warm-up (first call is slower)
t0 = time.time()
for _ in range(args.steps):
    step()
sec_per_step = (time.time() - t0) / args.steps

iters = math.ceil(args.train_clips / args.batch)
epoch_min = sec_per_step * iters / 60
total_h = epoch_min * args.epochs * args.folds / 60
print("\nbatch {} x {:.1f} s: {:.2f} s per step".format(args.batch, args.sec, sec_per_step))
print("one epoch ({} steps): {:.1f} min (+ a little for validation)".format(iters, epoch_min))
print("{} folds x {} epochs: {:.1f} h as an upper bound (early stopping, patience 8, usually ends sooner)".format(
    args.folds, args.epochs, total_h))