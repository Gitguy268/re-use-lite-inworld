import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from reuse_lite.data import Buckets
from reuse_lite.model import enhance_batch, load_student

STEPS = 1600
BATCH = 2
SEED = 120126
OUT = Path("/results/student-v1")


def gpu(x):
    return torch.as_tensor(np.asarray(x), device="cuda", dtype=torch.float32)


def distance(estimate, target, rate):
    # Normalize both by the reference RMS to avoid favoring loud crops.
    scale = target.square().mean(-1, keepdim=True).sqrt().clamp_min(0.005)
    est, ref = estimate / scale, target / scale
    loss = 0.1 * (est - ref).abs().mean(-1)
    for window_ms in (16, 40):
        n = rate * window_ms // 1000
        window = torch.hann_window(n, device=ref.device)
        def spec(w):
            z = torch.stft(w, n, hop_length=n//4, window=window, return_complex=True)
            mag = z.abs().clamp_min(1e-5)
            return mag.pow(0.35), z * mag.pow(-0.65)
        a, za = spec(est)
        b, zb = spec(ref)
        loss = loss + 0.4 * (a-b).abs().mean((1,2)) + 0.1 * (za-zb).abs().mean((1,2))
    return loss.mean()


def validation(net, cfg, valid):
    net.eval()
    totals = []
    with torch.inference_mode():
        for sr, bucket in valid.b.items():
            n = len(bucket["meta"])
            indices = np.linspace(0, n-1, min(n, 40), dtype=int)
            key = "teacher" if sr > 16000 else "clean"
            for left in range(0, len(indices), BATCH):
                ids = indices[left:left+BATCH]
                out = enhance_batch(net, cfg, gpu(bucket["noisy"][ids]), sr)
                totals.extend([float(distance(out, gpu(bucket[key][ids]), sr))] * len(ids))
    net.train()
    return float(np.mean(totals))


def dump_weights(net, path):
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous() for k,v in net.state_dict().items()}, str(tmp))
    tmp.replace(path)


def run(commit):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)
    for split in ("train", "train_val"):
        shutil.copytree(Path("/original/data")/split, Path("/tmp/data")/split, dirs_exist_ok=True)
    train = Buckets("/tmp/data/train")
    valid = Buckets("/tmp/data/train_val")
    assert not ({r["id"] for b in train.b.values() for r in b["meta"]} &
                {r["id"] for b in valid.b.values() for r in b["meta"]})
    with np.load("/results/labels-inworld.npz") as f:
        ids = f["indices"]
        labels = f["audio"]
    net, cfg = load_student("/opt/experiment/base", "cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=3e-5, betas=(0.9,0.99), weight_decay=0.005)
    state_path = OUT/"resume.pt"
    step = 0
    history = []
    best = float("inf")
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        step, history, best = state["step"], state["history"], state["best"]
    if not history:
        history.append([0, validation(net, cfg, valid)])
        print("Initial validation", history[-1], flush=True)
    net.train()
    while step < STEPS:
        inworld = (step % 4 == 0)
        if inworld:
            sr = 16000
            pos = rng.integers(len(ids), size=BATCH)
            rows = ids[pos]
        else:
            sr = int(rng.choice([8000,16000,24000,48000],p=[0.17,0.65,0.11,0.07]))
            rows = rng.integers(len(train.b[sr]["meta"]), size=BATCH)
        bucket = train.b[sr]
        x = gpu(bucket["noisy"][rows])
        out = enhance_batch(net, cfg, x, sr)
        ref = gpu(bucket["teacher" if sr > 16000 else "clean"][rows])
        loss = distance(out, ref, sr)
        if inworld:
            loss = 0.65 * loss + 0.35 * distance(out, gpu(labels[pos]), sr)
        elif sr <= 16000:
            loss = 0.85 * loss + 0.15 * distance(out, gpu(bucket["teacher"][rows]), sr)
        lr = 4e-6 + 2.6e-5 * (1+math.cos(math.pi*step/STEPS))/2
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        step += 1
        if step % 100 == 0:
            print("step", step, "loss", round(float(loss.detach()),5), flush=True)
        if step % 400 == 0:
            v = validation(net, cfg, valid)
            history.append([step,v])
            print("validation",history[-1],flush=True)
            if v < best:
                best = v
                dump_weights(net, OUT/"model.safetensors")
            state = dict(model=net.state_dict(),opt=opt.state_dict(),step=step,
                         rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(),best=best,history=history)
            torch.save(state, OUT/"resume.tmp")
            os.replace(OUT/"resume.tmp",state_path)
            (OUT/"validation.json").write_text(json.dumps(history,indent=2))
            commit()
    return history
