from pathlib import Path
import numpy as np
from inworld.voice_isolation import VoiceIsolator
from reuse_lite.data import Buckets


def run():
    b = Buckets("/original/data/train").b[16000]
    pool = [i for i, row in enumerate(b["meta"])
            if not any(k in row for k in ("rt60", "clip", "lowpass", "clean_in", "padded"))]
    indices = np.random.default_rng(20261201).choice(pool, 1024, replace=False)
    teacher = VoiceIsolator("inworld/voice-isolator", mode="offline", device="cuda")
    labels = []
    for group in np.array_split(indices, len(indices)//4):
        waves = [np.array(b["noisy"][i]) for i in group]
        ys = teacher.isolate_many(waves, 16000)
        if any(y.shape != x.shape or not np.isfinite(y).all() for x, y in zip(waves, ys)):
            raise ValueError("Invalid teacher audio")
        labels.extend(ys)
        if len(labels)%128 == 0:
            print("Inworld labelled",len(labels),flush=True)
    path = Path("/results/labels-inworld.npz")
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, indices=indices, audio=np.stack(labels))
    tmp.replace(path)
