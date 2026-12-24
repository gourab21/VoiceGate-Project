"""Score a list of audio files with a CM model: mean bona fide logit over 4 s windows."""

from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from voicegate.cm_train.data import ScoreSet, collate_windows


@torch.inference_mode()
def score_files(
    model, paths: list[str], batch: int = 32, workers: int = 12, device: str = "cuda", progress: bool = False
) -> np.ndarray:
    was_training = model.training
    model.eval()
    loader = DataLoader(
        ScoreSet(paths), batch_size=batch, num_workers=workers, collate_fn=collate_windows, pin_memory=True
    )
    out = np.full(len(paths), np.nan)
    for idx, counts, waves in tqdm(loader, disable=not progress, mininterval=60):
        # XLS-R front end in bf16, everything after it (and the whole AASIST model) in fp32
        with torch.autocast("cuda", dtype=torch.bfloat16) if hasattr(model, "ssl") else nullcontext():
            logits = torch.cat([model(chunk.to(device)) for chunk in waves.split(2 * batch)])
        values = logits[:, 1].float().cpu().numpy()
        start = 0
        for i, n in zip(idx, counts, strict=True):
            out[i] = values[start : start + n].mean()
            start += n
    model.train(was_training)
    return out
