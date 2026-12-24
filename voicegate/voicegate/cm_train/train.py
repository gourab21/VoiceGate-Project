"""Train a countermeasure on ASVspoof 5. Resumable: re-running the same command continues from last.pt.

Usage: python -m voicegate.cm_train.train --config configs/cm/xlsr_aasist.yaml [key=value ...]
Writes checkpoints/cm/<name>_s<seed>/ {config.yaml, git_commit.txt, history.jsonl, last.pt, best.pt, DONE}.
"""

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from voicegate.cm_train.augment import Augmenter
from voicegate.cm_train.data import EpochSampler, TrainSet, load_manifest
from voicegate.cm_train.metrics import cm_metrics
from voicegate.cm_train.models import build
from voicegate.cm_train.score import score_files
from voicegate.config import REPO, project_root


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dev_subset(n: int, seed: int = 1234):
    """The same stratified dev subset for every run (used only for early stopping)."""
    df = load_manifest("asvspoof5", "dev")
    if not n or n >= len(df):
        return df
    parts = [g.sample(round(n * len(g) / len(df)), random_state=seed) for _, g in df.groupby("label")]
    return df.loc[sorted(i for p in parts for i in p.index)].reset_index(drop=True)


def make_augmenter(cfg) -> "Augmenter | None":
    if not any(cfg.augment.values()):
        return None
    root = project_root()
    noise = load_manifest("musan")
    return Augmenter(
        OmegaConf.to_container(cfg.augment), [str(root / p) for p in noise.path], rir_files(root / "data/raw/rirs")
    )


def rir_files(base: Path) -> list[str]:
    """Impulse responses named in the corpus's own rir_list files (real and simulated; no isotropic noises)."""
    lists = sorted(base.glob("RIRS_NOISES/real_rirs_isotropic_noises/rir_list")) + sorted(
        base.glob("RIRS_NOISES/simulated_rirs/*/rir_list")
    )
    files = [str(base / line.split()[-1]) for f in lists for line in f.read_text().splitlines() if line.strip()]
    if not files:
        raise FileNotFoundError(f"no rir_list entries under {base}")
    return files


def param_groups(model, cfg) -> list[dict]:
    front = list(model.ssl.parameters()) if hasattr(model, "ssl") else []
    ids = {id(p) for p in front}
    back = [p for p in model.parameters() if id(p) not in ids]
    groups = [{"params": back, "lr": cfg.lr_backend}]
    if front:
        groups.append({"params": front, "lr": cfg.lr_frontend})
    return groups


def cosine(total: int, floor: float):
    return lambda step: floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(step / max(total, 1), 1.0)))


def save(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg) -> None:
    seed_all(cfg.seed)
    torch.backends.cudnn.benchmark = True
    run = project_root() / "checkpoints/cm" / f"{cfg.name}_s{cfg.seed}"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "DONE").exists():
        print(f"{run.name}: already finished")
        return
    (run / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=False).stdout
    with (run / "git_commit.txt").open("a") as f:
        f.write(head)

    train_df = load_manifest("asvspoof5", "train")
    dev_df = dev_subset(cfg.dev_subset)
    dev_paths = [str(project_root() / p) for p in dev_df.path]
    dataset = TrainSet(train_df, make_augmenter(cfg), cfg.seed)
    n_bona = int((train_df.label == "bonafide").sum())
    weights = torch.tensor([n_bona, len(train_df) - n_bona], device="cuda", dtype=torch.float32) / len(train_df)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)  # [spoof, bonafide]: the rarer bona fide weighs more

    model = build(cfg.model).to("cuda")
    if cfg.grad_checkpoint and hasattr(model, "ssl"):
        model.ssl.gradient_checkpointing_enable()
    optim = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg.weight_decay)
    per_epoch = len(EpochSampler(len(dataset), cfg.batch, 0, limit=cfg.limit_train or None)) // cfg.accum
    sched = torch.optim.lr_scheduler.LambdaLR(optim, cosine(per_epoch * cfg.epochs, cfg.lr_floor))
    state = {"epoch": 0, "batch": 0, "best_eer": float("inf"), "bad_epochs": 0}
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        print(f"resumed at epoch {state['epoch']} batch {state['batch']}")

    def checkpoint() -> None:
        save(
            run / "last.pt",
            {"model": model.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(), "state": state},
        )

    while state["epoch"] < cfg.epochs and state["bad_epochs"] < cfg.patience:
        epoch = state["epoch"]
        sampler = EpochSampler(len(dataset), cfg.batch, epoch, cfg.seed, state["batch"], cfg.limit_train or None)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=cfg.workers, pin_memory=True, prefetch_factor=4)
        model.train()
        total = torch.zeros((), device="cuda")
        t0, wait, mark = time.time(), 0.0, time.time()
        for step, (wave, label) in enumerate(loader, 1):
            wait += time.time() - mark
            wave, label = wave.to("cuda", non_blocking=True), label.to("cuda", non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(wave), label)
            (loss / cfg.accum).backward()
            total += loss.detach()
            state["batch"] += 1
            if state["batch"] % cfg.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
            if step % cfg.log_every == 0:
                value = (total / step).item()
                if not math.isfinite(value):
                    raise RuntimeError("loss is not finite")
                elapsed = time.time() - t0
                print(
                    f"epoch {epoch} batch {state['batch']}/{state['batch'] + len(sampler) - step} loss {value:.4f} "
                    f"{step * cfg.batch / elapsed:.1f} utt/s data-wait {100 * wait / elapsed:.0f}%",
                    flush=True,
                )
            if step % cfg.save_every == 0 and state["batch"] % cfg.accum == 0:
                checkpoint()
            mark = time.time()
        train_loss, train_s = (total / max(len(sampler), 1)).item(), time.time() - t0
        scores = score_files(model, dev_paths, batch=cfg.batch, workers=cfg.workers)
        dev = cm_metrics(scores, dev_df.label == "bonafide")
        improved = dev["eer"] < state["best_eer"]
        state.update(
            epoch=epoch + 1,
            batch=0,
            best_eer=min(dev["eer"], state["best_eer"]),
            bad_epochs=0 if improved else state["bad_epochs"] + 1,
        )
        if improved:
            save(run / "best.pt", {"model": model.state_dict(), "epoch": epoch, "dev": dev})
        checkpoint()
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev_eer": dev["eer"],
            "dev_min_dcf": dev["min_dcf"],
            "train_s": train_s,
            "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
            "best": improved,
        }
        with (run / "history.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    (run / "DONE").write_text(json.dumps({"best_dev_subset_eer": state["best_eer"], "epochs": state["epoch"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    train(cfg)


if __name__ == "__main__":
    main()
