"""E8: leave-one-cloner-out in-domain fine-tuning of the main CM (XLSR-AASIST-ft+ind).

Start from the ASVspoof 5 checkpoint (xlsr_aasist_s0). Fine-tune briefly on a mix of: VG-Clone clips of DEV owners from the two cloners
that are not held out (command and reply clones as spoof), the dev owners' genuine audio (held-out utterances and phrase recordings) as bona
fide, and a replay sample of the ASVspoof 5 training set (limits forgetting). Evaluate on TEST owners: genuine held-out audio vs clones of
the held-out cloner (unseen) and vs the two seen cloners, plus EER on an ASVspoof 5 dev subset. Dev items are used in training, so these CMs
are evaluated as CMs only (the gate's dev-fitted fusion keeps the original CM).
Usage: python -m voicegate.cm_train.finetune_ind --hold f5 [--epochs 2]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from voicegate.cm_train.data import EpochSampler, TrainSet, load_manifest
from voicegate.cm_train.metrics import cm_metrics
from voicegate.cm_train.models import build
from voicegate.cm_train.score import score_files
from voicegate.cm_train.train import dev_subset, make_augmenter, param_groups, seed_all
from voicegate.config import project_root
from voicegate.gate.audio_scores import MAIN_CM, build_items

CLONERS = ["f5", "xtts", "cosyvoice2"]


def train_df(root, hold: str, replay_n: int, seed: int) -> pd.DataFrame:
    items = build_items(root)
    dev = items[items.split == "dev"]
    spoof = dev[dev.role.isin(["clone_cmd", "clone_reply"]) & dev.cloner.isin([c for c in CLONERS if c != hold])]
    bona = dev[dev.role.isin(["genuine_audio", "genuine_reply"])]
    asv5 = load_manifest("asvspoof5", "train").sample(replay_n, random_state=seed)
    return pd.concat(
        [
            pd.DataFrame({"path": spoof.path, "label": "spoof"}),
            pd.DataFrame({"path": bona.path, "label": "bonafide"}),
            asv5[["path", "label"]],
        ],
        ignore_index=True,
    )


def eer_of(model, root, gen_paths, spoof_paths, batch) -> float:
    s = score_files(model, [str(root / p) for p in [*gen_paths, *spoof_paths]], batch=batch, workers=16)
    return cm_metrics(s, np.r_[np.ones(len(gen_paths), bool), np.zeros(len(spoof_paths), bool)])["eer"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", required=True, choices=CLONERS)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--replay", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=28)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_all(a.seed)
    root = project_root()
    out = root / f"checkpoints/cm/xlsr_ind_hold_{a.hold}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = root / f"results/E8/hold_{a.hold}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if metrics_path.exists():
        print("already done")
        return
    cfg = type(
        "C",
        (),
        {"augment": {"rir": 0.2, "noise": 0.3, "rawboost": 0.5, "codec": 0.3}, "lr_backend": 5e-5, "lr_frontend": 1e-6},
    )()
    from omegaconf import OmegaConf

    df = train_df(root, a.hold, a.replay, a.seed)
    print(f"train mix: {df.label.value_counts().to_dict()} (held-out cloner {a.hold})", flush=True)
    dataset = TrainSet(df, make_augmenter(OmegaConf.create({"augment": cfg.augment})), a.seed)
    n_bona = int((df.label == "bonafide").sum())
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([n_bona, len(df) - n_bona], device="cuda", dtype=torch.float32) / len(df)
    )
    model = build("xlsr_aasist", str(root / MAIN_CM)).to("cuda")
    optim = torch.optim.AdamW(param_groups(model, cfg), weight_decay=1e-4)
    t0 = time.time()
    for epoch in range(a.epochs):
        loader = DataLoader(
            dataset,
            batch_sampler=EpochSampler(len(dataset), a.batch, epoch, a.seed),
            num_workers=16,
            pin_memory=True,
            prefetch_factor=4,
        )
        model.train()
        for step, (wave, label) in enumerate(loader, 1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(model(wave.to("cuda")), label.to("cuda"))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optim.step()
            optim.zero_grad(set_to_none=True)
            if step % 100 == 0:
                print(
                    f"epoch {epoch} step {step}/{len(loader)} loss {loss.item():.4f} {time.time() - t0:.0f}s",
                    flush=True,
                )
    torch.save({"model": model.state_dict()}, out / "best.pt")
    model.eval()
    items = build_items(root)
    test = items[items.split == "test"]
    gen = list(test[test.role == "genuine_audio"].path)
    res = {"hold": a.hold, "train_counts": df.label.value_counts().to_dict()}
    for c in CLONERS:
        res[f"eer_{c}"] = eer_of(
            model, root, gen, list(test[(test.role == "clone_cmd") & (test.cloner == c)].path), a.batch
        )
    d = dev_subset(20000)
    res["eer_asvspoof5_dev_subset"] = cm_metrics(
        score_files(model, [str(root / p) for p in d.path], batch=a.batch, workers=16), d.label == "bonafide"
    )["eer"]
    metrics_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
