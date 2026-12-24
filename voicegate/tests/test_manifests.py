"""ASVspoof 5 manifest builder on a two-line hand-made protocol."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_manifests.py"


def load(monkeypatch, root: Path):
    monkeypatch.setenv("PROJECT_ROOT", str(root))
    spec = importlib.util.spec_from_file_location("prepare_manifests", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ProcessPoolExecutor = _Serial  # a module loaded by path cannot be pickled to workers
    return mod


class _Serial:
    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def map(self, fn, items, chunksize=1):
        return map(fn, items)


def test_asvspoof5_manifest(tmp_path, monkeypatch):
    base = tmp_path / "data/raw/asvspoof5"
    lines = {
        "train": "T_1 T_000 F - - - AC3 A05 spoof -",
        "dev.track_1": "D_1 D_000 M - - - - bonafide bonafide -",
        "eval.track_1": "E_1 E_000 M C05 2 E_999 AC1 A26 spoof -",
    }
    for name, line in lines.items():
        base.mkdir(parents=True, exist_ok=True)
        (base / f"ASVspoof5.{name}.tsv").write_text(line + "\n")
    (base / "ASVspoof5.dev.track_2.enroll.tsv").write_text("D_1 D_A1\n")
    (base / "ASVspoof5.eval.track_2.enroll.tsv").write_text("E_1 E_A1\n")
    for folder, uid in [
        ("flac_T", "T_000"),
        ("flac_D", "D_000"),
        ("flac_D", "D_A1"),
        ("flac_E_eval", "E_000"),
        ("flac_E_eval", "E_A1"),
    ]:
        (base / folder).mkdir(exist_ok=True)
        sf.write(base / folder / f"{uid}.flac", np.zeros(8000, dtype="float32"), 16000)

    load(monkeypatch, tmp_path).asvspoof5()

    with (tmp_path / "data/processed/asvspoof5/manifest.csv").open() as f:
        rows = {r["utt_id"]: r for r in csv.DictReader(f)}
    assert len(rows) == 5
    assert (rows["T_000"]["label"], rows["T_000"]["attack_type"], rows["T_000"]["split"]) == ("spoof", "A05", "train")
    assert (rows["D_000"]["label"], rows["D_000"]["attack_type"], rows["D_000"]["codec"]) == ("bonafide", "", "")
    assert (rows["E_000"]["codec"], rows["E_000"]["codec_q"]) == ("C05", "2")
    assert rows["E_A1"]["split"] == "eval_enroll"
    assert rows["T_000"]["duration_s"] == "0.500"
