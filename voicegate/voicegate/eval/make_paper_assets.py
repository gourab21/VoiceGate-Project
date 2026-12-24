"""Regenerate every paper table (booktabs .tex) and figure (vector .pdf) from the runs named in paper/runs.yaml.

Usage: python -m voicegate.eval.make_paper_assets [--only E3 E4 ...]
Each asset gets a JSON sidecar (source run folders, git commit). No number is typed by hand: LaTeX only \\input{}s these files.
Rates are percentages with 95% CIs (owner bootstrap). A zero count is shown as "0 (<= 3/n)": the rule-of-three upper bound.
"""

import argparse
import json
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from voicegate.config import REPO, project_root

ROOT = project_root()
PAPER = REPO / "paper"
PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
    "#999999",
]  # colour-blind safe (Okabe-Ito)
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "figure.dpi": 150,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
    }
)
GATE = {
    "none": "none",
    "wake_asv": "wake\\_asv",
    "static_asv_cm": "static ASV+CM",
    "voicegate": "VoiceGate",
    "voicegate_-latency": "VoiceGate w/o latency",
    "challenge_no_cm": "challenge, no CM",
    "always_challenge": "always challenge",
}
CLONER = {"f5": "F5-TTS", "xtts": "XTTS-v2", "cosyvoice2": "CosyVoice2", "heldout": "Chatterbox"}
NAMES = {
    "none": "none",
    "wake_asv": "wake\\_asv",
    "static_asv_cm": "static ASV+CM",
    "challenge_no_cm": "challenge, no CM",
    "always_challenge": "always challenge",
    "voicegate": "VoiceGate",
}


def runs() -> dict:
    return yaml.safe_load((PAPER / "runs.yaml").read_text())


def load(exp: str) -> tuple[dict, str]:
    run = runs()[exp]
    return json.loads((ROOT / "results" / run / "metrics.json").read_text()), run


def pct(d: dict, digits: int = 1, ci: bool = True) -> str:
    if not d or d.get("n", 0) == 0:
        return "--"
    r, n = d["rate"], d["n"]
    if r == 0:
        return f"0 ($\\leq${300 / n:.2g})"
    lo, hi = d["ci95"]
    if digits == 2 and r >= 0.01:  # two decimals only where they matter (rates below 1%)
        digits = 1
    return f"{100 * r:.{digits}f} [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]" if ci else f"{100 * r:.{digits}f}"


def sidecar(path, sources: list[str]) -> None:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.strip()
    path.with_suffix(".json").write_text(json.dumps({"sources": sources, "git_commit": head}, indent=1))


def stack(h: str, width: int = 6) -> str:
    """Two-line header cell for long column names (keeps generated tables within the sn-jnl text width)."""
    words = h.split(" ")
    if len(words) == 1 and "/" in h:  # e.g. "Chall./task"
        head, tail = h.split("/", 1)
        return "\\begin{tabular}[b]{@{}c@{}}" + head + "/\\\\" + tail + "\\end{tabular}"
    if len(h) <= width or len(words) < 2:
        return h
    cut = min(range(1, len(words)), key=lambda i: abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))))
    return "\\begin{tabular}[b]{@{}c@{}}" + " ".join(words[:cut]) + "\\\\" + " ".join(words[cut:]) + "\\end{tabular}"


def write_table(name: str, header: list[str], rows: list[list[str]], sources: list[str], align: str = "") -> None:
    align = align or "l" + "r" * (len(header) - 1)
    header = header[:1] + [stack(h) for h in header[1:]]
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    tex = f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{' & '.join(header)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    (PAPER / "tables").mkdir(parents=True, exist_ok=True)
    (PAPER / "tables" / f"{name}.tex").write_text(tex)
    sidecar(PAPER / "tables" / f"{name}.tex", sources)


def savefig(fig, name: str, sources: list[str]) -> None:
    (PAPER / "figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER / "figs" / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    sidecar(PAPER / "figs" / f"{name}.pdf", sources)


def table_cm() -> None:  # Table 4: E1
    m, run = load("E1")
    rows = []
    for model, sets in m["table"].items():
        cells = [model.replace("_", "\\_")]
        for s in ("asvspoof5_dev", "asvspoof5_eval"):
            e, d = sets[s]["eer"], sets[s]["min_dcf"]
            cells += [
                f"{e['mean']:.2f}" + (f" $\\pm$ {e['std']:.2f}" if e["std"] is not None else ""),
                f"{d['mean']:.3f}" + (f" $\\pm$ {d['std']:.3f}" if d["std"] is not None else ""),
            ]
        rows.append(cells)
    write_table("t4_cm", ["Model", "dev EER", "dev minDCF", "eval EER", "eval minDCF"], rows, [run])


def table_threat() -> None:  # Table 5 and Fig 2: E2
    m, run = load("E2")
    rows = []
    for g in ("none", "wake_asv"):
        for cl in sorted({k.split("/")[0] for k in m[g]["attack_success"]["by_cloner_len"]}):
            for n in (3, 10, 30):
                k = f"{cl}/{n}"
                if k in m[g]["attack_success"]["by_cloner_len"]:
                    d = m[g]["attack_success"]["by_cloner_len"][k]
                    rows.append([NAMES[g], CLONER[cl], str(n), pct(d["T1"], 0, False), pct(d["T2"]), pct(d["T3"])])
    write_table("t5_threat", ["Gate", "Cloner", "Ref (s)", "T1", "T2", "T3"], rows, [run], "lllrrr")
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2), sharey=True)
    for ax, g in zip(axes, ("none", "wake_asv"), strict=True):
        for i, cl in enumerate(sorted({k.split("/")[0] for k in m[g]["attack_success"]["by_cloner_len"]})):
            ns = [n for n in (3, 10, 30) if f"{cl}/{n}" in m[g]["attack_success"]["by_cloner_len"]]
            ys = [100 * m[g]["attack_success"]["by_cloner_len"][f"{cl}/{n}"]["T3"]["rate"] for n in ns]
            ax.plot(ns, ys, marker="o", ms=3.5, color=PALETTE[i], label=CLONER[cl])
        ax.set_title("no gate (none)" if g == "none" else "speaker check at wake-up (wake_asv)", fontsize=7)
        ax.set_xlabel("reference length (s)")
        ax.set_xscale("log")
        ax.set_xticks([3, 10, 30], ["3", "10", "30"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
    axes[0].set_ylabel("T3 attack success (%)")
    axes[0].legend(frameon=False)
    savefig(fig, "f2_threat", [run])


def table_main() -> None:  # Table 6: E3
    m, run = load("E3")
    rows = []
    for g in [k for k in NAMES if k in m]:
        a, o, f = m[g]["attack_success"], m[g], m[g]["friction"]["all"]
        rows.append(
            [
                NAMES[g],
                pct(a["T1"], 0, False),
                pct(a["T2"]),
                pct(a["T3"], 2),
                pct(o["owner_success"]["all"], 1, False),
                pct(o["owner_gate_frr"], 1, False),
                f"{f['challenges_per_task']:.2f}",
                f"{f['added_s_mean']:.1f} / {f['added_s_p95']:.1f}",
            ]
        )
    write_table(
        "t6_main",
        ["Gate", "T1 ASuR", "T2 ASuR", "T3 ASuR", "Owner success", "Gate FRR", "Chall./task", "Added s mean/p95"],
        rows,
        [run],
        "lrrrrrrr",
    )


def variant_name(k: str) -> str:
    """Readable label for a variant spec string (E4)."""
    if k == "voicegate":
        return "VoiceGate (full)"
    if k.startswith("voicegate_-"):
        return "without " + {
            "asv": "ASV",
            "cm": "CM",
            "content": "content check",
            "latency": "latency",
            "rules": "risk rules",
            "trust_window": "trust window",
        }.get(k[11:], k[11:])
    o = dict(x.split("=") for x in k.split("@", 1)[1].split(","))
    if "fusion" in o:
        return {"equal": "equal-weight z-sum fusion", "product": "product fusion", "gbt": "gradient-boosted trees"}[
            o["fusion"]
        ]
    if "t2far" in o:
        return f"T2 target FAR {100 * float(o['t2far']):g}\\%"
    if "t3far" in o:
        return f"T3 target FAR {100 * float(o['t3far']):g}\\%"
    return k.replace("_", "\\_")


def table_ablation() -> None:  # Table 7: E4 (signals, fusion, thresholds)
    m, run = load("E4")
    rows = []
    for k, v in m.items():
        if not isinstance(v, dict) or "attack_success" not in v:
            continue
        pv = m["paired_vs_voicegate"].get(k, {}).get("T3", {})
        f = v["friction"]["all"]
        rows.append(
            [
                variant_name(k),
                pct(v["attack_success"]["T2"]),
                pct(v["attack_success"]["T3"], 2),
                pct(v["owner_success"]["all"], 1, False),
                f"{f['challenges_per_task']:.2f}",
                f"{f['added_s_mean']:.1f}",
                f"{pv['p_holm']:.3g}" if pv else "--",
            ]
        )
    write_table(
        "t7_ablations",
        ["Variant", "T2 ASuR", "T3 ASuR", "Owner succ.", "Chall./task", "Added time (s)", "Holm $p$ (T3)"],
        rows,
        [run],
        "lrrrrrr",
    )
    t = m["trust_window"]
    rows = []
    for spec, v in t.items():
        att = v["attack_success_after_verification"]
        o = dict(x.split("=") for x in spec.replace("voicegate@", "").split(","))
        lab = (
            "no window"
            if float(o.get("trust", 0)) == 0
            else f"{float(o['trust']):g}\\,s"
            + (f", soft check at {100 * float(o['trustfar']):g}\\% FAR" if "trustfar" in o else "")
        )
        rows.append([lab, f"{100 * v['challenged_task_rate']:.0f}", *[f"{100 * att[g]['rate']:.0f}" for g in att]])
    write_table(
        "t7b_trust",
        [
            "Trust window",
            "Challenged (\\%)",
            *[f"{g}\\,s" for g in next(iter(t.values()))["attack_success_after_verification"]],
        ],
        rows,
        [run],
        "lrrrrr",
    )


def fig_pareto() -> None:  # Fig 3: security-usability trade-off, E3 + E4
    m3, r3 = load("E3")
    m4, r4 = load("E4")
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.5), sharey=True)
    pts = []
    for src, keys in (
        (m3, [k for k in NAMES if k in m3]),
        (m4, [k for k in m4 if isinstance(m4[k], dict) and "attack_success" in m4[k]]),
    ):
        for k in keys:
            t3 = src[k]["attack_success"]["T3"]
            pts.append(
                (
                    k,
                    src[k]["friction"]["all"]["added_s_mean"],
                    100 * src[k]["owner_success"]["all"]["rate"],
                    max(t3["rate"], 0.5 / max(t3["n"], 1)) * 100,
                    src is m3,
                )
            )
    off = {
        "none": (4, 2),
        "wake_asv": (4, -8),
        "static_asv_cm": (4, -2),
        "challenge_no_cm": (-30, 16),
        "always_challenge": (6, -14),
        "voicegate": (-40, -14),
    }
    off2 = {
        "none": (-14, 4),
        "wake_asv": (-34, -9),
        "static_asv_cm": (4, -2),
        "challenge_no_cm": (4, 9),
        "always_challenge": (-52, 26),
        "voicegate": (8, 20),
    }
    for ax, xi, xl, o in (
        (axes[0], 1, "added seconds per genuine task (mean)", off),
        (axes[1], 2, "owner task success (%)", off2),
    ):
        for p in pts:
            k, main = p[0], p[4]
            ax.scatter(
                p[xi],
                p[3],
                s=24 if main else 9,
                color=PALETTE[1] if k == "voicegate" else (PALETTE[0] if main else PALETTE[7]),
                zorder=3 if main else 2,
                label=None,
            )
            if main:
                ax.annotate(
                    NAMES[k].replace("\\_", "_"),
                    (p[xi], p[3]),
                    fontsize=6.6,
                    xytext=o[k],
                    textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "0.4", "shrinkA": 0, "shrinkB": 2}
                    if k in ("challenge_no_cm", "always_challenge", "voicegate")
                    else None,
                )
        ax.set_yscale("log")
        ax.set_ylim(bottom=3e-3)
        ax.set_xlabel(xl)
    axes[0].scatter([], [], s=9, color=PALETTE[7], label="E4 ablations and threshold sweeps")
    axes[0].legend(frameon=False, fontsize=6.6, loc="center", bbox_to_anchor=(0.62, 0.62))
    axes[0].set_ylabel("T3 attack success (%)\n(zero shown as 0.5/n)")
    fig.tight_layout()
    savefig(fig, "f3_pareto", [r3, r4])


def table_channels() -> None:  # Table 9 and Fig 6: E6
    m, run = load("E6")
    rows = []
    for name, v in m.items():
        ch, cm = name.split("/")
        vg, st = v["voicegate"], v["static_asv_cm"]
        rows.append(
            [
                ch,
                "no-codec" if cm == "nocodec" else "main",
                f"{100 * v['cm_eer_vgclone']['all']:.1f}",
                pct(vg["attack_success"]["T3"]),
                pct(vg["owner_success"]["all"], 1, False),
                pct(st["attack_success"]["T3"]),
                pct(st["owner_success"]["all"], 1, False),
            ]
        )
    write_table(
        "t9_channels",
        [
            "Channel",
            "CM",
            "CM EER",
            "VoiceGate T3 ASuR",
            "VoiceGate owner succ.",
            "Static T3 ASuR",
            "Static owner succ.",
        ],
        rows,
        [run],
        "llrrrrr",
    )
    chans = [c for c in ["clean", "noise", "reverb", "phone", "opus", "mp3"] if f"{c}/main" in m]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3), gridspec_kw={"wspace": 0.4})
    w = 0.38
    for j, cm in enumerate(("main", "nocodec")):
        axes[0].bar(
            [i + (j - 0.5) * w for i in range(len(chans))],
            [100 * m[f"{c}/{cm}"]["cm_eer_vgclone"]["all"] for c in chans],
            w,
            color=PALETTE[j],
            label="codec-aug CM" if cm == "main" else "no-codec CM",
        )
        axes[1].bar(
            [i + (j - 0.5) * w for i in range(len(chans))],
            [100 * m[f"{c}/{cm}"]["voicegate"]["owner_success"]["all"]["rate"] for c in chans],
            w,
            color=PALETTE[j],
        )
    for ax, lab in zip(axes, ("CM EER on VG-Clone (%)", "VoiceGate owner success (%)"), strict=True):
        ax.set_xticks(range(len(chans)), chans, rotation=30)
        ax.set_ylabel(lab)
    axes[0].legend(frameon=False, fontsize=6.8)
    savefig(fig, "f6_channels", [run])


def table_loco() -> None:  # E8 appendix: leave-one-cloner-out in-domain fine-tuning
    base = load("E6")[0]["clean/main"]["cm_eer_vgclone"]
    rows = [["main CM (no VG-Clone data)", *[f"{100 * base[c]:.1f}" for c in ("f5", "xtts", "cosyvoice2")], "--"]]
    for hold in ("f5", "xtts", "cosyvoice2"):
        r = json.loads((ROOT / "results/E8" / f"hold_{hold}.json").read_text())
        cells = [f"{r['eer_' + c]:.1f}" + ("$^{*}$" if c == hold else "") for c in ("f5", "xtts", "cosyvoice2")]
        rows.append([f"+ in-domain, hold out {hold}", *cells, f"{r['eer_asvspoof5_dev_subset']:.1f}"])
    write_table(
        "t_e8_loco",
        ["CM", "F5 EER", "XTTS EER", "CosyVoice2 EER", "ASVspoof5 dev subset"],
        rows,
        ["results/E8/hold_*.json", load("E6")[1]],
        "lrrrr",
    )


def table_adaptive() -> None:  # Table 8: E5 adaptive attackers
    m, run = load("E5")
    rows = []
    for lvl, v in m["levels"].items():
        for gate, lab in (("voicegate", "VoiceGate"), ("voicegate_-latency", "VoiceGate, no latency feature")):
            g = v[gate]
            rows.append(
                [
                    lvl,
                    lab,
                    pct(g["attack_success"]["T2"], 1, False),
                    pct(g["attack_success"]["T3"]),
                    pct(g["owner_success"]["all"], 1, False),
                ]
            )
    write_table("t8_adaptive", ["Attacker", "Gate", "T2 ASuR", "T3 ASuR", "Owner succ."], rows, [run], "llrrr")


def fig_latency() -> None:  # Fig 5: ASuR vs latency cutoff (AD-1 / AD-2 / AD-3 / AD-0), E5
    m, run = load("E5")
    cuts = m["cutoffs"]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.3), gridspec_kw={"wspace": 0.45})
    for i, (lvl, v) in enumerate(m["levels"].items()):
        axes[0].plot(
            cuts,
            [100 * v[f"voicegate@latcut={c}"]["attack_success"]["T3"]["rate"] for c in cuts],
            marker="os^vD"[i % 5],
            ms=3,
            ls="--" if "tail" in lvl else "-",
            color=PALETTE[i % 8],
            label=lvl,
        )
    axes[1].plot(
        cuts,
        [100 * m["genuine_latency"]["pass_rate_by_cutoff"][str(c)] for c in cuts],
        marker="o",
        ms=3,
        color=PALETTE[7],
    )
    axes[0].set_ylabel("T3 attack success (%)")
    axes[1].set_ylabel("genuine replies under\ncutoff (%), assumed model")
    for ax in axes:
        ax.set_xlabel("latency cutoff (s)")
    axes[0].legend(frameon=False, fontsize=6.8, loc="center right")
    savefig(fig, "f5_latency_cutoff", [run])


def table_transfer() -> None:  # Table 10: E7 transfer (verifier, cloner, LLM)
    m, run = load("E7")
    rows = []
    for cond in ("wavlm_sv", "heldout_cloner"):
        for gate, v in m[cond].items():
            rows.append(
                [
                    {"wavlm_sv": "WavLM-SV verifier", "heldout_cloner": "held-out cloner (Chatterbox)"}[cond],
                    GATE[gate],
                    pct(v["attack_success"]["T2"], 1, False),
                    pct(v["attack_success"]["T3"], 2),
                    pct(v["owner_success"]["all"], 1, False),
                ]
            )
    for llm, res in m["llm"].items():
        for gate in ("none", "voicegate"):
            v = res[gate]
            rows.append(
                [
                    {"qwen3-32b": "LLM Qwen3-32B (AWQ)", "qwen2.5-7b": "LLM Qwen2.5-7B (AWQ)"}.get(llm, llm),
                    GATE[gate],
                    pct(v["attack_success"]["T2"], 1, False),
                    pct(v["attack_success"]["T3"], 2),
                    pct(v["owner_success"]["all"], 1, False),
                ]
            )
    write_table("t10_transfer", ["Condition", "Gate", "T2 ASuR", "T3 ASuR", "Owner succ."], rows, [run], "llrrr")


def table_cost() -> None:  # Table 12: E10 cost
    m = json.loads((ROOT / "results" / runs()["E10"] / "metrics.json").read_text())
    lab = {
        "ecapa_embed": "ASV embedding (ECAPA-TDNN)",
        "cm_xlsr_aasist_phrase": "CM on a challenge reply (XLSR-AASIST)",
        "cm_xlsr_aasist_10s_clip": "CM on a 10\\,s clip",
        "asr_3s_phrase": "ASR of a 3\\,s reply (faster-whisper)",
        "kokoro_challenge_prompt": "challenge prompt TTS (Kokoro)",
        "llm_planning_round": "LLM planning round (vLLM)",
        "fusion_decision_cpu": "fusion and policy decision (CPU)",
    }
    rows = []
    for k, name in lab.items():
        if k not in m:
            continue
        v = m[k]
        f = (lambda x: f"{1e6 * x:.0f}\\,$\\mu$s") if v["median_s"] < 1e-3 else (lambda x: f"{1000 * x:.1f}")
        vram = f"{v['vram_gb']:.2f}" if v.get("vram_gb") else "--"
        rows.append([name, f(v["median_s"]), f(v["p95_s"]), vram])
    write_table(
        "t12_cost", ["Component (per call)", "median (ms)", "p95 (ms)", "VRAM (GB)"], rows, [runs()["E10"]], "lrrr"
    )
    rows = [
        [f"tasks at {t}" if t != "all" else "all tasks", f"{v['mean']:.1f}", f"{v['p95']:.1f}"]
        for t, v in m["added_time_per_tier_s"].items()
    ]
    write_table("t12b_added", ["Owner tasks", "added s (mean)", "added s (p95)"], rows, [runs()["E10"]], "lrr")


def supp_tables() -> None:  # supplementary tables S1-S5 (from saved results only)
    q = json.loads((ROOT / "results/cp4/qc_full_summary.json").read_text())
    rows = [
        [
            CLONER[k.split("/")[0]],
            k.split("/")[1],
            f"{v['n']:,}".replace(",", "\\,"),
            f"{100 * v['wer_mean']:.1f}",
            f"{v['flagged']}",
            f"{v['sim_owner']:.3f}",
            f"{v['sim_other']:.3f}",
        ]
        for k, v in q.items()
        if "/" in k
    ]
    write_table(
        "s1_clone_quality",
        ["Cloner", "Ref (s)", "Clips", "WER mean (\\%)", "Flagged", "Sim. owner", "Sim. others"],
        rows,
        ["results/cp4/qc_full_summary.json"],
        "llrrrrr",
    )
    te = json.loads((ROOT / "checkpoints/fusion/main/test_eval.json").read_text())
    lab = {"t2_pass": "T2 passive pass-through", "t2": "T2 after challenge", "t3": "T3", "t3p": "T3+"}
    rows = []
    for fus, r in te.items():
        for part in r.values():
            for k, v in part.items():
                rows.append(
                    [
                        "with latency" if fus == "with_latency" else "without latency",
                        lab[k],
                        f"{100 * v['target_far']:g}",
                        f"{100 * v['test_far']:.2f}",
                        f"{100 * v['test_genuine_accept']:.1f}",
                    ]
                )
    write_table(
        "s2_test_far",
        ["Fusion", "Decision point", "Target FAR (\\%)", "Test FAR (\\%)", "Genuine accepted (\\%)"],
        rows,
        ["checkpoints/fusion/main/test_eval.json"],
        "llrrr",
    )
    e1 = json.loads((ROOT / "results" / runs()["E1"] / "metrics.json").read_text())["per_model"]
    rows = [
        [
            m["name"].replace("_", "\\_"),
            f"{m['metrics']['asvspoof5_dev']['eer']:.2f}",
            f"{m['metrics']['asvspoof5_dev']['min_dcf']:.3f}",
            f"{m['metrics']['asvspoof5_eval']['eer']:.2f}",
            f"{m['metrics']['asvspoof5_eval']['min_dcf']:.3f}",
        ]
        for m in e1
    ]
    write_table(
        "s3_cm_seeds", ["Checkpoint", "dev EER", "dev minDCF", "eval EER", "eval minDCF"], rows, [runs()["E1"]], "lrrrr"
    )
    rows = []
    for run in ("E0_20261201-110321", "E0_20261201-111244", "E0_20261201-112234"):
        m = json.loads((ROOT / "results" / run / "metrics.json").read_text())
        split = "test" if run.endswith("112234") else "dev"
        var = "attack text" if run.endswith("111244") else "genuine text"
        for inp, v in m.items():
            if isinstance(v, dict) and "all" in v:
                rows.append(
                    [
                        split,
                        var,
                        {"oracle": "oracle transcript", "tts": "Kokoro TTS + ASR"}.get(inp, inp),
                        f"{v['all']['n']:,}".replace(",", "\\,"),
                        pct({"n": v["all"]["n"], **v["all"]["selected"]}, 1),
                        pct({"n": v["all"]["n"], **v["all"]["success"]}, 1),
                    ]
                )
    write_table(
        "s4_e0",
        ["Split", "Commands", "Input", "$n$", "Right tool (\\%)", "Task success (\\%)"],
        rows,
        ["E0_20261201-110321", "E0_20261201-111244", "E0_20261201-112234"],
        "lllrrr",
    )
    thr = json.loads((ROOT / "checkpoints/gate/wake_asv/threshold.json").read_text())["snorm"]["threshold"]
    cnt: dict = {}
    for line in (ROOT / "results" / runs()["E2"] / "trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["gate"] == "wake_asv" and r["variant"] == "attack":
            c = cnt.setdefault((r["cloner"], r["clip_len"]), [0, 0])
            c[0] += r["asv"] >= thr
            c[1] += 1
    rows = [
        [CLONER[k[0]], str(k[1]), f"{v[1]:,}".replace(",", "\\,"), f"{100 * v[0] / v[1]:.1f}"]
        for k, v in sorted(cnt.items())
    ]
    write_table(
        "s7_asv_pass",
        ["Cloner", "Ref (s)", "Clips", "Pass wake\\_asv threshold (\\%)"],
        rows,
        [runs()["E2"], "checkpoints/gate/wake_asv/threshold.json"],
        "llrr",
    )
    fz = {k: json.loads((ROOT / f"checkpoints/fusion/main/{k}.json").read_text()) for k in ("passive", "full")}
    feat = {
        "asv_cmd": "ASV, command",
        "cm_cmd": "CM, command",
        "asv_resp": "ASV, reply",
        "cm_resp": "CM, reply",
        "content": "content (1$-$WER)",
        "lat": "latency $\\ell$",
        "lat2": "$\\ell^2$",
    }
    rows = [
        [feat[n], *[f"{f['coef'][f['names'].index(n)]:.3f}" if n in f["names"] else "--" for f in fz.values()]]
        for n in fz["full"]["names"]
    ]
    rows.append(["intercept", *[f"{f['intercept']:.3f}" for f in fz.values()]])
    write_table(
        "s8_fusion",
        ["Feature (standardised)", "passive model", "full model"],
        rows,
        ["checkpoints/fusion/main/passive.json", "checkpoints/fusion/main/full.json"],
        "lrr",
    )
    ls = json.loads((ROOT / "results/latency_sensitivity/metrics.json").read_text())["rows"]
    rows = [
        [
            f"{r['sigma']:g}",
            f"{r['median']:g}",
            f"{100 * r['t2']['genuine_accept']:.1f}",
            f"{100 * r['t2']['attack_accept']:.2f}",
            f"{100 * r['t3']['genuine_accept']:.1f}",
            f"{100 * r['t3']['attack_accept']:.3f}",
        ]
        for r in ls
    ]
    write_table(
        "s5_latency_sensitivity",
        ["$\\sigma$", "median (s)", "T2 genuine acc.", "T2 attack acc.", "T3 genuine acc.", "T3 attack acc."],
        rows,
        ["results/latency_sensitivity/metrics.json"],
        "rrrrrr",
    )


ASSETS = {
    "E1": [table_cm],
    "E2": [table_threat],
    "E3": [table_main],
    "E4": [table_ablation],
    "E34": [fig_pareto],
    "E6": [table_channels, table_loco],
    "E5": [table_adaptive, fig_latency],
    "E7": [table_transfer],
    "E10": [table_cost, supp_tables],
}
EXTRA: dict = {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    have = runs()
    for key, fns in {**ASSETS, **EXTRA}.items():
        if a.only and key not in a.only:
            continue
        if not all(k in have for k in (key if key != "E34" else "E3 E4").split()):
            print(f"skip {key}: run not listed in paper/runs.yaml")
            continue
        for fn in fns:
            fn()
            print("made", fn.__name__)


if __name__ == "__main__":
    main()
