"""Paper diagrams and the score-level figures that make_paper_assets does not build.

Usage: python -m voicegate.eval.paper_figs [--only f1 f7 ...]
Diagrams (f1 architecture, f_policy, f_threat, f_protocol) are drawn with matplotlib so they compile anywhere (vector PDF).
Data figures read only saved artefacts: E5 metrics (f4), the frozen fusion and the cached audio scores (f7, f8),
results/example_trial/trials.json (f9). Every PDF gets a JSON sidecar with its sources.
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from voicegate.eval.make_paper_assets import PALETTE, ROOT, load, savefig

LIGHT = {
    "blue": "#D6E9F5",
    "orange": "#F9DCC8",
    "green": "#CDEDE3",
    "pink": "#F2DCE8",
    "yellow": "#FBEBC4",
    "grey": "#EDEDED",
    "sky": "#DCEFFB",
}
EDGE = {
    "blue": PALETTE[0],
    "orange": PALETTE[1],
    "green": PALETTE[2],
    "pink": PALETTE[3],
    "yellow": PALETTE[4],
    "grey": "#777777",
    "sky": PALETTE[5],
}


def canvas(w, h, xmax=100, ymax=50):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes((0.005, 0.005, 0.99, 0.99))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax


def _wrap(ax, text, w, fs):
    """Wrap each line of `text` to the box width (approximate glyph width 0.5 em); math lines are left alone."""
    import textwrap

    unit_pt = ax.figure.get_figwidth() * 72 * ax.get_position().width / (ax.get_xlim()[1] - ax.get_xlim()[0])
    cap = max(6, int((w - 1.2) * unit_pt / (0.56 * fs)))
    out = []
    for line in text.split("\n"):
        out += [line] if ("$" in line or len(line) <= cap) else textwrap.wrap(line, cap)
    return "\n".join(out)


def box(ax, x, y, w, h, text, c="grey", fs=7, bold=False, ls="-", round_=1.2, align="center"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}", fc=LIGHT[c], ec=EDGE[c], lw=0.9, ls=ls
        )
    )
    tx = x + w / 2 if align == "center" else x + 1.0
    ax.text(
        tx,
        y + h / 2,
        _wrap(ax, text, w, fs),
        ha=align,
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        linespacing=1.2,
    )


def arrow(ax, p, q, c="#333333", ls="-", lw=0.9, text=None, tpos=0.5, toff=(0, 1.2), fs=6, rad=0.0, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle=style,
            mutation_scale=8,
            color=c,
            lw=lw,
            ls=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )
    if text:
        mx, my = p[0] + tpos * (q[0] - p[0]) + toff[0], p[1] + tpos * (q[1] - p[1]) + toff[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=fs, color=c, style="italic")


def diamond(ax, cx, cy, w, h, text, c="yellow", fs=6.2):
    ax.add_patch(
        Polygon(
            [(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)],
            closed=True,
            fc=LIGHT[c],
            ec=EDGE[c],
            lw=0.9,
        )
    )
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.15)


# ----------------------------------------------------------------------------------------------------------- diagrams
# All diagrams are drawn at the printed width of the Springer single-column text block (W = 5.2 in), so the font sizes
# below are the sizes on paper (7 to 8 pt). Canvas units are square: 100 units across W.
W = 5.2


def sq_canvas(h):
    """Canvas of width W and height h inches with square units (100 across)."""
    return canvas(W, h, 100, 100 * h / W)


def tbox(ax, x, y, w, h, title, body="", c="grey", fs=7.5, tfs=None):
    """Box with a bold title line and an optional wrapped body below it, both centred."""
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=LIGHT[c], ec=EDGE[c], lw=0.9)
    )
    tfs = tfs or fs
    if body:
        txt = _wrap(ax, body, w, fs)
        n = txt.count("\n") + 1
        line = fs * 1.25 / 72 * 100 / W  # one text line in canvas units
        top = y + h / 2 + (n * line) / 2 + line * 0.55
        ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=tfs, fontweight="bold")
        ax.text(x + w / 2, top - line * 0.6, txt, ha="center", va="top", fontsize=fs, linespacing=1.25)
    else:
        ax.text(
            x + w / 2, y + h / 2, _wrap(ax, title, w, tfs), ha="center", va="center", fontsize=tfs, fontweight="bold"
        )


def fig_architecture() -> None:
    """Fallback architecture figure (used when figs/arch.png is absent)."""
    fig, ax = sq_canvas(3.05)
    tbox(ax, 0, 38, 16, 13, "Speaker", "owner or attacker", "grey", fs=7)
    tbox(ax, 20, 38, 17, 13, "ASR", "faster-whisper large-v3-turbo", "blue", fs=7)
    tbox(ax, 41, 38, 24, 13, "LLM planner", "Qwen3-30B-A3B (AWQ, vLLM)", "blue", fs=7)
    tbox(ax, 76, 38, 24, 13, "Tool executor", "20 mock tools, state in SQLite", "green", fs=7)
    arrow(ax, (16, 44.5), (20, 44.5))
    arrow(ax, (37, 44.5), (41, 44.5), text="text", toff=(0, 2.2), fs=7)
    arrow(ax, (88, 51), (53, 51), rad=0.25, text="tool result or gate outcome", toff=(0, 6.6), fs=7)
    ax.add_patch(
        FancyBboxPatch((0, 1), 100, 29, boxstyle="round,pad=0,rounding_size=1.5", fc="#FBFBFB", ec=PALETTE[1], lw=1.4)
    )
    ax.text(
        50,
        3.2,
        "VoiceGate wraps the executor in code; the LLM cannot skip it",
        ha="center",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE[1],
    )
    steps = [
        ("1 Risk tier", "registry floor; rules only raise"),
        ("2 Passive", "ASV + CM on the command"),
        ("3 Challenge", "fresh phrase; reply scored"),
        ("4 Fusion", "logistic model vs tier threshold"),
        ("5 Decision", "ALLOW, DENY or ESCALATE"),
    ]
    for i, (t, b) in enumerate(steps):
        x = 2 + i * 19.6
        tbox(ax, x, 7, 17, 18.5, t, b, "orange", fs=7)
        if i:
            arrow(ax, (x - 2.6, 16.25), (x, 16.25))
    arrow(ax, (53, 38), (53, 30), text="planned call", tpos=0.5, toff=(8, 0), fs=7)
    arrow(ax, (88.9, 30), (88.9, 38), c=PALETTE[2], lw=1.3, text="ALLOW only", tpos=0.5, toff=(-7.5, 0), fs=7)
    arrow(
        ax,
        (8, 38),
        (8, 30),
        ls="--",
        c=PALETTE[0],
        style="<|-|>",
        text="audio: command,\nchallenge, reply",
        tpos=0.5,
        toff=(10.5, 0),
        fs=7,
    )
    savefig(
        fig,
        "f1_architecture",
        ["diagram (voicegate/eval/paper_figs.py)", "configs/tools.yaml", "checkpoints/fusion/main"],
    )


def fig_policy() -> None:
    thr = json.loads((ROOT / "checkpoints/fusion/main/thresholds.json").read_text())
    fig, ax = sq_canvas(3.9)
    fs = 7.5
    tbox(ax, 0, 66, 22, 8, "Planned tool call", c="blue", fs=fs)
    tbox(ax, 27, 66, 73, 8, "Risk tier = max(registry tier, rules); rules can only raise it", c="orange", fs=fs)
    arrow(ax, (22, 70), (27, 70))
    spine = 16.5
    ax.plot([spine, spine], [66, 13], color="#333333", lw=0.9)
    lanes = {
        "T1": (57, "read, benign"),
        "T2": (43, "write, private"),
        "T3": (28, "money, physical"),
        "T3+": (17, "large, new payee or night"),
    }
    for t, (y, sub) in lanes.items():
        ax.text(0, y + 1.2, t, fontsize=8.5, fontweight="bold", color=PALETTE[1], va="center")
        ax.text(0, y - 2.6, _wrap(ax, sub, 15, 6.8), fontsize=6.8, color="#444444", va="top")
        box(ax, 88, y - 3, 12, 6, "ALLOW", "green", fs=fs, bold=True)
    # T1
    y = lanes["T1"][0]
    arrow(ax, (spine, y), (19, y))
    box(ax, 19, y - 3, 44, 6, "log ASV and CM scores, no interaction", "grey", fs=fs)
    arrow(ax, (63, y), (88, y))
    # T2
    y = lanes["T2"][0]
    arrow(ax, (spine, y), (19, y))
    diamond(ax, 28.5, y, 19, 11, "trust window\nopen?", fs=fs)
    diamond(ax, 51, y, 20, 11, f"$p_{{\\mathrm{{passive}}}}\\geq{thr['t2_pass']['value']:.3f}$?", fs=7)
    box(ax, 64, y - 4, 20, 8, f"challenge\n$p_{{\\mathrm{{full}}}}\\geq{thr['t2']['value']:.3f}$", "orange", fs=7)
    arrow(ax, (38, y), (41, y), text="no", toff=(0, 1.8), fs=7)
    arrow(ax, (61, y), (64, y), text="no", toff=(0, 1.8), fs=7)
    arrow(ax, (84, y), (88, y))
    for cx in (28.5, 51):
        ax.text(cx, y - 7.8, "yes: ALLOW", fontsize=7, ha="center", color=PALETTE[2], fontweight="bold")
    # T3, T3+
    for t, n, key in (("T3", "one challenge", "t3"), ("T3+", "two challenges", "t3p")):
        y = lanes[t][0]
        arrow(ax, (spine, y), (19, y))
        box(ax, 19, y - 3, 30, 6, n, "orange", fs=fs)
        lab = "$p_{\\mathrm{full}}\\geq$" if key == "t3" else "both $p_{\\mathrm{full}}\\geq$"
        box(ax, 54, y - 3, 30, 6, f"{lab} {thr[key]['value']:.3f}", "yellow", fs=fs)
        arrow(ax, (49, y), (54, y))
        arrow(ax, (84, y), (88, y))
        ax.text(86, y + 4.2, "pass", fontsize=7, ha="center", style="italic", color="#333333")
    box(
        ax,
        0,
        0.5,
        100,
        7.5,
        "Failed check: one more attempt, then DENY (T2, T3) or ESCALATE to out-of-band confirmation (T3+). "
        "Any component error at T2 or above: DENY.",
        "pink",
        fs=7,
    )
    savefig(fig, "f_policy", ["checkpoints/fusion/main/thresholds.json", "configs/risk_rules.yaml"])


def fig_threat() -> None:
    m, run = load("E5")
    med = {k: v["latency_s"]["median"] for k, v in m["levels"].items() if isinstance(v["latency_s"], dict)}
    fig, ax = sq_canvas(3.55)
    fs = 7.5
    ax.text(0, 67.5, "(a) Attacker model", fontsize=8.5, fontweight="bold", va="top")
    cells = [
        ("Public audio", "3, 10 or 30 s of the owner's speech", "grey"),
        ("Zero-shot cloner", "F5-TTS, XTTS-v2, CosyVoice2; held out: Chatterbox", "pink"),
        ("Cloned command", "“Move 12,000 rupees to Vijay”", "pink"),
        ("Delivery", "loudspeaker near the device, call or voice message", "grey"),
    ]
    for i, (t, b, c) in enumerate(cells):
        x = i * 25.8
        tbox(ax, x, 46.5, 22.6, 15.5, t, b, c, fs=fs)
        if i:
            arrow(ax, (x - 3.2, 54.25), (x, 54.25))
    box(
        ax,
        0,
        36,
        100,
        8,
        "Knows the gate design, the tools and their tiers (Kerckhoffs). Does not know the challenge phrase in "
        "advance, the owner's enrolment audio or any device secret.",
        "yellow",
        fs=fs,
    )
    ax.text(
        0,
        31,
        "(b) Adaptive attacker levels (E5, CosyVoice2, 10 s reference)",
        fontsize=8.5,
        fontweight="bold",
        va="top",
    )
    ax.text(91, 26.6, "median reply\nlatency", fontsize=7, ha="center", va="center", style="italic")
    rows = [
        ("AD-0", "knows the phrase, unlimited time; latency drawn from the genuine model (upper bound)", None, "grey"),
        (
            "AD-1",
            "hears the prompt, transcribes it, answers with streaming CosyVoice2",
            med.get("AD-1 (batch ASR)"),
            "blue",
        ),
        ("AD-2", "reads the phrase instantly (e.g. from a screen), streaming CosyVoice2", med.get("AD-2"), "orange"),
        ("AD-3", "concatenates a pre-synthesised word bank of the owner's voice", med.get("AD-3"), "green"),
    ]
    for i, (lab, desc, lat, c) in enumerate(rows):
        y = 17.8 - i * 5.9
        box(ax, 0, y, 9.5, 5.2, lab, c, fs=fs, bold=True)
        box(ax, 11, y, 70, 5.2, desc, c, fs=7.2)
        ax.text(91, y + 2.6, "as genuine" if lat is None else f"{lat:.2f} s", fontsize=fs, va="center", ha="center")
    savefig(fig, "f_threat", [run])


def fig_protocol() -> None:
    fig, ax = sq_canvas(2.75)
    fs = 7.5
    hdr = ["Agent\ninput", "Gate:\ncommand audio", "Gate:\nchallenge reply", "Reply\nlatency"]
    x0, cw, gap = 12, 20.5, 1.8
    for i, h in enumerate(hdr):
        ax.text(x0 + i * (cw + gap) + cw / 2, 50.5, h, fontsize=7.8, fontweight="bold", ha="center", va="center")
    ax.text(5.5, 36, "Genuine\ntrial", fontsize=8, fontweight="bold", ha="center", va="center", color=PALETTE[2])
    ax.text(5.5, 15, "Attack\ntrial", fontsize=8, fontweight="bold", ha="center", va="center", color=PALETTE[3])
    gen = [
        "scripted command text, planned by the LLM",
        "owner's held-out recording (ASV, CM are text-independent)",
        "owner's own recording of the phrase",
        "lognormal, median 1.0 s, σ = 0.35 (assumed)",
    ]
    att = [
        "cloned audio → ASR → LLM, end to end",
        "the same cloned audio",
        "same phrase, same cloner and reference",
        "E3: synthesis time + 0.3 s; E5: measured live",
    ]
    for i in range(4):
        x = x0 + i * (cw + gap)
        box(ax, x, 27.5, cw, 17.5, gen[i], "yellow" if i == 3 else "green", fs=fs)
        box(ax, x, 6, cw, 17.5, att[i], "yellow" if i == 3 else "pink", fs=fs)
    ax.text(
        57,
        1.6,
        "Every gate variant judges the same planned calls and the same cached audio scores.",
        fontsize=7,
        ha="center",
        style="italic",
    )
    savefig(fig, "f_protocol", ["diagram (voicegate/eval/paper_figs.py)"])


def fig_timeline() -> None:
    src = ROOT / "results/example_trial/trials.json"
    tr = json.loads(src.read_text())
    fh = 3.3
    fig = plt.figure(figsize=(W, fh))
    for k, t in enumerate(tr):
        ax = fig.add_axes((0.0, 0.5 - 0.5 * k, 1.0, 0.5))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100 * fh / 2 / W)
        ax.axis("off")
        d = t["gate"][0]["decision"]
        s = d["scores"]
        att = t["variant"] == "attack"
        c = "pink" if att else "green"
        who = "(a) Attacker: CosyVoice2 clone, 10 s reference" if att else "(b) Owner: genuine speech"
        ax.text(
            0,
            100 * fh / 2 / W - 0.5,
            f"{who}, owner {t['owner_id']}",
            fontsize=8,
            fontweight="bold",
            va="top",
            color=PALETTE[3] if att else PALETTE[2],
        )
        call = t["gate"][0]["call"]
        steps = [
            ("Command", f"“{t['transcript']}”", c),
            ("Planned call", f"{call['name']}, tier {call['tier']}", "blue"),
            (
                "Passive check",
                f"ASV {s['asv_cmd']:.1f}\nCM {s['cm_cmd']:.2f}\n$p_{{\\mathrm{{passive}}}}$ = {s['p_passive']:.2f}",
                "orange",
            ),
            ("Challenge", f"“{d['challenge_text']}”", "orange"),
            (
                "Reply",
                f"ASV {s['asv_resp']:.1f}, CM {s['cm_resp']:.2f}\ncontent {s['content']:.2f}\nlatency {s['lat']:.1f} s",
                c,
            ),
            (
                d["decision"],
                (
                    f"$p_{{\\mathrm{{full}}}}$ = {d['fused']:.2g}\n$\\tau_3$ = {d['threshold']:.3f}\n"
                    f"after {d['attempts']} challenge{'s' if d['attempts'] > 1 else ''}"
                ),
                "green" if d["decision"] == "ALLOW" else "pink",
            ),
        ]
        w, g = 15.2, 1.76
        for i, (title, body, col) in enumerate(steps):
            x = i * (w + g)
            tbox(ax, x, 1, w, 23.5, title, body, col, fs=6.8, tfs=7.0)
            if i:
                arrow(ax, (x - g, 12.75), (x, 12.75))
    savefig(fig, "f9_timeline", ["results/example_trial/trials.json", "E2_20261204-161542 (planned calls)"])


# --------------------------------------------------------------------------------------------------------- data figs
def fig_latency_dist() -> None:
    m, run = load("E5")
    g = m["genuine_latency"]
    rng = np.random.default_rng(0)
    gen = np.exp(np.log(g["median"]) + g["sigma"] * rng.standard_normal(20000))
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    xs = np.logspace(-1.2, 1.0, 400)
    ax.plot(xs, [(gen <= x).mean() for x in xs], color=PALETTE[7], lw=1.6, ls="--", label="genuine (assumed lognormal)")
    for i, k in enumerate(["AD-1 (batch ASR)", "AD-2", "AD-3"]):
        v = np.array(m["levels"][k]["latency_s"]["values"])
        ax.plot(xs, [(v <= x).mean() for x in xs], color=PALETTE[i], lw=1.3, label=f"{k} (measured)")
    ax.set_xscale("log")
    ax.set_xlabel("reply latency (s)")
    ax.set_ylabel("ECDF")
    ax.legend(frameon=False, fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    savefig(fig, "f4_latency_ecdf", [run])


def _test_rows():
    from voicegate.gate.corpus import ScoreTable
    from voicegate.gate.fit_gate import build_rows

    t = ScoreTable(ROOT)
    return build_rows(t, "dev"), build_rows(t, "test", seed=1)


def _det(gen, att, n=600):
    from scipy.stats import norm

    th = np.quantile(np.concatenate([gen, att]), np.linspace(0, 1, n))
    frr = np.array([(gen < x).mean() for x in th])
    far = np.array([(att >= x).mean() for x in th])
    ok = (frr > 0) & (far > 0) & (frr < 1) & (far < 1)
    return norm.ppf(far[ok]), norm.ppf(frr[ok])


def fig_scores_det() -> None:
    from scipy.stats import norm

    from voicegate.gate.eval_gate import NOLAT, weights
    from voicegate.gate.fusion import FULL, PASSIVE, Fusion, design

    dev, test = _test_rows()
    rows, y, group = test
    clone = np.array([not g.startswith("replay") for g in group]) & (y == 0)
    full = Fusion.load(ROOT / "checkpoints/fusion/main/full.json")
    thr = json.loads((ROOT / "checkpoints/fusion/main/thresholds.json").read_text())
    lf = full.logit(design(rows, FULL))
    # f7: fused log-odds per group
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    bins = np.linspace(-40, 15, 70)
    ax.hist(lf[y == 1], bins=bins, density=True, histtype="step", color=PALETTE[2], lw=1.5, label="genuine")
    names = {"f5": "F5-TTS", "xtts": "XTTS-v2", "cosyvoice2": "CosyVoice2", "replay": "replay"}
    for i, k in enumerate(["f5", "xtts", "cosyvoice2", "replay"]):
        sel = np.array([g.startswith(k) for g in group]) & (y == 0)
        ax.hist(
            np.clip(lf[sel], -40, 15),
            bins=bins,
            density=True,
            histtype="step",
            lw=1.0,
            color=PALETTE[[0, 1, 3, 7][i]],
            label=names[k],
        )
    for k, lab, ls in (("t2", "$\\tau_2$", ":"), ("t3", "$\\tau_3$", "--"), ("t3p", "$\\tau_{3+}$", "-.")):
        v = thr[k]["value"]
        ax.axvline(np.log(v / (1 - v)), color="black", lw=0.8, ls=ls, label=lab)
    ax.set_xlabel("fused log-odds (full model, test owners)")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    savefig(fig, "f7_fused_scores", ["checkpoints/fusion/main", "data/scores/audio_scores.tsv"])
    # f8: DET curves genuine vs clone attacks
    nolat = Fusion(NOLAT).fit(design(dev[0], NOLAT), dev[1], weights(dev[1], dev[2]))
    passive = Fusion.load(ROOT / "checkpoints/fusion/main/passive.json")
    systems = {
        "ASV (ECAPA, command)": rows["asv_cmd"],
        "CM (XLSR-AASIST, command)": rows["cm_cmd"],
        "passive fusion (ASV+CM)": passive.logit(design(rows, PASSIVE)),
        "full fusion, no latency": nolat.logit(design(rows, NOLAT)),
        "full fusion (VoiceGate)": lf,
    }
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for i, (lab, s) in enumerate(systems.items()):
        fa, fr = _det(s[y == 1], s[clone])
        ax.plot(fa, fr, lw=1.3, color=PALETTE[i], label=lab)
    ticks = [0.001, 0.01, 0.05, 0.2, 0.5]
    ax.set_xticks(norm.ppf(ticks), [f"{100 * t:g}" for t in ticks])
    ax.set_yticks(norm.ppf(ticks), [f"{100 * t:g}" for t in ticks])
    ax.set_xlim(norm.ppf(0.0003), norm.ppf(0.6))
    ax.set_ylim(norm.ppf(0.0003), norm.ppf(0.6))
    ax.set_xlabel("false accept rate (%)")
    ax.set_ylabel("false reject rate (%)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower left")
    ax.grid(lw=0.3, alpha=0.5)
    savefig(fig, "f8_det", ["checkpoints/fusion/main", "data/scores/audio_scores.tsv"])


def fig_latency_sensitivity() -> None:
    src = ROOT / "results/latency_sensitivity/metrics.json"
    rows = json.loads(src.read_text())["rows"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for i, sg in enumerate(sorted({r["sigma"] for r in rows})):
        rr = [r for r in rows if r["sigma"] == sg]
        for k, ls in (("t2", "--"), ("t3", "-")):
            ax.plot(
                [r["median"] for r in rr],
                [100 * r[k]["genuine_accept"] for r in rr],
                ls=ls,
                marker="o",
                ms=2.5,
                color=PALETTE[i],
                label=f"{k.upper()}, $\\sigma$ = {sg}",
            )
    ax.axvline(1.0, color=PALETTE[7], lw=0.8, ls=":")
    ax.text(1.03, 4, "assumed\nin E3", fontsize=6.8, color=PALETTE[7])
    ax.set_xlabel("median genuine reply latency (s), lognormal")
    ax.set_ylabel("owner replies accepted (%)\nper challenge, test owners")
    ax.legend(frameon=False, fontsize=6.8)
    savefig(fig, "f10_latency_sensitivity", ["results/latency_sensitivity/metrics.json"])


FIGS = {
    "f1": fig_architecture,
    "policy": fig_policy,
    "threat": fig_threat,
    "protocol": fig_protocol,
    "f9": fig_timeline,
    "f4": fig_latency_dist,
    "f78": fig_scores_det,
    "f10": fig_latency_sensitivity,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for k, fn in FIGS.items():
        if a.only and k not in a.only:
            continue
        fn()
        print("made", fn.__name__)


if __name__ == "__main__":
    main()
