"""Figure f11 and tables t13/t14 from results/timing_stress/metrics.json (E11).   Usage: python -m voicegate.eval.timing_assets"""

import json

import matplotlib.pyplot as plt

from voicegate.eval.make_paper_assets import CLONER, PALETTE, PAPER, ROOT, savefig

plt.rcParams["font.family"] = "DejaVu Sans"
SRC = "results/timing_stress/metrics.json"
TIMES = {"AD-3": 0.15, "AD-2": 1.84, "AD-1": 3.29}  # measured medians, E5


def head(*c):
    return r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(c) + r"\end{tabular}"


def main() -> None:
    m = json.loads((ROOT / SRC).read_text())
    R = m["rows"]

    def get(part, gate, mode):
        return next(r for r in R if r["part"] == part and r["gate"] == gate and r["mode"] == mode)

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    own = [r for r in R if r["part"] == "A_owner" and r["mode"][2] == 0.35]
    ad = [r for r in R if r["part"] == "A_ad0" and r["mode"][2] == 0.35]
    x = [r["mode"][1] for r in own]
    for rows, t, c, ls, lab in (
        (own, "T2", 0, "--", "owner, T2"),
        (own, "T3", 0, "-", "owner, T3"),
        (ad, "T3", 1, "-", "AD-0 attacker, T3"),
    ):
        ax[0].plot(x, [100 * r[t]["rate"] for r in rows], ls=ls, color=PALETTE[c], marker="o", ms=2.8, label=lab)
        ax[0].fill_between(
            x,
            [100 * r[t]["ci95"][0] for r in rows],
            [100 * r[t]["ci95"][1] for r in rows],
            color=PALETTE[c],
            alpha=0.15,
            lw=0,
        )
    ax[0].axvline(1.0, color="#777777", lw=0.8, ls=":")
    ax[0].text(1.04, 101, "fitted here", fontsize=6.5, color="#555555", va="top")
    ax[0].set_xlabel("median reply time of the owner (s)")
    ax[0].set_ylabel("requests executed (%)")
    ax[0].set_ylim(0, 102)
    ax[0].legend(frameon=False, fontsize=6.8)
    B = [r for r in R if r["part"] == "B"]
    for i, c in enumerate(("cosyvoice2", "f5", "xtts")):
        ax[1].plot(
            [r["mode"][1] for r in B],
            [100 * r["T3_by_cloner"][c] for r in B],
            color=PALETTE[[3, 0, 1][i]],
            marker="o",
            ms=2.8,
            label=CLONER[c],
        )
    for k, v in TIMES.items():
        ax[1].axvline(v, color="#777777", lw=0.8, ls=":")
        ax[1].text(v + 0.04, 57, k, fontsize=6.5, color="#555555", va="top")
    ax[1].set_ylim(0, 58)
    ax[1].set_xlabel("reply time of the attacker (s)")
    ax[1].set_ylabel("T3 attack success (%)")
    ax[1].legend(frameon=True, framealpha=1, edgecolor="none", fontsize=6.8, loc=(0.56, 0.42))
    for a, s in zip(ax, "ab", strict=True):
        a.set_title(f"({s})", loc="left", fontsize=8, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "f11_timing_stress", [SRC])

    ln = ["ln", 1.0, 0.35]
    ci = lambda r: f"{100 * r['rate']:.1f} [{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}]"
    zero = lambda r: ci(r) if r["rate"] > 0 else f"0 ($\\leq${300 / r['n']:.2g})"
    out = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        "Dev attackers reply & "
        + " & ".join(
            [
                head("AD-0", "T2"),
                head("AD-0", "T3"),
                head("Best delay", "T3"),
                head("Owner", "T2"),
                head("Owner", "T3"),
                head("Owner", "all"),
            ]
        )
        + r" \\",
        r"\midrule",
    ]
    for g, lab in (
        ("frozen", "at synthesis time (E3)"),
        ("any_speed", "at any speed, 0.1 to 4 s"),
        ("on_time", "as fast as the owner"),
    ):
        o = get("A_owner" if g == "frozen" else "C_owner", g, ln)
        a = get("A_ad0" if g == "frozen" else "C_ad0", g, ln)
        best = max((r for r in R if r["part"] in ("B", "C") and r["gate"] == g), key=lambda r: r["T3"]["rate"])
        d = best["T3"]["rate"] * 100
        out.append(
            f"{lab} & {100 * a['T2']['rate']:.1f} & {zero(a['T3'])} & {d:.1f} & {100 * o['T2']['rate']:.1f} & {ci(o['T3'])} & {100 * o['all']['rate']:.1f} \\\\"
            if d >= 0.1
            else f"{lab} & {100 * a['T2']['rate']:.1f} & {zero(a['T3'])} & {d:.2f} & {100 * o['T2']['rate']:.1f} & {ci(o['T3'])} & {100 * o['all']['rate']:.1f} \\\\"
        )
    (PAPER / "tables/t13_refit.tex").write_text("\n".join([*out, r"\bottomrule", r"\end{tabular}"]) + "\n")

    P = {
        "fallback": "confirm only after a failed challenge",
        "instead": "confirm instead of the challenge",
        "both": "challenge and confirm",
    }
    out = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        "T3 policy & "
        + " & ".join(
            [
                head("Owner", "confirms"),
                head("Attacker", "confirms"),
                head("Owner", "T3"),
                head("Owner", "all"),
                head("AD-0", "T3"),
            ]
        )
        + r" \\",
        r"\midrule",
        f"voice challenge only & -- & -- & {100 * get('A_owner', 'frozen', ln)['T3']['rate']:.1f} & {100 * get('A_owner', 'frozen', ln)['all']['rate']:.1f} & {100 * get('A_ad0', 'frozen', ln)['T3']['rate']:.1f} \\\\",
    ]
    for p, lab in P.items():
        for r in m["confirmation"]:
            if r["policy"] == p:
                out.append(
                    f"{lab} & {100 * r['owner_confirms']:.0f} & {100 * r['attacker_confirms']:.0f} & {100 * r['owner_T3']:.1f} & {100 * r['owner_all']:.1f} & {100 * r['ad0_T3']:.1f} \\\\"
                )
    (PAPER / "tables/t14_confirm.tex").write_text("\n".join([*out, r"\bottomrule", r"\end{tabular}"]) + "\n")


if __name__ == "__main__":
    main()
