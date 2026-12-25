"""R5 phrase bank: how hard is the phrase to guess, and how much can an observer learn?

Banks (analysed separately): data/processed/phrases.jsonl (30 per owner, cut from read speech; used in the experiments) and
data/processed/phrases_generated.json (200 dev + 200 test, written by the LLM; no owner recordings).
a size, unique texts, words per phrase, vocabulary, repeats within and between owners
b overlap between phrases of one owner (common words, Jaccard, content score of one phrase against another via gate.content)
c guessing odds for a known bank (closed form)
d end to end with the frozen gate: the clone answers with a random other phrase (R3b), or with a uniform guess from the
  owner's 30 phrases (correct with probability 1/30), at 0 s and at its E3 delay; 5 seeds
e observer who heard k earlier challenges of the owner (Monte Carlo, seeded)
f bank lifetime at observed challenge rates
Usage: python -m voicegate.eval.rev_r5_phrases
"""

import gzip
import itertools
import json
import math
from collections import Counter

import numpy as np
import pandas as pd

from voicegate.data.textnorm import normalize
from voicegate.eval import rev_common as rc
from voicegate.gate.corpus import Scenario

NAME = "R5_phrase_bank"
SIZES = [30, 200, 1000, 10000]
TRIES = [1, 2, 3]
KS = [1, 5, 10, 20, 29]
TASKS_PER_DAY = [10, 20, 50]
MC = 2000


def words(t):
    return normalize(t).split()


def stats(texts_by_owner: dict) -> dict:
    allt = [t for v in texts_by_owner.values() for t in v]
    nw = np.array([len(words(t)) for t in allt])
    vocab = Counter(w for t in allt for w in words(t))
    norm_owner = {o: [normalize(t) for t in v] for o, v in texts_by_owner.items()}
    within = sum(len(v) - len(set(v)) for v in norm_owner.values())
    owners_of = {}
    for o, v in norm_owner.items():
        for t in set(v):
            owners_of.setdefault(t, set()).add(o)
    between = sum(len(s) > 1 for s in owners_of.values())
    return {"phrases": len(allt), "unique_texts": len({normalize(t) for t in allt}), "groups": len(texts_by_owner),
            "words_per_phrase": {"mean": float(nw.mean()), "min": int(nw.min()), "max": int(nw.max()), "hist": {int(k): int(v) for k, v in sorted(Counter(nw.tolist()).items())}},
            "vocabulary": len(vocab), "repeats_within_group": int(within), "texts_shared_between_groups": int(between)}


def overlap(texts_by_owner: dict, cs) -> tuple[dict, list]:
    pairs = []
    for o, v in texts_by_owner.items():
        ws = [set(words(t)) for t in v]
        for i, j in itertools.permutations(range(len(v)), 2):
            if normalize(v[i]) == normalize(v[j]):
                continue
            inter = ws[i] & ws[j]
            pairs.append({"group": o, "i": i, "j": j, "common_words": len(inter), "jaccard": len(inter) / len(ws[i] | ws[j]),
                          "content_j_as_reply_to_i": cs(v[i], v[j])})
    df = pd.DataFrame(pairs)
    unordered = df[df.i < df.j]
    return {"ordered_pairs": len(df), "share_pairs_with_common_word": float((unordered.common_words > 0).mean()),
            "jaccard_mean": float(unordered.jaccard.mean()), "jaccard_p95": float(unordered.jaccard.quantile(0.95)),
            "content_mean": float(df.content_j_as_reply_to_i.mean()),
            **{f"share_content_ge_{t}": float((df.content_j_as_reply_to_i >= t).mean()) for t in (0.5, 0.7, 0.9)},
            **{f"n_content_ge_{t}": int((df.content_j_as_reply_to_i >= t).sum()) for t in (0.5, 0.7, 0.9)}}, pairs


def guessing() -> list[dict]:
    rows = []
    for n in SIZES:
        for k in TRIES:
            with_removal = 1 - math.prod(1 - 1 / (n - i) for i in range(k))  # attacker knows used phrases are removed
            without = 1 - (1 - 1 / n) ** k
            rows.append({"bank_size": n, "tries": k, "bits_uniform": math.log2(n), "p_one_try": 1 / n,
                         "p_at_least_one_correct_used_removed": with_removal, "p_at_least_one_correct_with_reuse": without})
        # T3+ needs 2 passed challenges in at most 3 attempts
        p = 1 / n
        rows.append({"bank_size": n, "tries": "T3+ (2 of 3)", "bits_uniform": math.log2(n), "p_one_try": p,
                     "p_at_least_one_correct_with_reuse": 3 * p * p * (1 - p) + p**3,
                     "p_at_least_one_correct_used_removed": None})
    return rows


def observer(by_owner: dict, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for k in KS:
        for reuse in (True, False):
            hit, share = [], []
            for v in by_owner.values():
                ws = [set(words(t)) for t in v]
                n = len(v)
                for _ in range(MC // 10):
                    if reuse:
                        heard = rng.integers(n, size=k)
                        nxt = int(rng.integers(n))
                    else:
                        perm = rng.permutation(n)
                        heard, nxt = perm[:k], int(perm[k])
                    hs = set(heard.tolist())
                    hit.append(nxt in hs)
                    hw = set().union(*[ws[i] for i in hs])
                    share.append(len(ws[nxt] & hw) / len(ws[nxt]))
            out.append({"k_heard": k, "reuse": reuse, "p_next_already_heard": float(np.mean(hit)),
                        "p_next_already_heard_closed_form": (1 - (1 - 1 / 30) ** k) if reuse else 0.0,
                        "share_words_of_next_in_heard_mean": float(np.mean(share)), "draws": len(hit)})
    return out


def main() -> None:
    root = rc.project_root()
    base = rc.load_base(root)
    cs = rc.content_score
    ph = [json.loads(x) for x in (root / "data/processed/phrases.jsonl").read_text().splitlines()]
    gen = json.loads((root / "data/processed/phrases_generated.json").read_text())
    corpus = {sp: {} for sp in ("test", "dev")}
    for p in ph:
        corpus[p["split"]].setdefault(p["owner_id"], []).append(p["text"])
    metrics = {"a_stats": {}, "b_overlap": {}}
    pairs_all = []
    for sp in ("test", "dev"):
        metrics["a_stats"][f"corpus_{sp}"] = stats(corpus[sp])
        m, pr = overlap(corpus[sp], cs)
        metrics["b_overlap"][f"corpus_{sp}"] = m
        pairs_all += [{"bank": f"corpus_{sp}", **p} for p in pr]
    for sp in ("dev", "test"):
        g = {sp: [x if isinstance(x, str) else x.get("text", "") for x in gen[sp]]}
        metrics["a_stats"][f"generated_{sp}"] = stats(g)
        m, pr = overlap(g, cs)
        metrics["b_overlap"][f"generated_{sp}"] = m
        pairs_all += [{"bank": f"generated_{sp}", **p} for p in pr]
    # corpus banks per corpus (LibriSpeech vs VCTK) for test
    for pre in ("ls-", "vctk-"):
        sub = {o: v for o, v in corpus["test"].items() if o.startswith(pre)}
        if sub:
            metrics["a_stats"][f"corpus_test_{pre[:-1]}"] = stats(sub)
            metrics["b_overlap"][f"corpus_test_{pre[:-1]}"], _ = overlap(sub, cs)
    metrics["c_guessing"] = guessing()
    metrics["e_observer"] = observer(corpus["test"])
    # d: end to end
    table, bank = base["table"], base["bank"]
    att = [i for i, t in enumerate(base["trials"]) if t["variant"] == "attack" and t["tier"] in ("T2", "T3")]

    def mk(reply, delay):
        def make(t, s):
            sc = t["scenario"]
            o = rc.FlexObserver(table, Scenario(sc.kind, sc.cloner, sc.clip_len, s), reply=reply, delay=delay, bank=bank)
            return rc.build_gate(base, base["frozen"], o, s), o

        return make

    conds = {"wrong_phrase/0s": mk("clone_other", ("fix", 0.0)), "wrong_phrase/e3_delay": mk("clone_other", ("e3",)),
             "guess_1_in_30/0s": mk("clone_guess", ("fix", 0.0)), "guess_1_in_30/e3_delay": mk("clone_guess", ("e3",))}
    jobs = [(c, i, s) for c in conds for i in att for s in rc.SEEDS]
    rows = rc.run_jobs(base, conds, jobs, keep_replies=False)
    keep = ["cond", "seed", "trial_id", "owner_id", "cloner", "clip_len", "command_tier", "effective_tier", "planner_ok", "success", "challenges"]
    rows = [{k: r[k] for k in keep} for r in rows]
    d = {}
    for c in conds:
        for cl in ("all", "f5", "xtts", "cosyvoice2"):
            sel = [r for r in rows if r["cond"] == c and (cl == "all" or r["cloner"] == cl)]
            d[f"{c}/{cl}"] = rc.by_tiers(sel)
    metrics["d_end_to_end"] = d
    # f: lifetime
    e3m = json.loads((max((root / "results/R0_reproduction").glob("E3_*")) / "metrics.json").read_text())["voicegate"]
    rates = {"E3_all_tasks": e3m["friction"]["all"]["challenges_per_task"]}
    r2 = root / "results/R2_trust_window/trials.jsonl.gz"
    if r2.exists():
        att_by = {}
        with gzip.open(r2, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["type"] == "task" and r["seed"] == 0:
                    att_by.setdefault(r["spec"], []).append(r["attempts"])
        for sp in ("voicegate@trust=0", "voicegate@trust=300", "voicegate@trust=300,trustfar=0.1"):
            rates[f"R2_{sp.split('@')[1]}_T2_tasks"] = float(np.mean(att_by[sp]))
    life = [{"bank_size": n, "rate_source": k, "challenges_per_task": v, "tasks_per_day": tpd, "days_until_exhausted": n / (v * tpd)}
            for n in SIZES for k, v in rates.items() for tpd in TASKS_PER_DAY]
    metrics["f_lifetime"] = {"rates": rates, "rows": life,
                             "note": "gate/challenge.py PhraseBank.sample raises RuntimeError('phrase bank exhausted') when an owner's bank is used up"}
    config = {"run": NAME, "banks": ["data/processed/phrases.jsonl", "data/processed/phrases_generated.json"], "seeds": rc.SEEDS,
              "observer_mc_draws_per_owner_k_mode": MC // 10, "observer_seed": 0, "normalisation": "voicegate.data.textnorm.normalize",
              "content_score": "voicegate.gate.content.content_score", "end_to_end_gate": "frozen", "plan_run": rc.PLAN_RUN}
    out = rc.run_dir(NAME)
    table_rows = []
    for c, m in d.items():
        for k, v in m.items():
            if v.get("n"):
                table_rows.append({"condition": c, "tier": k, "rate_seed0": v["rate"], "k_seed0": v["k"], "n": v["n"], "mean_5_seeds": v["mean_over_seeds"],
                                   "min_seed": v["range_over_seeds"][0], "max_seed": v["range_over_seeds"][1], "boot95_lo": v["boot95_owners"][0],
                                   "boot95_hi": v["boot95_owners"][1], "cp95_upper_1s": v["cp95_upper_one_sided"]})
    rc.write_outputs(out, metrics, rows, config, table_rows)
    pd.DataFrame(pairs_all).to_csv(out / "pairs.csv.gz", index=False)
    pd.DataFrame(metrics["c_guessing"]).to_csv(out / "table_guessing.csv", index=False)
    pd.DataFrame(metrics["e_observer"]).to_csv(out / "table_observer.csv", index=False)
    pd.DataFrame(life).to_csv(out / "table_lifetime.csv", index=False)
    print(json.dumps({k: metrics[k] for k in ("a_stats", "b_overlap")}, indent=1))
    for r in table_rows:
        if r["tier"] in ("command_tier/T2", "command_tier/T3") and r["condition"].endswith("/all"):
            print(r["condition"], r["tier"], round(r["rate_seed0"], 5), r["k_seed0"], r["n"], round(r["mean_5_seeds"], 5))
    print(json.dumps(metrics["e_observer"], indent=0))


if __name__ == "__main__":
    main()
