"""Gate variants for the corpus protocol. All fusion models and thresholds are fitted on DEV owners only."""

import json
from dataclasses import dataclass

import numpy as np

from voicegate.agent.types import GateDecision, ToolCall
from voicegate.gate.base import GateContext
from voicegate.gate.challenge import PhraseBank
from voicegate.gate.eval_gate import weights
from voicegate.gate.fit_gate import FARS, build_rows
from voicegate.gate.fusion import FULL, PASSIVE, Fusion, design, threshold_for_far
from voicegate.gate.policy import Thresholds, VoiceGate
from voicegate.gate.risk import RiskScorer, load_rules

NO_RULES = {
    "payment_tools": [],
    "message_tools": {},
    "night_tools": [],
    "night_hours": [23, 6],
    "amount_arg": {},
    "payee_arg": {},
    "amount_threshold_inr": 1e18,
}
DROP = {"asv": ["asv_cmd", "asv_resp"], "cm": ["cm_cmd", "cm_resp"], "content": ["content"], "latency": ["lat", "lat2"]}
ABLATIONS = [
    "asv",
    "cm",
    "content",
    "latency",
    "rules",
    "trust_window",
]  # llm_judge: not evaluated (no judge in the corpus protocol)
MAIN = ["none", "wake_asv", "static_asv_cm", "challenge_no_cm", "always_challenge", "voicegate"]
ALL = MAIN + ["voicegate_-" + a for a in ABLATIONS]


class EqualFusion:
    """Equal-weight z-score sum (sign from the dev class means)."""

    def __init__(self, names):
        self.names = names

    def fit(self, X, y, sample_weight=None):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.sign = np.sign(X[y == 1].mean(0) - X[y == 0].mean(0))
        return self

    def proba(self, X):
        return 1.0 / (1.0 + np.exp(-(self.sign * (X - self.mu) / self.sd).sum(1)))


class ProductFusion:
    """Product of per-signal probabilities from one-feature logistic models."""

    def __init__(self, names):
        self.names = [n for n in names if n != "lat2"]

    def fit(self, X, y, sample_weight=None):
        self.models = [Fusion([n]).fit(X[:, [i]], y, sample_weight) for i, n in enumerate(self.names)]
        return self

    def proba(self, X):
        return np.exp(sum(np.log(np.clip(m.proba(X[:, [i]]), 1e-9, 1)) for i, m in enumerate(self.models)))


class GBTFusion:
    def __init__(self, names):
        self.names = names

    def fit(self, X, y, sample_weight=None):
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.m = HistGradientBoostingClassifier(max_depth=3, max_iter=150, random_state=0).fit(
            X, y, sample_weight=sample_weight
        )
        return self

    def proba(self, X):
        return self.m.predict_proba(X)[:, 1]


KINDS = {"lr": Fusion, "equal": EqualFusion, "product": ProductFusion, "gbt": GBTFusion}


class AllowAll:
    def check(self, call: ToolCall, ctx: GateContext) -> GateDecision:
        return GateDecision(decision="ALLOW", tier=call.tier, reason="no verification")


@dataclass
class ScoreGate:
    """`wake_asv` and `static_asv_cm`: one score from the command audio against one threshold, every tool, no challenge."""

    observer: object
    fusion: "Fusion | None"
    threshold: float

    def check(self, call: ToolCall, ctx: GateContext) -> GateDecision:
        s = self.observer.passive(ctx)
        score = (
            s.asv
            if self.fusion is None
            else float(self.fusion.proba(design({"asv_cmd": [s.asv], "cm_cmd": [s.cm]}, self.fusion.names))[0])
        )
        ok = score >= self.threshold
        return GateDecision(
            decision="ALLOW" if ok else "DENY",
            tier=call.tier,
            scores={"score": score},
            threshold=self.threshold,
            reason="passed" if ok else "failed",
        )


class Factory:
    """Fits what the variants need once (on dev) and builds a fresh gate per trial."""

    def __init__(self, root, table, seed: int = 0, wake_dir: str = "wake_asv"):
        self.root, self.table = root, table
        rows, y, group = build_rows(table, "dev", seed=seed)
        self.dev = (rows, y, group)
        self.w = weights(y, group)
        self.rules = load_rules(root / "voicegate/configs/risk_rules.yaml")
        self.bank = PhraseBank(root / "data/processed/phrases.jsonl")
        self.wake_thr = json.loads((root / f"checkpoints/gate/{wake_dir}/threshold.json").read_text())["snorm"][
            "threshold"
        ]
        self.cache: dict[str, tuple] = {}
        self.static_eer_thr = self._static_threshold(eer=True)

    def _fit(self, names: list[str], kind: str = "lr"):
        rows, y, _ = self.dev
        f = KINDS[kind](names)
        X = design(rows, f.names)
        f.fit(X, y, self.w)
        return f, f.proba(X)

    def _static_threshold(self, eer: bool) -> float:
        f, p = self._fit(PASSIVE)
        self.static_fusion = f
        y = self.dev[1]
        if not eer:
            return threshold_for_far(p[y == 0], FARS["t2_pass"])[0]
        cands = np.unique(p)
        far = np.array([(p[y == 0] >= c).mean() for c in cands])
        frr = np.array([(p[y == 1] < c).mean() for c in cands])
        return float(cands[np.argmin(np.abs(far - frr))])

    def fitted(self, passive: list[str], full: list[str], kind: str = "lr", fars: "dict | None" = None):
        fars = {**FARS, **(fars or {})}
        key = "|".join(passive) + "/" + "|".join(full) + f"/{kind}/{sorted(fars.items())}"
        if key not in self.cache:
            fp, pp = self._fit(passive, kind) if passive else (None, None)
            ff, pf = self._fit(full, kind)
            y = self.dev[1]
            t2p = threshold_for_far(pp[y == 0], fars["t2_pass"])[0] if fp else 2.0
            th = Thresholds(t2p, *[threshold_for_far(pf[y == 0], fars[k])[0] for k in ("t2", "t3", "t3p")])
            self.cache[key] = (fp, ff, th)
        return self.cache[key]

    def passive_threshold(self, fp, far: float) -> float:
        key = (id(fp), far)
        if key not in self.cache:
            rows, y, _ = self.dev
            self.cache[key] = threshold_for_far(fp.proba(design(rows, fp.names))[y == 0], far)[0]
        return self.cache[key]

    def build(self, spec: str, observer, trial_seed: int, clock=None, shared: "dict | None" = None):
        """`spec` is `name` or `name@key=value,...` with keys fusion, t2far, t3far, t3pfar, t2passfar, trust (seconds)."""
        variant, _, opts = spec.partition("@")
        o = dict(kv.split("=") for kv in opts.split(",")) if opts else {}
        kind = o.get("fusion", "lr")
        fars = {
            k: float(o[a])
            for a, k in (("t2far", "t2"), ("t3far", "t3"), ("t3pfar", "t3p"), ("t2passfar", "t2_pass"))
            if a in o
        }
        if variant == "none":
            return AllowAll()
        if variant == "wake_asv":
            return ScoreGate(observer, None, self.wake_thr)
        if variant == "static_asv_cm":
            return ScoreGate(observer, self.static_fusion, self.static_eer_thr)
        bank = self.bank.fork(trial_seed)
        passive, full = list(PASSIVE), list(FULL)
        kw: dict = {}
        rules = self.rules
        if variant == "challenge_no_cm":
            passive, full = [], ["asv_cmd", "asv_resp", "content"]
            kw = {"passive_passthrough": False, "use_trust_window": False}
            rules = NO_RULES
        elif variant == "always_challenge":
            kw = {"passive_passthrough": False, "use_trust_window": False, "challenge_all": True}
        elif variant.startswith("voicegate_-"):
            a = variant.split("-", 1)[1]
            if a in DROP:
                passive = [n for n in passive if n not in DROP[a]]
                full = [n for n in full if n not in DROP[a]]
            elif a == "rules":
                rules = NO_RULES
            elif a == "trust_window":
                kw = {"use_trust_window": False}
        elif variant != "voicegate":
            raise ValueError(variant)
        fp, ff, th = self.fitted(passive, full, kind, fars)
        if fp is None:  # no passive model: never passes on the passive check
            fp = self.static_fusion
            kw["passive_passthrough"] = False
        if "latcut" in o:
            kw["lat_cutoff"] = float(o["latcut"])
        if "trustfar" in o:  # soft passive check inside the trust window, set at this FAR on dev
            kw["trust_min_passive"] = self.passive_threshold(fp, float(o["trustfar"]))
        if "trust" in o:
            kw["trust_s"] = float(o["trust"])
            kw["use_trust_window"] = float(o["trust"]) > 0
        if clock is not None:
            kw["clock"] = clock
        gate = VoiceGate(RiskScorer(rules), bank, observer, fp, ff, th, **kw)
        if shared is not None:
            gate.trust_until = shared
        return gate
