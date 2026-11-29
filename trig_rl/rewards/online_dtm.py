"""A DTM that follows the model during training.

It starts from a quantile-calibrated dtm.json (build_dtm.py) and re-estimates, from the rollout
groups the reward sees, the same quantities with the same rule:

  * per-dimension percentile tables: quantiles of the static table (101 points) together with the
    last `ref_window` rollout scores of that dimension, so the scale moves to the rollout
    resolution / step count and to the current model;
  * per-pair region shares and correlation over the last `window_groups` groups, blended with the
    static values as `prior_n` pseudo-images, then labelled by `label_from_stats`.

One group = the images of one prompt. `rho_within` (mean rank correlation inside a group) is saved
for analysis only. State is append-only, one file per training process
(`<state>.rank<r>.jsonl`); every process reads all of them, so the estimate is shared across
processes and survives a resume. Process 0 also writes `<state>.json` (same layout as dtm.json)
and `<state>.changes.jsonl` (every label change, with the number of groups seen).
"""
from __future__ import annotations

import glob
import json
import os
import threading
from collections import deque
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from trig.evaluation.relation_rules import label_from_stats, region_stats, spearman

from .relations import DTM

_STATS = ("synergy_density", "bottleneck_density", "a_high_b_low", "a_low_b_high", "corr")


class OnlineDTM(DTM):
    def __init__(self, static_path: str, state: str, rank: int = 0, window_groups: int = 32,
                 prior_n: float = 64, ref_window: int = 1024):
        with open(os.path.expanduser(static_path), encoding="utf-8") as f:
            d = json.load(f)
        if not d.get("reference"):
            raise ValueError(f"{static_path} has no `reference` table; rebuild it with build_dtm.py --calibration quantile")
        self.thr = d["thresholds"]
        super().__init__(d["pairs"], d["reference"], self.thr["q_low"])
        self.static_path, self.static, self.static_ref = static_path, d["pairs"], dict(self.reference)
        self.state, self.rank, self.prior_n = state, rank, float(prior_n)
        self.groups: Dict[str, deque] = {p: deque(maxlen=window_groups) for p in self.static}
        self.dim_scores: Dict[str, deque] = {dim: deque(maxlen=ref_window) for dim in self.reference}
        self.labels = {p: (v["type"], v.get("dominant")) for p, v in self.static.items()}
        self.seen = 0
        self._offsets: Dict[str, int] = {}
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(state)), exist_ok=True)
        with self._lock:
            self._sync(log_changes=False)   # resume: replay what every process wrote so far

    def update(self, dim_a: str, dim_b: str, scores: Sequence[Sequence[float]]) -> None:
        """Add one group: raw judge scores, shape (n, 2), columns in (dim_a, dim_b) order."""
        s = np.asarray(scores, float).reshape(-1, 2)
        pair = f"{dim_a}_{dim_b}"
        if pair not in self.static:
            pair, s = f"{dim_b}_{dim_a}", s[:, ::-1]
            if pair not in self.static:
                return
        line = json.dumps({"pair": pair, "a": [round(float(x), 3) for x in s[:, 0]], "b": [round(float(x), 3) for x in s[:, 1]]})
        with self._lock:
            with open(f"{self.state}.rank{self.rank}.jsonl", "a", encoding="utf-8") as f:
                f.write(line + "\n")
            self._sync()

    def _sync(self, log_changes: bool = True) -> None:
        new = 0
        for path in sorted(glob.glob(f"{glob.escape(self.state)}.rank*.jsonl")):
            with open(path, "rb") as f:
                f.seek(self._offsets.get(path, 0))
                chunk = f.read()
            end = chunk.rfind(b"\n") + 1            # another process may be halfway through a line
            self._offsets[path] = self._offsets.get(path, 0) + end
            for raw in chunk[:end].splitlines():
                g = json.loads(raw)
                if g["pair"] not in self.groups:
                    continue
                a, b = g["pair"].split("_")
                self.groups[g["pair"]].append((np.asarray(g["a"], float), np.asarray(g["b"], float)))
                self.dim_scores[a].extend(g["a"]); self.dim_scores[b].extend(g["b"])
                new += 1
        if not new:
            return
        self.seen += new
        self._recompute(log_changes)

    def _recompute(self, log_changes: bool) -> None:
        grid = np.linspace(0.0, 1.0, 101)
        for dim, q in self.static_ref.items():
            self.reference[dim] = np.quantile(np.concatenate([q, np.asarray(self.dim_scores[dim], float)]), grid)
        snapshot, changes = {}, []
        for pair, prior in self.static.items():
            a, b = pair.split("_")
            groups = self.groups[pair]
            info = {"groups": len(groups), "n": int(sum(len(g[0]) for g in groups))}
            st = {k: float(prior[k]) for k in _STATS}
            if groups:
                ua = np.interp(np.concatenate([g[0] for g in groups]), self.reference[a], grid)
                ub = np.interp(np.concatenate([g[1] for g in groups]), self.reference[b], grid)
                online = region_stats(ua, ub, self.thr)
                w = info["n"] / (info["n"] + self.prior_n)
                st = {k: (1 - w) * st[k] + w * online[k] for k in _STATS}
                within = [spearman(*g) for g in groups if np.std(g[0]) > 0 and np.std(g[1]) > 0]
                info.update({"pct_a": round(float(ua.mean()), 2), "pct_b": round(float(ub.mean()), 2),
                             "rho_within": round(float(np.mean(within)), 2) if within else None})
            rel, dom = label_from_stats(st, self.thr)
            label = (rel, [a, b][dom] if dom is not None else None)
            if label != self.labels[pair]:
                changes.append({"groups_seen": self.seen, "pair": pair, "from": list(self.labels[pair]), "to": list(label)})
                self.labels[pair] = label
            self.map[(a, b)], self.map[(b, a)] = (rel, dom), (rel, None if dom is None else 1 - dom)
            snapshot[pair] = {**info, **{k: round(v, 2) for k, v in st.items()}, "type": rel, "dominant": label[1],
                              "static_type": prior["type"], "static_dominant": prior.get("dominant")}
        if self.rank != 0:
            return
        out = {"calibration": "quantile-online", "thresholds": self.thr, "static": self.static_path, "groups_seen": self.seen,
               "prior_n": round(self.prior_n, 2),
               "reference": {dim: [round(float(x), 3) for x in q] for dim, q in sorted(self.reference.items())}, "pairs": snapshot}
        tmp = f"{self.state}.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        os.replace(tmp, f"{self.state}.json")
        if log_changes and changes:
            with open(f"{self.state}.changes.jsonl", "a", encoding="utf-8") as f:
                for c in changes:
                    f.write(json.dumps(c) + "\n")
