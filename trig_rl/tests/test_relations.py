"""Offline tests for the relation registry, Pareto ranking and the judge module."""
import base64
import io
import json
import math
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from rewards.relations import DTM, combine, dominates, pareto_fronts, pareto_rewards, prefers  # noqa: E402
from trig.judge import DIMS, _CRITERIA, JudgeClient, build_messages, logprobs_to_score, make_judge, token_to_rating_word  # noqa: E402


def test_scalars():
    assert combine(0.9, 0.3, "synergy") == 0.6 and combine(0.9, 0.3, "undefined") == 0.6
    assert combine(0.9, 0.3, "bottleneck") == 0.7 * 0.3 + 0.3 * 0.6
    assert abs(combine(0.9, 0.3, "tilt", 0) - (0.7 * 0.3 + 0.3 * 0.9)) < 1e-9
    assert combine(0.4, 0.3, "tilt", 0) < combine(0.9, 0.3, "tilt", 0)   # dominant under the floor is penalised
    assert combine(0.9, 0.3, "tilt", None) == 0.6                          # no dominant known -> mean
    assert abs(combine(0.4, 0.3, "tilt", 0, floor=1 / 3) - (0.7 * 0.3 + 0.3 * 0.4)) < 1e-9   # calibrated floor not hit


def test_calibrated_dtm():
    from trig.evaluation.relation_rules import classify_pair_calibrated, reference_quantiles, to_percentile
    rng = np.random.default_rng(0)
    x, y = rng.random(2000), rng.random(2000)
    assert classify_pair_calibrated(x, y)[0] == "dispersion"
    assert classify_pair_calibrated(x, np.clip(x + 0.02 * rng.standard_normal(2000), 0, 1))[0] == "synergy"
    assert classify_pair_calibrated(x * 0.5, y * 0.5)[0] == "bottleneck"       # both below their usual level
    a = np.r_[rng.uniform(0.7, 1, 600), rng.random(1400)]; b = np.r_[rng.uniform(0, 0.3, 600), rng.random(1400)]
    assert classify_pair_calibrated(a, b)[:2] == ("tilt", 0) and classify_pair_calibrated(b, a)[:2] == ("tilt", 1)
    # a strict judge (all scores low) keeps its relations once scores are percentiles of the dimension
    low = 0.4 * x
    u = to_percentile(low, reference_quantiles(low))
    assert abs(u.mean() - 0.5) < 0.02 and classify_pair_calibrated(u, u)[0] == "synergy"
    d = DTM({"A_B": {"type": "tilt", "dominant": "A"}}, {"A": reference_quantiles(low), "B": reference_quantiles(y)}, q_low=1 / 3)
    assert abs(d.percentile("A", 0.2) - 0.5) < 0.02 and abs(d.percentile("B", 0.2) - 0.2) < 0.02


def test_pairing():
    eps = 0.05
    assert dominates([0.8, 0.6], [0.7, 0.6], eps) and not dominates([0.8, 0.5], [0.7, 0.6], eps)
    assert prefers([0.8, 0.6], [0.7, 0.6], "undefined", None, eps)
    assert not prefers([0.8, 0.5], [0.7, 0.6], "undefined", None, eps)      # trades one dim for another
    assert prefers([0.8, 0.5], [0.7, 0.5], "synergy", None, eps)
    assert prefers([0.9, 0.6], [0.9, 0.4], "bottleneck", None, eps) and not prefers([0.9, 0.6], [0.7, 0.6], "bottleneck", None, eps)
    assert prefers([0.9, 0.6], [0.9, 0.4], "tilt", 0, eps) and not prefers([0.95, 0.4], [0.9, 0.4], "tilt", 0, eps)
    assert prefers([0.9, 0.6], [0.9, 0.4], "dispersion", None, eps) and not prefers([0.9, 0.48], [0.9, 0.4], "dispersion", None, eps)


def test_pareto():
    pts = np.array([[0.9, 0.9], [0.9, 0.2], [0.2, 0.9], [0.5, 0.5], [0.1, 0.1]])
    assert pareto_fronts(pts) == [0, 1, 1, 1, 2]
    r = pareto_rewards(pts, pts.min(1), 0.7)
    assert r[0] > max(r[1:]) and r[4] < min(r[:4]) and r[3] > r[1] and r[3] > r[2]


def test_dtm_and_judge():
    d = DTM({"IQ-R_TA-S": {"type": "tilt", "dominant": "TA-S"}})
    assert d.relation("IQ-R", "TA-S") == ("tilt", 1) and d.relation("TA-S", "IQ-R") == ("tilt", 0)
    assert d.relation("D-K", "TA-C", default="undefined") == ("undefined", None)
    class T:
        def __init__(s, t, lp): s.token, s.logprob = t, lp
    assert token_to_rating_word("Ter") == "terrible" and token_to_rating_word("<think>") is None
    assert abs(logprobs_to_score([T("Good", math.log(.6)), T("Excellent", math.log(.4))])[0] - 0.85) < 1e-9
    assert "Knowledge" in build_messages("v0", "D-K", "p", "u")[0]["content"]
    assert "p" in build_messages("v0", "IQ-A", "p", "u")[1]["content"][0]["text"]


def _fake_server(handler):
    """A local stand-in for the judge server; returns the server and its base URL."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code, out = handler(self.path, body)
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

        def log_message(self, *a):
            pass
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_criteria_messages():
    assert tuple(_CRITERIA) == DIMS and isinstance(make_judge("criteria", "http://x/v1/"), JudgeClient)
    seen = []

    def ok(path, body):
        seen.append(body)
        top = [{"token": "good", "logprob": math.log(.5), "bytes": None}, {"token": "excellent", "logprob": math.log(.5), "bytes": None}]
        return 200, {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "good"},
                     "logprobs": {"content": [{"token": "good", "logprob": math.log(.5), "bytes": None, "top_logprobs": top}]}}]}
    srv, url = _fake_server(ok)
    judge = make_judge("criteria", url + "/v1/", "m", "EMPTY")
    assert abs(judge.score([(Image.new("RGB", (8, 8)), "a cat", "TA-R")])[0] - .875) < 1e-6
    system, user = seen[0]["messages"]
    assert "excellent - nothing to fault" in system["content"] and "Relation alignment" in system["content"]
    assert "a cat" in user["content"][1]["text"]                                   # the judge sees the prompt
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    srv.shutdown()


def test_judge_failure_is_loud():
    srv, url = _fake_server(lambda path, body: (500, {}))
    judge = JudgeClient(url + "/v1/", "m", "EMPTY", protocol="criteria", max_retries=1)
    try:
        judge.score([(Image.new("RGB", (8, 8)), "p", "IQ-A")])
    except RuntimeError:
        pass
    else:
        raise AssertionError("a dead judge must raise, not score 0")
    srv.shutdown()


def test_criteria_hint():
    plain = build_messages("criteria", "TA-R", "a cat on a mat", "u")
    hinted = build_messages("criteria", "TA-R", "a cat on a mat", "u", hint="the cat sits on the mat")
    assert plain[0] == hinted[0]                                   # system text unchanged: prefix cache holds
    assert hinted[1]["content"][1]["text"].endswith("asks for: the cat sits on the mat")
    assert "asks for" not in plain[1]["content"][1]["text"]
    for dim in DIMS:
        assert len(build_messages("criteria", dim, "p", "u")[0]["content"].split()) <= 170


def test_reward_passes_subprompts():
    from rewards.trig_judge import _TRIGBase
    seen = []

    class FakeJudge:
        def score(self, items):
            seen.extend(items)
            return [0.5] * len(items)
    obj = _TRIGBase.__new__(_TRIGBase)
    obj.judge = FakeJudge()
    md = json.dumps({"pair": "TA-C_D-K", "relation": "bottleneck", "dominant": None,
                     "subprompts": json.dumps({"TA-C": "three stages shown", "D-K": "Krebs cycle in the matrix"})})
    old = json.dumps({"pair": "IQ-R_TA-C", "relation": "dispersion", "dominant": None})
    img = Image.new("RGB", (8, 8))
    metas, scores, scalars = obj._score(["p1", "p2"], [img, img], [md, old])
    assert [x[2:] for x in seen] == [("TA-C", "three stages shown"), ("D-K", "Krebs cycle in the matrix"), ("IQ-R", None), ("TA-C", None)]
    assert scores.shape == (2, 2) and len(scalars) == 2
    # with a calibrated DTM the scalar is on percentiles: raw 0.5 is high for D-K, low for TA-C
    obj.dtm = DTM.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dtm.json"))
    cal = obj._score(["p1"], [img], [md])[2][0]
    lo, hi = sorted((obj.dtm.percentile("TA-C", 0.5), obj.dtm.percentile("D-K", 0.5)))
    assert hi - lo > 0.3 and abs(cal - (0.7 * lo + 0.3 * (lo + hi) / 2)) < 1e-9
    # online: the reward feeds each prompt's images as one group
    import tempfile
    from rewards.online_dtm import OnlineDTM
    obj.dtm = OnlineDTM(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dtm.json"),
                        os.path.join(tempfile.mkdtemp(), "online_dtm"))
    metas = obj._score(["p1", "p1", "p2"], [img] * 3, [md, md, old])[0]
    assert obj.dtm.seen == 2 and [len(g[0][0]) for g in (obj.dtm.groups["TA-C_D-K"], obj.dtm.groups["IQ-R_TA-C"])] == [2, 1]
    assert metas[0][1] == "bottleneck"


def test_online_dtm(tmp_path=None):
    import tempfile
    from rewards.online_dtm import OnlineDTM
    rng = np.random.default_rng(0)
    static = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dtm.json")
    state = os.path.join(tmp_path or tempfile.mkdtemp(), "online_dtm")
    d = OnlineDTM(static, state, rank=0, window_groups=32, prior_n=64)
    assert d.relation("IQ-A", "D-K") == ("dispersion", None) and d.seen == 0   # starts as the static DTM
    ref0 = d.percentile("D-K", 0.5)
    ref = DTM.load(static).reference
    draw = lambda dim: np.interp(rng.random(8), np.linspace(0, 1, 101), ref[dim])   # that dimension's usual scores
    for _ in range(20):
        # IQ-A always high while D-K is low in this pair -> tilt towards IQ-A; the other pairs of the
        # two dimensions keep their usual scores, as in training where every pair feeds the tables
        d.update("D-K", "IQ-A", np.c_[ref["D-K"][5] + 0.01 * rng.random(8), ref["IQ-A"][95] + 0.01 * rng.random(8)])
        for _ in range(4):
            d.update("IQ-A", "TA-C", np.c_[draw("IQ-A"), draw("TA-C")])
            d.update("IQ-O", "D-K", np.c_[draw("IQ-O"), draw("D-K")])
    assert d.relation("IQ-A", "D-K") == ("tilt", 0) and d.relation("D-K", "IQ-A") == ("tilt", 1)
    assert d.percentile("D-K", 0.5) > ref0                  # the D-K table moved towards the low rollout scores
    snap = json.load(open(state + ".json"))
    assert snap["groups_seen"] == 180 and snap["pairs"]["IQ-A_D-K"]["n"] == 160 and snap["pairs"]["IQ-A_D-K"]["static_type"] == "dispersion"
    changes = [json.loads(l) for l in open(state + ".changes.jsonl")]
    assert any(c["pair"] == "IQ-A_D-K" and c["to"] == ["tilt", "IQ-A"] for c in changes)
    # another process / a resumed run reads the same state
    other = OnlineDTM(static, state, rank=1)
    assert other.seen == 180 and other.relation("IQ-A", "D-K") == ("tilt", 0)
    other.update("IQ-A", "D-K", np.full((8, 2), 0.5))
    d.update("TA-C", "TA-R", np.full((8, 2), 0.5))
    assert d.seen == 182 and len(d.groups["IQ-A_D-K"]) == 21

def test_grpo_config_uses_qwen_judge():
    import yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "grpo_qwen_image_21_trig.yaml")))
    for r in cfg["rewards"] + cfg["eval_rewards"]:
        assert r["protocol"] == "criteria" and r["max_side"] == 448, r


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
