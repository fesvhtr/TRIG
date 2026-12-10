"""CPU tests for the Direct-Align trainer's math and the differentiable reward plumbing (no model weights)."""
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from trig_rl.rewards.judge_grad import composite_on_white, patchify, resize  # noqa: E402
from trig_rl.rewards.relations import DTM, combine, combine_torch  # noqa: E402
from trig_rl.trainers.direct_align import direct_align_schedule, recover_clean, sd3_time_shift  # noqa: E402

DTM_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dtm.json")


def test_recover_clean_is_exact_for_the_true_velocity():
    torch.manual_seed(0)
    x0, eps = torch.randn(3, 64, 16), torch.randn(3, 64, 16)
    s, b = torch.tensor([0.9, 0.5, 0.3]), torch.tensor([0.7, 0.2, 0.25])
    x_s = (1 - s.view(-1, 1, 1)) * x0 + s.view(-1, 1, 1) * eps
    assert torch.allclose(recover_clean(x_s, eps - x0, eps, s, b), x0, atol=1e-5)
    # a velocity error moves x0_hat by (sigma_b - sigma_s) / (1 - sigma_b) times the error
    err = torch.randn_like(x0)
    got = recover_clean(x_s, eps - x0 + err, eps, s, b) - x0
    assert torch.allclose(got, ((b - s) / (1 - b)).view(-1, 1, 1) * err, atol=1e-5)


def test_schedule_matches_srpo():
    s, b, w = direct_align_schedule(2000, 0.9, 0.2, 100, 0.6, 3.0, random.Random(0))
    assert bool((s > b).all()) and float(s.max()) <= 0.9 + 1e-6 and float(b.min()) >= 0.2 - 1e-6
    grid = torch.linspace(0.9, 0.2, 100)
    assert float((s - b).max()) <= float(grid[0] - grid[41]) + 1e-6         # at most k0 = 41 grid points apart
    assert bool((w > 0).all()) and float(w.max()) <= 1.0
    assert abs(float(sd3_time_shift(3.0, torch.tensor(0.5))) - 0.75) < 1e-6


def test_combine_torch_matches_combine():
    rng = np.random.default_rng(0)
    for rel, dom in [("synergy", None), ("dispersion", None), ("undefined", None), ("bottleneck", None), ("tilt", 0), ("tilt", 1), ("tilt", None)]:
        for a, b in rng.random((20, 2)):
            ref = combine(a, b, rel, dom, floor=1 / 3)
            got = float(combine_torch(torch.tensor(a), torch.tensor(b), rel, dom, floor=1 / 3))
            assert abs(ref - got) < 1e-9, (rel, dom, a, b)


def test_percentile_torch_matches_numpy_and_has_gradient():
    dtm = DTM.load(DTM_PATH)
    for dim in dtm.reference:
        for x in np.linspace(-0.1, 1.1, 37):
            assert abs(dtm.percentile(dim, x) - float(dtm.percentile_torch(dim, torch.tensor(x, dtype=torch.float64)))) < 1e-9
    x = torch.tensor(0.6, requires_grad=True)
    dtm.percentile_torch("TA-C", x).backward()
    assert float(x.grad) > 0


def test_pixel_path_is_differentiable():
    from types import SimpleNamespace
    ip = SimpleNamespace(image_mean=[0.5] * 3, image_std=[0.5] * 3, patch_size=16, temporal_patch_size=2, merge_size=2)
    img = torch.rand(4, 128, 128, requires_grad=True)
    rgb = composite_on_white(img)
    assert torch.allclose(rgb[:, 0, 0], img[:3, 0, 0] * img[3, 0, 0] + 1 - img[3, 0, 0])
    pv = patchify(resize(rgb, 64), ip)
    assert pv.shape == ((64 // 16) ** 2, 3 * 2 * 16 * 16)
    pv.square().mean().backward()
    assert img.grad is not None and bool(torch.isfinite(img.grad).all()) and float(img.grad.abs().sum()) > 0


def test_split_reward_gradient_equals_full_gradient():
    """_reward_grad (one judge graph at a time + chain rule on the scores) == autograd of the whole loss."""
    from types import SimpleNamespace
    from trig_rl.trainers.direct_align import DirectAlignTrainer

    class FakeJudge:   # smooth, dimension-dependent, sigmoid-bounded score of the pixels
        def score(self, img, prompt, dim, hint=None, augment=False):
            k = {"TA-C": 1.0, "D-K": -2.0, "IQ-O": 0.5, "IQ-A": 1.5}[dim]
            return torch.sigmoid(k * (img[:3] - 0.5).mean() * 8 + 0.3 * img[3].mean())

    tr = object.__new__(DirectAlignTrainer)
    tr.judge, tr.dtm = FakeJudge(), DTM.load(DTM_PATH)
    metas = [{"pair": "TA-C_D-K", "prompt": "p", "relation": "bottleneck", "dominant": None, "subprompts": {}},
             {"pair": "IQ-O_IQ-A", "prompt": "q", "relation": "tilt", "dominant": 1, "subprompts": {}}]
    weight = torch.tensor([0.3, 0.8])
    for use_percentile in (True, False):
        tr.training_args = SimpleNamespace(use_percentile=use_percentile)
        torch.manual_seed(1)
        images = torch.rand(2, 4, 16, 16, requires_grad=True)
        reward, scores, g = tr._reward_grad(images, metas, weight)
        full = torch.stack([tr._combine(torch.stack([tr.judge.score(images[i], "", d) for d in m["pair"].split("_")]), m)
                            for i, m in enumerate(metas)])
        (ref,) = torch.autograd.grad(-(weight * full).mean(), images)
        assert torch.allclose(reward, full.detach(), atol=1e-6)
        assert torch.allclose(g, ref, atol=1e-7, rtol=1e-4) and float(g.abs().sum()) > 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
