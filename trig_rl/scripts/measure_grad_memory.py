"""Peak host memory of the two non-policy pieces of a Direct-Align step, measured on CPU (activation memory
on GPU is about the same in bf16): (1) Qwen-Image-2.1 VAE decode of a 1024 px latent with gradient + backward,
(2) the differentiable judge on one image and one dimension, forward + backward to the pixels.

    python trig_rl/scripts/measure_grad_memory.py vae|judge
"""
import os
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def vae():
    from diffusers import AutoencoderKLQwenImage21
    v = AutoencoderKLQwenImage21.from_pretrained("Qwen/Qwen-Image-2.1", subfolder="vae", torch_dtype=torch.bfloat16).eval()
    v.requires_grad_(False)
    print(f"[vae] loaded, peak rss {rss_gb():.2f} GB, latent channels {v.config.z_dim}", flush=True)
    z = torch.randn(1, v.config.z_dim, 1, 64, 64, dtype=torch.bfloat16, requires_grad=True)
    base = rss_gb()
    t0 = time.time()
    out = v.decode(z, return_dict=False)[0]
    print(f"[vae] decode out {tuple(out.shape)} in {time.time() - t0:.2f}s, peak rss {rss_gb():.2f} GB (+{rss_gb() - base:.2f})", flush=True)
    t0 = time.time()
    out.float().mean().backward()
    print(f"[vae] backward in {time.time() - t0:.2f}s, peak rss {rss_gb():.2f} GB (+{rss_gb() - base:.2f}), grad finite {bool(torch.isfinite(z.grad).all())}", flush=True)


def judge():
    sys.modules["fla"] = None   # FLA's Triton kernels have no CPU backend; transformers falls back to torch
    from trig_rl.rewards.judge_grad import DifferentiableJudge
    j = DifferentiableJudge(device="cpu", aug_sides=(416, 448, 480), aug_crop_min=0.94)
    print(f"[judge] loaded, peak rss {rss_gb():.2f} GB", flush=True)
    img = torch.rand(4, 1024, 1024, requires_grad=True)
    base = rss_gb()
    t0 = time.time()
    s = j.score(img, "A red cube on top of a blue sphere, oil painting.", "TA-R", "The cube rests on the sphere.", augment=True)
    s.backward()
    print(f"[judge] score {float(s):.2f}, fwd+bwd {time.time() - t0:.2f}s, peak rss {rss_gb():.2f} GB (+{rss_gb() - base:.2f}), "
          f"grad finite {bool(torch.isfinite(img.grad).all())}, |grad| mean {float(img.grad.abs().mean()):.2e}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    {"vae": vae, "judge": judge}[sys.argv[1]]()
