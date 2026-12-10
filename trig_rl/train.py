"""Flow-Factory training entry with the TRIG trainers registered (Flow-Factory resolves `train.trainer_type`
through its registries, so they must be filled before the config is parsed, in every process).

    python -m trig_rl.train launch <config.yaml>   # like ff-train: spawns `accelerate launch -m trig_rl.train`
    python -m trig_rl.train <config.yaml>          # one process (what each accelerate worker runs)
"""
import sys

import trig_rl.trainers.direct_align  # noqa: F401  (registers trig-direct-align)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "launch":
        from flow_factory.cli import _launch_module
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        _launch_module("trig_rl.train", "Training")
        return
    from flow_factory.train import main as ff_main
    ff_main()


if __name__ == "__main__":
    main()
