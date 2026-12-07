"""Score one natural Chinese reply with an experimental social-only encoder."""

import argparse
import json
from pathlib import Path

import torch

from .encoder_trial import MODES, OUT, SEEDS, TARGETS, infer, pairs
from .encoder_trial_evaluate import load_trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reply")
    p.add_argument("--previous", required=True, help="Topic title or preceding post")
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--budget", choices=TARGETS, default="3pct")
    p.add_argument("--policy", choices=("guarded", "nominal"), default="guarded")
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    p.add_argument("--run", type=Path, default=OUT)
    a = p.parse_args()
    if not a.reply.strip() or not a.previous.strip():
        p.error("Need nonempty topic and reply")
    torch.set_num_threads(4)
    ref, net, info = load_trial(a.run / f"{a.mode}-{a.seed}")
    score = infer(net, pairs(ref, [(0, a.previous, a.reply, 0)]), "cpu")[0]
    cut = info["thresholds"][a.budget]
    if a.policy == "nominal":
        policy = json.loads((a.run / "policies.json").read_text())[f"{a.mode}-{a.seed}"]
        if policy["checkpoint_sha256"] != info["sha256"]:
            raise ValueError("Wrong policy for checkpoint")
        cut = policy["thresholds"][a.budget]
    print(
        json.dumps(
            {
                "mode": a.mode,
                "seed": a.seed,
                "policy": a.policy,
                "calibration_target": a.budget,
                "sarcasm_logit": float(score),
                "logit_threshold": cut,
                "sarcasm_flag": bool(score >= cut),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
