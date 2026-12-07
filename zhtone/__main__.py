import argparse
import json

from .model import DEFAULT_MODEL, Predictor
from .sarcasm import DOMAINS


def main():
    p = argparse.ArgumentParser(
        description="Score a Chinese reply in context, locally."
    )
    p.add_argument("reply")
    p.add_argument("--previous")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--profile",
        choices=["cautious", "balanced", "sensitive"],
        help="Override the domain default. Cautious is available for v0.2 social replies.",
    )
    p.add_argument(
        "--domain",
        choices=DOMAINS,
        help="Uses standalone for a phrase and social when --previous is supplied. Use dialogue for TV dialogue.",
    )
    p.add_argument(
        "--earlier",
        action="append",
        help="Dialogue only. Repeat for older turns, oldest first. Uses the last two.",
    )
    a = p.parse_args()
    try:
        result = Predictor(a.model).predict(
            a.reply, a.previous, a.profile, a.domain, a.earlier
        )
    except ValueError as e:
        p.error(str(e))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
