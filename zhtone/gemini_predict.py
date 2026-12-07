"""CLI for GeminiToneNet checkpoints."""

import argparse
import json
from pathlib import Path

from .gemini_model import GeminiPredictor

DEFAULT_MODEL = str(Path(__file__).resolve().parents[1] / "checkpoints" / "yanwai-v5-pre")


def main():
    p = argparse.ArgumentParser(
        description="Predict Chinese emotions, sarcasm, implied hostility, and surface hostility."
    )
    p.add_argument("reply", nargs="?", default=None, help="Target Chinese reply, standalone post, or event utterance")
    p.add_argument("--previous", default=None, help="Preceding message or topic title")
    p.add_argument("--context", default=None, help="Narrative background/situation for event mode (auto-selects --domain event)")
    p.add_argument("--event", default=None, help="Target spoken utterance or behavioral event for event mode")
    p.add_argument("--earlier", nargs="*", default=None, help="Optional earlier dialogue turns")
    p.add_argument("--domain", choices=["standalone", "social", "dialogue", "weibo-irony", "event"], default=None)
    p.add_argument("--profile", choices=["conservative", "balanced", "sensitive"], default=None)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    reply = a.event if a.event is not None else a.reply
    if not reply:
        p.error("Provide a positional `reply` or `--event` text.")
    previous = a.context if a.context is not None else a.previous
    domain = a.domain or ("event" if (a.event is not None or a.context is not None) else None)
    pred = GeminiPredictor(a.model, device=a.device)
    res = pred.predict(
        reply,
        previous=previous,
        profile=a.profile,
        domain=domain,
        earlier=a.earlier,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
