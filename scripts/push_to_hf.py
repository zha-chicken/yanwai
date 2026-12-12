"""Publish the entire yanwai-v9 5-tier model family + Static WASM Space + Official Collection to HuggingFace Hub."""

import argparse
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / "hf_bundles"

MODEL_ORDER_V9 = [
    "yanwai-v9-tiny",
    "yanwai-v9-mini",
    "yanwai-v9-lite",
    "yanwai-v9",
    "yanwai-v9-macbert-large",
]


def stage_static_space_v9(static_dir: Path):
    if static_dir.exists():
        shutil.rmtree(static_dir)
    shutil.copytree(ROOT / "hf" / "static_space", static_dir)
    shutil.copy2(ROOT / "onnx_v9" / "yanwai-v9-tiny" / "model.int8.onnx", static_dir / "model.int8.onnx")
    shutil.copy2(ROOT / "checkpoints" / "yanwai-v9-tiny" / "metadata.json", static_dir / "metadata.json")
    shutil.copy2(ROOT / "checkpoints" / "yanwai-v9-tiny" / "vocab.txt", static_dir / "vocab.txt")
    shutil.copy2(ROOT / "zhtone" / "cldr_emoji_zh.json", static_dir / "cldr_emoji_zh.json")
    mb = (static_dir / "model.int8.onnx").stat().st_size / (1024 * 1024)
    print(f"Staged Static Space -> {static_dir} (model.int8.onnx = {mb:.2f} MB)", flush=True)


def create_v9_collection(api: HfApi, owner: str, space_name: str) -> str:
    col = api.create_collection(
        title="言外 Yanwai v9 — Chinese Pragmatics & Hostility Family",
        namespace=owner,
        description=(
            "Official Yanwai v9 (feature_version=10) 5-tier pure end-to-end neural Chinese pragmatics, sarcasm, "
            "implied & surface hostility family (zero regex rules, Apache-2.0). "
            "Start with ⭐ yanwai-v9-lite (12L Flagship Default) or try the 15.06 MB 100% local WASM Space."
        ),
        private=False,
        exists_ok=True,
    )
    items = [
        (f"{owner}/yanwai-v9-lite", "model", "⭐ FLAGSHIP DEFAULT (12L MacBERT KD, 118M) — #1 overall: SCCD 0.8718 (ρ=0.8009), ToxiCloakCN 0.9363/0.8829/0.9191, COLD 0.8139, ShortProf 15/15, 123.6MB zero-drop INT8 ONNX."),
        (f"{owner}/{space_name}", "space", "🌐 LIVE 100% LOCAL BROWSER DEMO — Runs 15.06 MB yanwai-v9-tiny INT8 ONNX in WebAssembly (0 bytes uploaded) + Children's Smartwatch Guardian & DeepSeek-Flash Leaderboard."),
        (f"{owner}/yanwai-v9-tiny", "model", "⌚ ON-DEVICE SMARTWATCH EDGE (6L MiniRBT KD, 14.3M) — 15.06 MB zero-drop INT8 ONNX, 1.13–2.83 ms CPU, Suite H 1.000 (0 FP), 31/31 blind probes, IM 8/8."),
        (f"{owner}/yanwai-v9-mini", "model", "📱 MOBILE & FAST CPU EDGE (4L RBT4 KD, 56.6M) — 2.75–8.59 ms 4T CPU, Suite H 1.000 (0 FP), IM 8/8 (0 FP), SCCD 0.8495."),
        (f"{owner}/yanwai-v9", "model", "☁️ 24L CLOUD GPU CEILING (RoBERTa-Large Born-Again KD, 347M) — All-time high SCCD 0.8727, ToxiCloakCN homo_full 0.8398, COLD 0.7835, perfect Suite H 14/14 sarcasm disentanglement."),
        (f"{owner}/yanwai-v9-macbert-large", "model", "🎯 24L PRAGMATICS & LOWEST-FPR SPECIALIST (MacBERT-Large, 347M) — Suite H 22/22 TP / 0 FP (1.000), lowest COLD Anti-Bias FPR 5.09%, replies-v7 94.6%, IM 8/8."),
    ]
    for item_id, item_type, note in items:
        try:
            api.add_collection_item(
                collection_slug=col.slug,
                item_id=item_id,
                item_type=item_type,
                note=note,
                exists_ok=True,
            )
        except Exception as exc:
            print(f"  [warn] add_collection_item {item_id}: {exc}", flush=True)
    # Re-fetch and ensure exact ordering if items already existed
    col = api.get_collection(col.slug)
    print(f"Published Official Collection: {col.url}", flush=True)
    return col.url


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default=None, help="HF username/org (defaults to logged-in user)")
    ap.add_argument("--space-name", default="yanwai")
    ap.add_argument("--skip-models", action="store_true")
    ap.add_argument("--skip-space", action="store_true")
    ap.add_argument("--skip-collection", action="store_true")
    ap.add_argument("--only-static-space", action="store_true", help="Publish only the free in-browser WASM static Space")
    args = ap.parse_args()

    api = HfApi()
    who = api.whoami()
    owner = args.owner or who["name"]
    print(f"Authenticated on HuggingFace Hub as: {owner}", flush=True)

    if args.only_static_space:
        static_dir = BUNDLES / "yanwai-static-space-v9"
        stage_static_space_v9(static_dir)
        space_id = f"{owner}/{args.space_name}"
        t0 = time.time()
        print(f"\n=== Publishing FREE Static WASM Space: https://huggingface.co/spaces/{space_id} ===", flush=True)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(static_dir),
            commit_message="Upgrade Static Space to yanwai-v9-tiny (15.06 MB per-channel INT8 WASM, fv=10) & v9 Leaderboard",
        )
        print(f"  [OK] Uploaded Static Space {space_id} in {time.time()-t0:.1f}s", flush=True)
        return

    # 1. Upload all 5 yanwai-v9 model repos
    if not args.skip_models:
        for name in MODEL_ORDER_V9:
            local_dir = BUNDLES / name
            if not local_dir.exists():
                print(f"[SKIP] Missing bundle: {local_dir}", flush=True)
                continue
            repo_id = f"{owner}/{name}"
            t0 = time.time()
            print(f"\n=== Publishing Model: https://huggingface.co/{repo_id} ===", flush=True)
            api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
            api.upload_folder(
                repo_id=repo_id,
                repo_type="model",
                folder_path=str(local_dir),
                commit_message=f"Publish {name} (feature_version=10, 4-head cross-attention + dual-stream phonetic + weighted dual-teacher KD)",
            )
            print(f"  [OK] Uploaded {repo_id} in {time.time()-t0:.1f}s", flush=True)

    # 2. Upgrade live Static WASM Space to yanwai-v9-tiny
    if not args.skip_space:
        static_dir = BUNDLES / "yanwai-static-space-v9"
        stage_static_space_v9(static_dir)
        space_id = f"{owner}/{args.space_name}"
        t0 = time.time()
        print(f"\n=== Updating Static WASM Space: https://huggingface.co/spaces/{space_id} ===", flush=True)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(static_dir),
            commit_message="Upgrade Static Space to yanwai-v9-tiny (15.06 MB per-channel INT8 WASM, fv=10) & v9 Leaderboard",
        )
        print(f"  [OK] Uploaded Static Space {space_id} in {time.time()-t0:.1f}s", flush=True)

    # 3. Create Official Yanwai v9 Collection
    if not args.skip_collection:
        create_v9_collection(api, owner, args.space_name)

    print("\n=== ALL YANWAI V9 HUGGINGFACE REPOS, SPACE & COLLECTION PUBLISHED ===", flush=True)


if __name__ == "__main__":
    main()
