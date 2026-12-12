"""Publish the entire yanwai-v10 5-tier model family + Static WASM Space + Official Collection to HuggingFace Hub."""

import argparse
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / "hf_bundles"

MODEL_ORDER_V10 = [
    "yanwai-v10-tiny",
    "yanwai-v10-mini",
    "yanwai-v10-lite",
    "yanwai-v10",
    "yanwai-v10-macbert-large",
]

EXISTING_COLLECTION_SLUG = "zha-chicken/yanwai-v9-chinese-pragmatics-and-hostility-family-6b1cd39be518af92e6453b80"


def stage_static_space_v10(static_dir: Path):
    if static_dir.exists():
        shutil.rmtree(static_dir)
    shutil.copytree(ROOT / "hf" / "static_space", static_dir)
    shutil.copy2(ROOT / "onnx_v10" / "yanwai-v10-tiny" / "model.int8.onnx", static_dir / "model.int8.onnx")
    shutil.copy2(ROOT / "checkpoints" / "yanwai-v10-tiny" / "metadata.json", static_dir / "metadata.json")
    shutil.copy2(ROOT / "checkpoints" / "yanwai-v10-tiny" / "vocab.txt", static_dir / "vocab.txt")
    shutil.copy2(ROOT / "zhtone" / "cldr_emoji_zh.json", static_dir / "cldr_emoji_zh.json")
    mb = (static_dir / "model.int8.onnx").stat().st_size / (1024 * 1024)
    print(f"Staged Static Space -> {static_dir} (model.int8.onnx = {mb:.2f} MB)", flush=True)


def publish_v10_collection(api: HfApi, owner: str, space_name: str) -> str:
    title = "言外 Yanwai v10 — Chinese Pragmatics & Hostility Family"
    desc = (
        "Yanwai v10 (fv=11 Context-Gated FiLM + 3-Teacher TAKD) 5-tier pure neural Chinese pragmatics & hostility "
        "family (zero regex, Apache-2.0). Start with ⭐ yanwai-v10-lite."
    )[:150]
    items = [
        (f"{owner}/yanwai-v10-lite", "model", "⭐ FLAGSHIP DEFAULT (12L Super-TAKD, 119M) — Beats DeepSeek-Flash on all 4 ToxiCloakCN (95.1/88.8/83.5/93.5%), SCCD 9.4× lower FPR (2.7%), COLD lowest FPR 4.63%, IM 8/8, ShortProf 15/15, 124MB INT8 ONNX."),
        (f"{owner}/{space_name}", "space", "🌐 LIVE 100% LOCAL BROWSER DEMO — Runs 15.33 MB yanwai-v10-tiny INT8 ONNX in WebAssembly (0 bytes uploaded) + Children's Smartwatch Guardian & DeepSeek-Flash Leaderboard."),
        (f"{owner}/yanwai-v10-tiny", "model", "⌚ ON-DEVICE SMARTWATCH EDGE (6L 3-Teacher TAKD, 14.6M) — 15.33 MB INT8 ONNX (1.4–4.9 ms), beats DeepSeek-Flash on ToxiCloakCN clean & full-homo (80.1%), Suite H 0.996 (0 FP), ShortProf 15/15, IM 8/8."),
        (f"{owner}/yanwai-v10-mini", "model", "📱 MOBILE & FAST CPU EDGE (4L 3-Teacher TAKD, 57.1M) — First 4L breaking SCCD 0.85 (0.8517, impl 0.7549), beats DeepSeek-Flash on all 4 ToxiCloakCN, IM 8/8, 105MB zero-drop INT8."),
        (f"{owner}/yanwai-v10", "model", "☁️ 24L CLOUD GPU FLAGSHIP (Born-Again Clean-View KD, 348M) — 31/31 (100%) blind probes, IM 8/8 (0 FP), Suite H 0.998 (0 FP), ToxiCloakCN 0.9356/0.8823/0.8381, COLD FPR 4.94%."),
        (f"{owner}/yanwai-v10-macbert-large", "model", "🎯 24L PRAGMATICS & COLD CHAMPION (MacBERT-Large FiLM, 348M) — All-time highest COLD test surf AUC 0.8223, Suite H 22/22 TP (0.996, 14/14 Sarc), IM 8/8 (0 FP), replies-v7 93.2%."),
    ]
    try:
        col = api.create_collection(
            title=title,
            namespace=owner,
            description=desc,
            private=False,
            exists_ok=True,
        )
        slug = col.slug
    except Exception as exc:
        print(f"  [info] create_collection hit limit ({exc}); upgrading existing official collection...", flush=True)
        # Upgrade existing official collection in-place cleanly
        existing = None
        for c in api.list_collections(owner=owner):
            if "yanwai" in c.slug.lower():
                existing = c
                break
        if existing is None:
            raise
        slug = existing.slug
        api.update_collection_metadata(collection_slug=slug, title=title, description=desc, private=False)
        cur = api.get_collection(slug)
        for it in cur.items:
            if it.item_id not in {x[0] for x in items}:
                api.delete_collection_item(collection_slug=slug, item_object_id=it.item_object_id)

    for idx, (item_id, item_type, note) in enumerate(items):
        try:
            api.add_collection_item(
                collection_slug=slug,
                item_id=item_id,
                item_type=item_type,
                note=note,
                exists_ok=True,
            )
        except Exception as exc:
            print(f"  [warn] add_collection_item {item_id}: {exc}", flush=True)
    # Enforce exact display order (yanwai-v10-lite #1 Flagship, Space #2, tiny #3, mini #4, v10 #5, macbert-large #6)
    col = api.get_collection(slug)
    id_to_obj = {it.item_id: it.item_object_id for it in col.items}
    for pos, (item_id, _, note) in enumerate(items):
        oid = id_to_obj.get(item_id)
        if oid:
            try:
                api.update_collection_item(collection_slug=slug, item_object_id=oid, position=pos, note=note)
            except Exception as exc:
                print(f"  [warn] update_collection_item {item_id}: {exc}", flush=True)
    col = api.get_collection(slug)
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
        static_dir = BUNDLES / "yanwai-static-space-v10"
        stage_static_space_v10(static_dir)
        space_id = f"{owner}/{args.space_name}"
        t0 = time.time()
        print(f"\n=== Publishing FREE Static WASM Space: https://huggingface.co/spaces/{space_id} ===", flush=True)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(static_dir),
            commit_message="Upgrade Static Space to yanwai-v10-tiny (15.33 MB per-channel INT8 WASM, fv=11 FiLM + 3T-TAKD) & v10 Leaderboard",
        )
        print(f"  [OK] Uploaded Static Space {space_id} in {time.time()-t0:.1f}s", flush=True)
        return

    # 1. Upload all 5 yanwai-v10 model repos
    if not args.skip_models:
        for name in MODEL_ORDER_V10:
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
                commit_message=f"Publish {name} (feature_version=11, Context-Gated FiLM + Clean-to-Cloaked Cross-View KD + 3-Teacher Super-TAKD)",
            )
            print(f"  [OK] Uploaded {repo_id} in {time.time()-t0:.1f}s", flush=True)

    # 2. Upgrade live Static WASM Space to yanwai-v10-tiny
    if not args.skip_space:
        static_dir = BUNDLES / "yanwai-static-space-v10"
        stage_static_space_v10(static_dir)
        space_id = f"{owner}/{args.space_name}"
        t0 = time.time()
        print(f"\n=== Updating Static WASM Space: https://huggingface.co/spaces/{space_id} ===", flush=True)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(static_dir),
            commit_message="Upgrade Static Space to yanwai-v10-tiny (15.33 MB per-channel INT8 WASM, fv=11 FiLM + 3T-TAKD) & v10 Leaderboard",
        )
        print(f"  [OK] Uploaded Static Space {space_id} in {time.time()-t0:.1f}s", flush=True)

    # 3. Create / upgrade Official Yanwai v10 Collection
    if not args.skip_collection:
        publish_v10_collection(api, owner, args.space_name)

    print("\n=== ALL YANWAI V10 HUGGINGFACE REPOS, SPACE & COLLECTION PUBLISHED ===", flush=True)


if __name__ == "__main__":
    main()
