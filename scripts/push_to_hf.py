"""Publish the entire yanwai-v11 100% Commercial-Clean 5-tier model family + Static WASM Space + Official Collection to HuggingFace Hub."""

import argparse
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
BUNDLES = ROOT / "hf_bundles"

MODEL_ORDER_V11 = [
    "yanwai-v11-tiny",
    "yanwai-v11-mini",
    "yanwai-v11-lite",
    "yanwai-v11",
    "yanwai-v11-macbert-large",
]


def stage_static_space_v11(static_dir: Path):
    if static_dir.exists():
        shutil.rmtree(static_dir)
    shutil.copytree(ROOT / "hf" / "static_space", static_dir)
    shutil.copy2(ROOT / "onnx_v11" / "yanwai-v11-tiny" / "model.int8.onnx", static_dir / "model.int8.onnx")
    shutil.copy2(ROOT / "checkpoints" / "yanwai-v11-tiny" / "metadata.json", static_dir / "metadata.json")
    shutil.copy2(ROOT / "checkpoints" / "yanwai-v11-tiny" / "vocab.txt", static_dir / "vocab.txt")
    shutil.copy2(ROOT / "zhtone" / "cldr_emoji_zh.json", static_dir / "cldr_emoji_zh.json")
    mb = (static_dir / "model.int8.onnx").stat().st_size / (1024 * 1024)
    print(f"Staged Static Space -> {static_dir} (model.int8.onnx = {mb:.2f} MB)", flush=True)


def publish_v11_collection(api: HfApi, owner: str, space_name: str) -> str:
    title = "言外 Yanwai v11 — Commercial-Clean Chinese Pragmatics & Hostility Family"
    desc = (
        "Yanwai v11 (fv=12 IDS Glyph + Phonetic + FiLM, 100% Apache-2.0, ZERO CC BY-NC data) 5-tier neural "
        "Chinese pragmatics & hostility family. Start with ⭐ yanwai-v11-lite."
    )[:150]
    items = [
        (f"{owner}/yanwai-v11-lite", "model", "⭐ FLAGSHIP DEFAULT (12L Apache-2.0, 121M) — 100% commercial-clean, 31/31 probes, IM 8/8, COLD FPR 5.8% (Con 2.9%), SCCD 0.8368 (FPR 2.9%), 0-shot ToxiCloakCN 0.797 (Emoji +0.35pt), 125.5MB INT8."),
        (f"{owner}/{space_name}", "space", "🌐 LIVE 100% LOCAL BROWSER DEMO — Runs 16.09 MB yanwai-v11-tiny INT8 ONNX in WebAssembly (Apache-2.0, 0 bytes uploaded) + IDS Glyph/Split/Emoji Anti-Cloaking & Smartwatch Guardian."),
        (f"{owner}/yanwai-v11-tiny", "model", "⌚ ON-DEVICE SMARTWATCH EDGE (6L 3T-TAKD, 14.6M) — 16.09 MB INT8 ONNX (1.74–5.51 ms), IM 8/8, Suite H 22/22 TP (Ironic 0.990), SCCD FPR 2.0% (36× lower than LLM), COLD Con FPR 2.4%."),
        (f"{owner}/yanwai-v11-mini", "model", "📱 MOBILE & FAST CPU EDGE (4L 3T-TAKD, 59.2M) — Suite H 22/22 TP & ROC AUC 1.000 (14/14 Sarc), IM 8/8, SCCD 0.8119, dual INT8 ONNX (106.4MB zero-drop + 65.9MB compact)."),
        (f"{owner}/yanwai-v11", "model", "☁️ 24L CLOUD GPU FLAGSHIP (Born-Again 4-View Clean-KD, 350M) — 31/31 probes, IM 8/8, lowest COLD FPR 5.0% (Con 2.6%), #1 strict 0-shot ToxiCloakCN 0.8206, SCCD Sess F1 90.51%."),
        (f"{owner}/yanwai-v11-macbert-large", "model", "🎯 24L PRAGMATICS & ZERO-FP SPECIALIST (MacBERT-Large fv=12, 350M) — Suite H 0/22 FP & 1.000 AUC, IM 8/8, SCCD FPR 2.2%, COLD Con FPR 2.5% (os 0.8%), 0-shot Emoji +0.33pt."),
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

    for item_id, item_type, note in items:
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
        static_dir = BUNDLES / "yanwai-static-space-v11"
        stage_static_space_v11(static_dir)
        space_id = f"{owner}/{args.space_name}"
        t0 = time.time()
        print(f"\n=== Publishing FREE Static WASM Space: https://huggingface.co/spaces/{space_id} ===", flush=True)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(static_dir),
            commit_message="Upgrade Static Space to yanwai-v11-tiny (16.09 MB Apache-2.0 commercial-clean INT8 WASM, fv=12 IDS Glyph + Phonetic + FiLM)",
        )
        print(f"  [OK] Uploaded Static Space {space_id} in {time.time()-t0:.1f}s", flush=True)
        return

    if not args.skip_models:
        for name in MODEL_ORDER_V11:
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
                commit_message=f"Publish {name} (100% commercial-clean Apache-2.0, feature_version=12 IDS Glyph + Phonetic + FiLM + Confident COLD)",
            )
            print(f"  [OK] Uploaded {repo_id} in {time.time()-t0:.1f}s", flush=True)

    if not args.skip_space:
        static_dir = BUNDLES / "yanwai-static-space-v11"
        stage_static_space_v11(static_dir)
        space_id = f"{owner}/{args.space_name}"
        t0 = time.time()
        print(f"\n=== Updating Static WASM Space: https://huggingface.co/spaces/{space_id} ===", flush=True)
        api.create_repo(repo_id=space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=str(static_dir),
            commit_message="Upgrade Static Space to yanwai-v11-tiny (16.09 MB Apache-2.0 commercial-clean INT8 WASM, fv=12 IDS Glyph + Phonetic + FiLM)",
        )
        print(f"  [OK] Uploaded Static Space {space_id} in {time.time()-t0:.1f}s", flush=True)

    if not args.skip_collection:
        publish_v11_collection(api, owner, args.space_name)

    print("\n=== ALL YANWAI V11 HUGGINGFACE REPOS, SPACE & COLLECTION PUBLISHED ===", flush=True)


if __name__ == "__main__":
    main()
