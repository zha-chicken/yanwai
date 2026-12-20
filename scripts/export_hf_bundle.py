"""Export a Yanwai checkpoint into a self-contained HuggingFace Hub repository folder.

Enables one-line loading via `AutoModel.from_pretrained("<repo>", trust_remote_code=True)`
with zero dependency on the training repository.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def export_hf_bundle(src_dir: Path, out_dir: Path, verify: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src_dir / "metadata.json").read_text(encoding="utf-8"))
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))

    # Merge YanwaiConfig fields & HuggingFace AutoModel auto_map into config.json
    cfg["model_type"] = "yanwai"
    cfg["architectures"] = ["YanwaiForPragmatics"]
    cfg["auto_map"] = {
        "AutoConfig": "configuration_yanwai.YanwaiConfig",
        "AutoModel": "modeling_yanwai.YanwaiForPragmatics",
    }
    for k in (
        "head_dim",
        "feature_version",
        "max_length",
        "cldr_emoji",
        "use_v13_glyph",
        "use_v13_ascii",
        "use_v13_dyn_gate",
        "use_v13_sym_xattn",
        "use_v13_hint",
        "py_d_model",
        "labels",
        "calibration",
        "thresholds",
        "default_profiles",
        "default_hostility_profiles",
        "default_surface_profiles",
    ):
        if k in meta:
            cfg[k] = meta[k]
    cfg["head_dropout"] = 0.0

    # Copy weights, stripping training-only `hint_proj.*` so HF bundles carry 0 dead weights
    src_weights = src_dir / "model.safetensors"
    dst_weights = out_dir / "model.safetensors"
    stripped_hint = False
    try:
        from safetensors import safe_open
        from safetensors.torch import save_file

        with safe_open(str(src_weights), framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
            hint_keys = [k for k in all_keys if k.startswith("hint_proj.")]
            if hint_keys:
                clean_sd = {k: f.get_tensor(k).contiguous() for k in all_keys if not k.startswith("hint_proj.")}
                st_meta = f.metadata()
                save_file(clean_sd, str(dst_weights), metadata=st_meta if st_meta else None)
                cfg["use_v13_hint"] = False
                stripped_hint = True
    except Exception:
        stripped_hint = False
    if not stripped_hint:
        shutil.copy2(src_weights, dst_weights)

    (out_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Copy tokenizer files (preserving 4.x/5.x compatibility), HF Python modules, CLDR emoji map
    for fname in ("vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        fp = src_dir / fname
        if fp.exists():
            shutil.copy2(fp, out_dir / fname)

    shutil.copy2(ROOT / "hf" / "configuration_yanwai.py", out_dir / "configuration_yanwai.py")
    shutil.copy2(ROOT / "hf" / "modeling_yanwai.py", out_dir / "modeling_yanwai.py")
    shutil.copy2(ROOT / "zhtone" / "cldr_emoji_zh.json", out_dir / "cldr_emoji_zh.json")
    print(f"Exported HuggingFace bundle: {src_dir} -> {out_dir}")

    if verify:
        from transformers import AutoModel, AutoTokenizer
        from zhtone.gemini_model import GeminiPredictor

        ref = GeminiPredictor(str(src_dir), device="cpu")
        hf_tok = AutoTokenizer.from_pretrained(str(out_dir))
        hf_model = AutoModel.from_pretrained(str(out_dir), trust_remote_code=True)
        hf_model.eval()
        probes = [
            ("standalone", "", "我操你妈"),
            ("event", "你第一次独立主持项目复盘，资深同事当着全组说", "你可真是个人才，这种方案也就你想得出来。"),
            ("social", "网友分享自己坚持早睡早起一个月皮肤变好", "美颜滤镜开到十级还出来吹早睡功效呢。"),
        ]
        max_diff = 0.0
        for dom, ctx, rep in probes:
            r_ref = ref.predict(reply=rep, previous=ctx or None, domain=dom)
            r_hf = hf_model.predict(reply=rep, previous=ctx or None, domain=dom, tokenizer=hf_tok)
            for k in ("sarcasm_probability", "implied_hostility_probability", "surface_hostile_probability"):
                max_diff = max(max_diff, abs(r_ref[k] - r_hf[k]))
            for e in r_ref["emotions"]:
                max_diff = max(max_diff, abs(r_ref["emotions"][e] - r_hf["emotions"][e]))
        print(f"Round-trip AutoModel.from_pretrained(trust_remote_code=True) verified! max_diff={max_diff:.7f}")
        assert max_diff < 1e-5, f"HF bundle mismatch: {max_diff}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    export_hf_bundle(Path(args.src), Path(args.out), verify=not args.no_verify)


if __name__ == "__main__":
    main()
