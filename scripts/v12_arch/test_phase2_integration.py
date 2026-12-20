"""Phase 2 Integration Verification Suite for `arch-lab` (#11 contract).

Verifies:
  1. Backward compatibility: `checkpoints/yanwai-v11-tiny` and `checkpoints/yanwai-v11-lite`
     load with `strict=True`, match `hf_bundles/yanwai-v11-tiny` `YanwaiForPragmatics` (`max_diff <= 1e-6`),
     and produce expected probe predictions.
  2. `GeminiToneNet(feature_version=13, ...)` contract:
     - All ablation combinations (`use_v13_glyph/ascii/dyn_gate/sym_xattn/hint`) forward+backward cleanly
     - Exact existing tuple return signature (`return_aux=False`: 4-tuple; `return_aux=True`: 8-tuple)
     - `self.last_hint` populated (`[B, 256]`) when `use_v13_hint=True` & (`training` or `return_aux=True`),
       and omitted from `torch.jit.trace` inference graph (`0 aten::where`, `0 SDPA`, `0 hint_proj`!)
  3. Full `AutoModel.from_pretrained(..., trust_remote_code=True)` round-trip for `fv=13` (saving to
     `/tmp/yanwai_v13_hf_test` and cleaning up), verifying `max_diff <= 1e-6` vs `GeminiToneNet`
     and `GeminiPredictor` reload parity (`max_diff <= 1e-6`).
  4. `scripts/export_onnx_int8.py --smoothquant --auto-fp32-topk 2 --dry-run-sim` on `checkpoints/yanwai-v11-lite`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel, BertConfig, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from zhtone.gemini_model import GeminiPredictor, GeminiToneNet, collate_packed, pack_batch_inputs
from zhtone.glyph import build_vocab_ascii_tables, build_vocab_glyph_v13_tables
from zhtone.phonetic import build_vocab_phonetic_tables


def verify_v11_backward_compat():
    print("=== [1/4] Verifying v11.3 Backward Compatibility (GeminiPredictor + HF YanwaiForPragmatics) ===")
    samples = [
        ("standalone", "", "我操你妈"),
        ("standalone", "", "傻人有傻福"),
        ("dialogue", "大家下午去操场踢足球能算我一个吗？", "哟，就你平时跑半圈就喘成那样还是别去了哈。"),
        ("event", "你第一次独立主持项目复盘，刚讲完，资深同事当着全组说", "你可真是个人才，这种方案也就你想得出来。"),
    ]
    for ckpt_name in ("yanwai-v11-tiny", "yanwai-v11-lite"):
        ckpt = ROOT / "checkpoints" / ckpt_name
        pred = GeminiPredictor(str(ckpt), device="cpu")
        assert pred.net.feature_version == 12
        assert not pred.net.is_v13 and not pred.net.use_v13_glyph and not pred.net.use_v13_ascii
        pk = pack_batch_inputs(
            pred.tok,
            [s[2] for s in samples],
            [s[1] for s in samples],
            [() for _ in samples],
            max_len=pred.meta["max_length"],
            is_event=[s[0] == "event" for s in samples],
            cldr_emoji=pred.cldr_emoji,
        )
        bt = collate_packed(pk, torch.device("cpu"))
        with torch.inference_mode():
            el, sl, hl, fl = pred.net(*bt)
        assert el.shape == (4, 7) and sl.shape == (4, 3) and hl.shape == (4, 3) and fl.shape == (4,)

        # Compare against HF YanwaiForPragmatics (loaded via hf/modeling_yanwai.py with exact same state_dict!)
        from hf.configuration_yanwai import YanwaiConfig
        from hf.modeling_yanwai import YanwaiForPragmatics

        raw_cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
        ycfg = YanwaiConfig(
            **{k: v for k, v in raw_cfg.items() if k != "model_type"},
            head_dim=pred.meta["head_dim"],
            head_dropout=0.0,
            feature_version=pred.meta["feature_version"],
            max_length=pred.meta["max_length"],
            cldr_emoji=pred.cldr_emoji,
            calibration=pred.meta["calibration"],
            thresholds=pred.meta["thresholds"],
        )
        ycfg._attn_implementation = pred.net.bert.config._attn_implementation
        hf_m = YanwaiForPragmatics(ycfg).eval()
        hf_m.load_state_dict(pred.net.state_dict(), strict=True)
        with torch.inference_mode():
            hf_o = hf_m(bt[0], bt[1], bt[2], bt[3])
        max_diff = float(
            max(
                (el - hf_o.emotion_logits).abs().max().item(),
                (sl - hf_o.sarcasm_logits).abs().max().item(),
                (hl - hf_o.hostility_logits).abs().max().item(),
                (fl - hf_o.surface_hostile_logits).abs().max().item(),
            )
        )
        assert max_diff <= 1e-6, f"v11 HF parity diff too large on {ckpt_name}: {max_diff}"

        # Spot-check expected v11.3 probe sanity
        r_prof = pred.predict("我操你妈", domain="standalone")
        r_ev = pred.predict("你可真是个人才，这种方案也就你想得出来。", previous="你第一次独立主持项目复盘，刚讲完，资深同事当着全组说", domain="event")
        assert r_prof["flags"]["surface_hostile"] is True, f"Expected surf=T on profanity: {r_prof}"
        assert r_ev["flags"]["implied_hostility"] is True, f"Expected host=T on event sarcasm: {r_ev}"
        print(
            f"  [{ckpt_name}] strict load OK | HF parity max_diff={max_diff:.2e} | "
            f"prof_sf={r_prof['surface_hostile_probability']:.3f}(T) ev_h={r_ev['implied_hostility_probability']:.3f}(T) (PASS)"
        )


def verify_v13_contract_and_ablations():
    print("\n=== [2/4] Verifying GeminiToneNet fv=13 Contract, Ablations, Hint & Trace ===")
    tok = BertTokenizerFast.from_pretrained(str(ROOT / "checkpoints/yanwai-v11-tiny"))
    i_t, f_t, t_t = build_vocab_phonetic_tables(tok, ROOT / "data/pinyin.txt")
    g_t = build_vocab_glyph_v13_tables(tok, ROOT / "data/ids.txt")
    a_t = build_vocab_ascii_tables(tok)

    pk = pack_batch_inputs(
        tok,
        ["我操你妈", "nmsl", "傻人有傻福", "我是为你好，才说你。"],
        ["", "", "", "你刚拒绝相亲或换工作"],
        [(), (), (), ()],
        max_len=160,
        is_event=[False, False, False, True],
        cldr_emoji=True,
    )
    bt = collate_packed(pk, torch.device("cpu"))

    ablation_cases = [
        ("full_v13_hint", dict(use_v13_glyph=True, use_v13_ascii=True, use_v13_dyn_gate=True, use_v13_sym_xattn=True, use_v13_hint=True)),
        ("full_v13_nohint", dict(use_v13_glyph=True, use_v13_ascii=True, use_v13_dyn_gate=True, use_v13_sym_xattn=True, use_v13_hint=False)),
        ("no_glyph13", dict(use_v13_glyph=False, use_v13_ascii=True, use_v13_dyn_gate=True, use_v13_sym_xattn=True, use_v13_hint=False)),
        ("no_ascii", dict(use_v13_glyph=True, use_v13_ascii=False, use_v13_dyn_gate=True, use_v13_sym_xattn=True, use_v13_hint=False)),
        ("no_dyn_gate", dict(use_v13_glyph=True, use_v13_ascii=True, use_v13_dyn_gate=False, use_v13_sym_xattn=True, use_v13_hint=False)),
        ("no_sym_xattn", dict(use_v13_glyph=True, use_v13_ascii=True, use_v13_dyn_gate=True, use_v13_sym_xattn=False, use_v13_hint=False)),
    ]

    for cname, kw in ablation_cases:
        cfg = BertConfig(vocab_size=len(tok), hidden_size=288, num_hidden_layers=6, num_attention_heads=8, intermediate_size=1152)
        cfg._attn_implementation = "eager"
        net = GeminiToneNet(cfg, head_dim=192, dropout=0.15, feature_version=13, ortho_drop_p=0.08, **kw)
        net.set_phonetic_tables(i_t, f_t, t_t)
        if kw["use_v13_glyph"]:
            net.set_glyph_v13_tables(*g_t)
        else:
            net.set_glyph_tables(g_t[0], g_t[1], g_t[2], g_t[4])
        if kw["use_v13_ascii"]:
            net.set_ascii_tables(*a_t)

        net.train()
        out_aux = net(*bt, return_aux=True)
        assert isinstance(out_aux, tuple) and len(out_aux) == 8, f"Expected 8-tuple for return_aux=True: {len(out_aux)}"
        el, sl, hl, fl, att_el, py_fl, py_hl, has_py = out_aux
        assert el.shape == (4, 7) and sl.shape == (4, 3) and hl.shape == (4, 3) and fl.shape == (4,)
        if kw["use_v13_ascii"]:
            assert has_py[1].item() == 1.0, f"'nmsl' must activate dual stream in {cname}"
        loss = el.sum() + sl.sum() + hl.sum() + fl.sum() + att_el.sum() + py_fl.sum() + py_hl.sum()
        if kw["use_v13_hint"]:
            assert net.last_hint is not None and net.last_hint.shape == (4, 256)
            loss = loss + net.last_hint.sum()
        else:
            assert net.last_hint is None
        loss.backward()
        bad_grads = [n for n, p in net.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
        assert len(bad_grads) == 0, f"Bad grads in {cname}: {bad_grads[:5]}"

        # Verify training-mode return_aux=False clears last_hint (no dangling graph in R-Drop / ctx_flip)
        _ = net(*bt, return_aux=False)
        assert net.last_hint is None, f"train(return_aux=False) must clear last_hint in {cname}!"

        # Verify eval mode + torch.jit.trace + hint_proj NOT traced into inference graph
        net.eval()
        if kw["use_v13_hint"]:
            net.last_hint = None
            with torch.inference_mode():
                _ = net(*bt, return_aux=True)
            assert net.last_hint is not None and net.last_hint.shape == (4, 256), "eval(return_aux=True) must populate last_hint for teacher KD!"

        class _W(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, a, b, c, d):
                return self.m(a, b, c, d, return_aux=False)

        with torch.inference_mode():
            ref = net(*bt, return_aux=False)
            assert isinstance(ref, tuple) and len(ref) == 4
            traced = torch.jit.trace(_W(net), bt, strict=False)
            t_out = traced(*bt)
            diff = max((a - b).abs().max().item() for a, b in zip(ref, t_out))
            g_str = str(traced.inlined_graph)
            assert diff <= 1e-5, f"Trace mismatch in {cname}: {diff}"
            assert "aten::where" not in g_str, f"aten::where leaked in {cname}!"
            assert "scaled_dot_product_attention" not in g_str, f"SDPA leaked in {cname}!"
            assert "hint_proj" not in g_str, f"hint_proj leaked into inference trace in {cname}!"
        print(f"  [{cname:16s}] 8-tuple aux & 4-tuple inf OK | grads=100% finite | trace diff={diff:.2e} | 0 where | 0 SDPA | 0 hint_proj (PASS)")


def verify_hf_automodel_roundtrip_v13():
    print("\n=== [3/4] Verifying HF AutoModel(..., trust_remote_code=True) & GeminiPredictor fv=13 Round-Trip ===")
    tok = BertTokenizerFast.from_pretrained(str(ROOT / "checkpoints/yanwai-v11-tiny"))
    i_t, f_t, t_t = build_vocab_phonetic_tables(tok, ROOT / "data/pinyin.txt")
    g_t = build_vocab_glyph_v13_tables(tok, ROOT / "data/ids.txt")
    a_t = build_vocab_ascii_tables(tok)

    cfg = BertConfig(vocab_size=len(tok), hidden_size=288, num_hidden_layers=6, num_attention_heads=8, intermediate_size=1152)
    cfg._attn_implementation = "eager"
    net = GeminiToneNet(
        cfg, head_dim=192, dropout=0.0, feature_version=13,
        use_v13_glyph=True, use_v13_ascii=True, use_v13_dyn_gate=True, use_v13_sym_xattn=True, use_v13_hint=True,
    ).eval()
    net.set_phonetic_tables(i_t, f_t, t_t)
    net.set_glyph_v13_tables(*g_t)
    net.set_ascii_tables(*a_t)

    pk = pack_batch_inputs(
        tok,
        ["我操你妈", "nmsl", "你可真是个人才。"],
        ["", "", "项目复盘刚讲完，资深同事说"],
        [(), (), ()],
        max_len=160,
        is_event=[False, False, True],
        cldr_emoji=True,
    )
    bt = collate_packed(pk, torch.device("cpu"))
    with torch.inference_mode():
        ref = net(*bt, return_aux=False)

    tmp_dir = Path(tempfile.mkdtemp(prefix="yanwai_v13_roundtrip_"))
    try:
        # 1. Save GeminiPredictor checkpoint & reload via GeminiPredictor
        gp_dir = tmp_dir / "gp"
        gp_dir.mkdir()
        save_file({k: v.cpu().contiguous() for k, v in net.state_dict().items()}, str(gp_dir / "model.safetensors"))
        cfg.save_pretrained(str(gp_dir))
        tok.save_pretrained(str(gp_dir))
        shutil.copy2(ROOT / "checkpoints/yanwai-v11-tiny/vocab.txt", gp_dir / "vocab.txt")
        v11_meta = json.loads((ROOT / "checkpoints/yanwai-v11-tiny/metadata.json").read_text(encoding="utf-8"))
        gp_meta = {
            "architecture": "GeminiToneNet",
            "feature_version": 13,
            "use_v13_glyph": True,
            "use_v13_ascii": True,
            "use_v13_dyn_gate": True,
            "use_v13_sym_xattn": True,
            "use_v13_hint": True,
            "py_d_model": net.py_d_model,
            "max_length": 160,
            "head_dim": 192,
            "cldr_emoji": True,
            "labels": v11_meta["labels"],
            "calibration": v11_meta["calibration"],
            "thresholds": v11_meta["thresholds"],
            "default_profiles": v11_meta["default_profiles"],
            "default_hostility_profiles": v11_meta["default_hostility_profiles"],
            "default_surface_profiles": v11_meta["default_surface_profiles"],
        }
        (gp_dir / "metadata.json").write_text(json.dumps(gp_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        gp = GeminiPredictor(str(gp_dir), device="cpu")
        with torch.inference_mode():
            gp_out = gp.net(*bt, return_aux=False)
        gp_diff = float(max((a - b).abs().max().item() for a, b in zip(ref, gp_out)))
        assert gp_diff <= 1e-6, f"GeminiPredictor round-trip diff: {gp_diff}"

        # 2. Export HF trust_remote_code bundle via real scripts/export_hf_bundle.py & verify hint_proj stripped!
        from safetensors import safe_open
        from scripts.export_hf_bundle import export_hf_bundle

        hf_dir = tmp_dir / "hf"
        export_hf_bundle(gp_dir, hf_dir, verify=True)

        with safe_open(str(hf_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            leaked_hint = [k for k in f.keys() if k.startswith("hint_proj.")]
        assert len(leaked_hint) == 0, f"hint_proj weights leaked into HF bundle: {leaked_hint}"

        loaded_cfg = AutoConfig.from_pretrained(str(hf_dir), trust_remote_code=True)
        assert loaded_cfg.feature_version == 13
        assert loaded_cfg.use_v13_ascii is True
        assert loaded_cfg.use_v13_hint is False, "export_hf_bundle must flip use_v13_hint=False when stripping hint_proj!"
        assert loaded_cfg.py_d_model == net.py_d_model
        loaded_hf = AutoModel.from_pretrained(str(hf_dir), trust_remote_code=True).eval()
        with torch.inference_mode():
            hf_out = loaded_hf(bt[0], bt[1], bt[2], bt[3])
        hf_diff = float(
            max(
                (ref[0] - hf_out.emotion_logits).abs().max().item(),
                (ref[1] - hf_out.sarcasm_logits).abs().max().item(),
                (ref[2] - hf_out.hostility_logits).abs().max().item(),
                (ref[3] - hf_out.surface_hostile_logits).abs().max().item(),
            )
        )
        assert hf_diff <= 1e-6, f"AutoModel round-trip diff: {hf_diff}"

        # Also smoke-test .predict() on AutoModel
        p_res = loaded_hf.predict("nmsl", tokenizer=tok, domain="standalone")
        assert "surface_hostile_probability" in p_res and "flags" in p_res
        print(
            f"  [fv=13 round-trip] GeminiPredictor diff={gp_diff:.2e} | "
            f"export_hf_bundle + AutoModel(trust_remote_code=True) diff={hf_diff:.2e} | 0 hint_proj weights | .predict() OK (PASS)"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def verify_export_onnx_smoothquant_cli():
    print("\n=== [4/4] Verifying scripts/export_onnx_int8.py --smoothquant --auto-fp32-topk 2 --dry-run-sim ===")
    tmp_out = Path(tempfile.mkdtemp(prefix="yanwai_sq_cli_"))
    try:
        cmd = [
            sys.executable,
            str(ROOT / "scripts/export_onnx_int8.py"),
            "--model", str(ROOT / "checkpoints/yanwai-v11-lite"),
            "--out", str(tmp_out),
            "--smoothquant",
            "--auto-fp32-topk", "2",
            "--dry-run-sim",
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=True)
        sim_json = json.loads((tmp_out / "onnx_sim_benchmark.json").read_text(encoding="utf-8"))
        assert sim_json["fp32_identity_max_err"] <= 1e-4
        assert sim_json["sim_int8_max_logit_diff"]["medium_18ch"] <= 0.08
        assert sim_json["sim_int8_max_logit_diff"]["short_4ch"] <= 0.08
        print(
            f"  [export_onnx_int8.py CLI] smoothed={sim_json['smoothquant']['smoothed_layers']} layers "
            f"(+{sim_json['smoothquant']['overhead_kb']} KB) | fp32_id_err={sim_json['fp32_identity_max_err']:.1e} | "
            f"sim_diffs={sim_json['sim_int8_max_logit_diff']} (PASS)"
        )
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)


if __name__ == "__main__":
    verify_v11_backward_compat()
    verify_v13_contract_and_ablations()
    verify_hf_automodel_roundtrip_v13()
    verify_export_onnx_smoothquant_cli()
    print("\nALL PHASE 2 INTEGRATION CHECKS PASSED!")
