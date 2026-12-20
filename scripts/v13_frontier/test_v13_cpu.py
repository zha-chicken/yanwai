#!/usr/bin/env python3
"""Comprehensive local CPU unit & integration tests for Yanwai v13 Frontier (Track 1 & Track 2)."""

from __future__ import annotations

import json
import os
import py_compile
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import BertConfig, BertModel, BertTokenizerFast, DebertaV2Config, DebertaV2Model, Qwen3Config, Qwen3Model

from scripts.v13_frontier.common_v13 import (
    compute_cloak_alignment_loss,
    compute_pos_weights,
    compute_v13_supervised_loss,
    load_extra_synth_jsonl,
)
from scripts.v13_frontier.early_fusion_model import (
    EarlyFusionToneNet,
    _backbone_accepts_token_type_ids,
    collate_v14_packed,
    pack_v14_inputs,
)
from scripts.v13_frontier.llm_pragmatics import (
    LLMPragmaticsNet,
    LLMPragmaticsPredictor,
    collate_llm_packed,
    pack_llm_inputs,
)
from zhtone.data import Row
from zhtone.gemini_train import _precompute_teacher_logits


def test_compile():
    files = [
        "scripts/v13_frontier/common_v13.py",
        "scripts/v13_frontier/llm_pragmatics.py",
        "scripts/v13_frontier/train_llm_pragmatics.py",
        "scripts/v13_frontier/early_fusion_model.py",
        "scripts/v13_frontier/train_early_fusion.py",
        "scripts/v13_frontier/eval_v13_suite.py",
    ]
    for f in files:
        py_compile.compile(f, doraise=True)
    print("[PASS 1/5] py_compile on all 6 v13 frontier modules")


def test_track1_llm():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    for mode in ("causal", "bidirectional"):
        for rps in (True, False):
            bb = Qwen3Model(cfg)
            net = LLMPragmaticsNet(bb, hidden_size=64, attn_mode=mode, lora_r=8, lora_alpha=16.0, head_dim=64, top_k_layers=4, reply_pure_surf=rps)
            res = net.verify_attention_mode(torch.device("cpu"), vocab_size=256)
            assert res["pad_to_tok0_diff"] < 1e-5
            if mode == "bidirectional":
                assert res["future_to_tok0_diff"] > 1e-4
            else:
                assert res["future_to_tok0_diff"] < 1e-5

            net.enable_gradient_checkpointing()
            net.train()
            ids = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 7, 8, 9, 0, 0]])
            mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])
            rm = torch.tensor([[0, 0, 0, 1, 1, 0], [0, 1, 1, 0, 0, 0]], dtype=torch.float32)
            cm = torch.tensor([[0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.float32)
            hc = torch.tensor([[1.0], [0.0]])
            lidx = torch.tensor([5, 3])
            el, sl, hl, fl = net(ids, mask, rm, cm, hc, lidx, return_aux=True)
            assert el.shape == (2, 7) and sl.shape == (2, 3) and hl.shape == (2, 3) and fl.shape == (2,)
            assert net.last_hint is not None and net.last_hint.shape == (2, 256)
            assert net.last_reply_vec is not None and net.last_reply_vec.shape == (2, 64)

            # Verify surf_ctx_invariance_loss + backward
            from scripts.v12_arch.losses_kd_v13 import surf_ctx_invariance_loss
            loss = el.sum() + sl.sum() + hl.sum() + fl.sum() + net.last_hint.sum() + surf_ctx_invariance_loss(fl, fl.detach() * 0.5)
            loss.backward()
            n_lora_grad = sum(1 for n, p in net.named_parameters() if "lora_" in n and p.grad is not None and p.grad.abs().sum() > 0)
            assert n_lora_grad > 0, f"No LoRA gradients in {mode} mode!"
            assert net.layer_logits.grad is not None and net.layer_logits.grad.abs().sum() > 0

            # Compact save/reload parity check
            net.eval()
            with torch.no_grad():
                ref = net(ids, mask, rm, cm, hc, lidx, return_aux=False)
            sd = net.trainable_state_dict()
            bb2 = Qwen3Model(cfg)
            base_sd = {k.replace(".base.", "."): v for k, v in net.backbone.state_dict().items() if "lora_" not in k}
            bb2.load_state_dict(base_sd, strict=True)
            net2 = LLMPragmaticsNet(bb2, hidden_size=64, attn_mode=mode, lora_r=8, lora_alpha=16.0, head_dim=64, top_k_layers=4, reply_pure_surf=rps)
            net2.load_trainable_state_dict(sd)
            net2.eval()
            with torch.no_grad():
                got = net2(ids, mask, rm, cm, hc, lidx, return_aux=False)
            max_d = max(float((a - b).abs().max().item()) for a, b in zip(ref, got))
            assert max_d < 1e-6, f"Save/reload mismatch in {mode} (rps={rps}): {max_d}"
    print("[PASS 2/5] Track 1 LLMPragmaticsNet (causal+bi x reply_pure_surf True/False + surf_inv + exact save/reload)")


def test_cross_family_kd_cache_handoff():
    """Prove LLM-exported .npz cache gets a 0.00e+00 [KD CACHE HIT] inside zhtone/gemini_train.py!"""
    with tempfile.TemporaryDirectory(prefix="v13_kd_test_") as td:
        td_p = Path(td)
        llm_dir = td_p / "v13_qwen3_4b_mock"
        cache_dir = td_p / "kd_cache"
        llm_dir.mkdir()

        # Save dummy compact model.safetensors + metadata.json
        save_file({"dummy": torch.zeros(4)}, str(llm_dir / "model.safetensors"))
        meta = {"arch_family": "v13_llm_pragmatics", "max_length": 256, "cldr_emoji": True, "use_v13_hint": True}
        (llm_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

        rows = [
            Row(previous="你迟到了", reply="真准时啊", emotion=0, sarcasm=1, hostility=1, source="contrastive", group="g1", uid="u1", subtype="s1", earlier=()),
            Row(previous="", reply="你好世界", emotion=1, sarcasm=0, hostility=0, source="cold_safe", group="g2", uid="u2", subtype="s2", earlier=()),
        ]
        # Manually call the exact key derivation from train_llm_pragmatics._export_kd_cache_inplace
        import hashlib, re

        h_rows = hashlib.sha1()
        for r in rows:
            h_rows.update(
                f"{r.uid}\x1f{int(r.source == 'event_synth')}\x1f{int(r.source == 'comment1000')}\x1f"
                f"{r.previous}\x1f{r.reply}\x1f{'|'.join(r.earlier)}\n".encode("utf-8")
            )
        st = os.stat(os.path.realpath(str(llm_dir / "model.safetensors")))
        key_obj = {
            "v": 1,
            "teacher_basename": llm_dir.name,
            "weights_size": int(st.st_size),
            "weights_mtime_ns": int(st.st_mtime_ns),
            "t_max_len": 256,
            "t_cldr": True,
            "n_rows": len(rows),
            "rows_sha1": h_rows.hexdigest(),
            "clean_view_kd": False,
            "collect_hints": True,
            "phase": "all_train",
        }
        key_hex = hashlib.sha1(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", llm_dir.name)
        cache_dir.mkdir(parents=True, exist_ok=True)
        ref_emo = np.random.randn(2, 7).astype(np.float32)
        ref_sarc = np.random.randn(2, 3).astype(np.float32)
        ref_host = np.random.randn(2, 3).astype(np.float32)
        ref_surf = np.random.randn(2).astype(np.float32)
        ref_hint = np.random.randn(2, 256).astype(np.float32)
        np.savez(
            str(cache_dir / f"{safe_name}_{key_hex}.npz"),
            emo=ref_emo,
            sarc=ref_sarc,
            host=ref_host,
            surf=ref_surf,
            hint=ref_hint,
        )

        # Now invoke zhtone/gemini_train.py:_precompute_teacher_logits WITHOUT loading GeminiPredictor!
        kd = _precompute_teacher_logits(
            [str(llm_dir)],
            rows,
            device=torch.device("cpu"),
            collect_hints=True,
            kd_cache_dir=str(cache_dir),
        )
        assert float(np.max(np.abs(kd["emo"].astype(np.float32) - ref_emo.astype(np.float16).astype(np.float32)))) < 1e-3
        assert float(np.max(np.abs(kd["surf"].astype(np.float32) - ref_surf.astype(np.float16).astype(np.float32)))) < 1e-3
        assert kd["hint"].shape == (2, 256)
    print("[PASS 3/5] Cross-Family LLM -> zhtone/gemini_train.py --kd-cache-dir exact HIT verified!")


def test_track2_early_fusion():
    tok = BertTokenizerFast.from_pretrained("checkpoints/yanwai-v10-tiny")
    v = len(tok)

    # 1. Verify BERT backbone (including minirbt-h288 size projection!)
    bcfg = BertConfig(vocab_size=v, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)
    bb_bert = BertModel(bcfg, add_pooling_layer=False)
    net_b = EarlyFusionToneNet(bb_bert, bcfg, head_dim=64, side_dim=64, accepts_token_type_ids=_backbone_accepts_token_type_ids(bb_bert))
    stats = net_b.set_tables_from_tokenizer(tok)
    assert stats["py_mapped"] > 10000 and stats["glyph_mapped"] > 5000 and stats["ascii_mapped"] > 1000

    pk = pack_v14_inputs(tok, ["你真是个大傻福", "傻人有傻福"], ["刚吵架", ""], domains=["social", "standalone"], max_len=64)
    bt = collate_v14_packed(pk, tok.pad_token_id, torch.device("cpu"))
    net_b.train()
    out = net_b(*bt, return_aux=True)
    el, sl, hl, fl, sfl, shl, hs = out
    assert el.shape == (2, 7) and sl.shape == (2, 3) and hl.shape == (2, 3) and fl.shape == (2,)
    assert net_b.last_hint.shape == (2, 256) and net_b.last_reply_vec.shape == (2, 128)

    # Test Clean<->Cloak alignment loss + backward into ControlNet Layer-0 final ZeroLinear & ctx_film!
    out_c = net_b(*bt, return_aux=True)
    ca_loss = compute_cloak_alignment_loss(net_b.last_reply_vec, net_b.last_reply_vec.detach(), out[:4], out_c[:4])
    tot = el.sum() + sl.sum() + hl.sum() + fl.sum() + sfl.sum() + ca_loss
    tot.backward()
    # Verify ControlNet Layer-0 breaks the alpha=0 saddle point IMMEDIATELY on step 1!
    assert net_b.l0_py_proj[-1].weight.grad is not None and net_b.l0_py_proj[-1].weight.grad.abs().sum().item() > 0
    assert net_b.l0_gl_proj[-1].weight.grad is not None and net_b.l0_gl_proj[-1].weight.grad.abs().sum().item() > 0
    assert net_b.ctx_film[-1].weight.grad is not None and net_b.ctx_film[-1].weight.grad.abs().sum().item() > 0
    assert net_b.layer_logits.grad is not None and net_b.layer_logits.grad.abs().sum().item() > 0

    # 2. Verify DeBERTa-v2 backbone (non-BERT Apache-2.0 Erlangshen-DeBERTa-v2 compatibility!)
    dcfg = DebertaV2Config(vocab_size=256, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)
    bb_deb = DebertaV2Model(dcfg)
    net_d = EarlyFusionToneNet(bb_deb, dcfg, head_dim=64, side_dim=64, accepts_token_type_ids=_backbone_accepts_token_type_ids(bb_deb))
    ids_d = torch.tensor([[1, 5, 6, 7, 2], [1, 8, 9, 2, 0]])
    tt_d = torch.zeros_like(ids_d)
    mk_d = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    rm_d = torch.tensor([[0, 1, 1, 1, 0], [0, 1, 1, 0, 0]], dtype=torch.float32)
    cm_d = torch.zeros_like(rm_d)
    hc_d = torch.zeros((2, 1))
    out_d = net_d(ids_d, tt_d, mk_d, rm_d, cm_d, hc_d, return_aux=False)
    assert out_d[0].shape == (2, 7) and out_d[3].shape == (2,)

    # 3. Check zero torch.where calls in early_fusion_model.py via AST (ONNX/WASM/MPS safety!)
    import ast
    tree = ast.parse(Path("scripts/v13_frontier/early_fusion_model.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "where":
            raise AssertionError("Found .where() call in early_fusion_model.py!")

    # 4. Estimate minirbt-h288 Early-Fusion INT8 ONNX size (must stay <= 18.0 MB!)
    tcfg = BertConfig(vocab_size=21128, hidden_size=288, num_hidden_layers=6, num_attention_heads=6, intermediate_size=1152)
    bb_t = BertModel(tcfg, add_pooling_layer=False)
    net_t = EarlyFusionToneNet(bb_t, tcfg, head_dim=192, side_dim=96)
    p_total = sum(p.numel() for p in net_t.parameters())
    # Rough INT8 size (weights ~1 byte/param + buffers ~0.3 MB + overhead ~0.5 MB)
    est_mb = p_total / (1024 ** 2) + 0.8
    print(f"[PASS 4/5] Track 2 EarlyFusionToneNet (BERT + DeBERTa-v2 + L0 grads + 0 torch.where | tiny-h288 params={p_total/1e6:.2f}M est_INT8~{est_mb:.2f} MB)")
    assert est_mb <= 18.0, f"tiny-h288 EarlyFusion INT8 estimate {est_mb:.2f} MB > 18.0 MB!"


def test_extra_synth_loader():
    with tempfile.TemporaryDirectory(prefix="v13_synth_test_") as td:
        p = Path(td) / "mock_track3.jsonl"
        recs = [
            {"reply": "不愧是你。", "previous": "你又把服务器搞崩了", "domain": "event", "hostility": 1, "sarcasm": 1, "subtype": "v13_cf_host"},
            {"reply": "不愧是你。", "previous": "你连夜修好了线上核心bug", "domain": "event", "hostility": 0, "sarcasm": 0, "subtype": "v13_cf_ben"},
            {"reply": "大傻福", "previous": "", "domain": "standalone", "surface_hostile": 1, "clean_reply": "大傻逼", "subtype": "v13_cloak"},
        ]
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
        con, ev, cmap = load_extra_synth_jsonl([p])
        assert len(ev) == 2 and len(con) == 1 and len(cmap) == 1
        assert list(cmap.values())[0] == "大傻逼"
    print("[PASS 5/5] Track 3 extra-synth JSONL loader (event + contrastive + clean_reply_map)")


if __name__ == "__main__":
    test_compile()
    test_track1_llm()
    test_cross_family_kd_cache_handoff()
    test_track2_early_fusion()
    test_extra_synth_loader()
    print("\nALL_V13_FRONTIER_ARCH_TESTS_PASSED")
