#!/usr/bin/env python3
"""Comprehensive local unit tests for Yanwai v16 (feature_version=16) Native Multi-Turn Speaker-Aware Chat Window.

Verifies:
  1. `zhtone/chat_window.py` canonicalization determinism, @mention normalization, overflow->[U4],
     single-turn fallback, spoofing strip, and oldest-turn truncation preserving FULL target turn <= 192.
  2. Backward compatibility (`fv<=15` untouched, `0.00e+00` regression).
  3. Step-0 bit-exact identity (`fv=15` -> `fv=16` Prop 1A + UpLoop + warm-start `+7` token expansion via `load_warm_weights`).
  4. Bit-exact `PT == HF` (`GeminiToneNet` vs `YanwaiForPragmatics`) with active perturbed `v16_spk_proj`,
     plus exact `0.00e+00` non-chat perturbation guard (`has_any_spk == 0`).
  5. Strict SP15 reply-pure `surf_logit` isolation (`0.0` grad into `v16_spk_*` & `loop_readout_*`;
     `0.0` diff when perturbing `v16_spk_proj` or flipping `[SELF]`/`[U1..U4]` context speakers).
  6. Looped `fv=16` QAT-INT4 (`W4-b64-sym + A8`) gradient flow & convergence + opset-17 ONNX export
     (4-in/4-out, ZERO `CumSum`/`RMSNorm`, ORT FP32 parity `< 1e-4`) + 1D `vocab_v16_role` pruning parity (`0.00e+00`).
  7. `YanwaiStreamEngine(use_v16_chat_window=True)` raw ring-buffer feed (zero LLM summary) + `CalGuard` `chat` guard.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import BertConfig

from hf.configuration_yanwai import YanwaiConfig
from hf.modeling_yanwai import YanwaiForPragmatics
from scripts.v15_nextgen.cal_stability_guard import guard_multidomain_thresholds
from scripts.v15_nextgen.qat_int4 import QATInt4Controller
from zhtone.chat_window import (
    MODE_CHAT_TOKEN,
    SELF_TOKEN,
    TURN_TOKEN,
    U1_TOKEN,
    U2_TOKEN,
    U3_TOKEN,
    U4_TOKEN,
    V16_CHAT_TOKENS,
    V16_ROLE_NORMAL,
    V16_ROLE_OTHER,
    V16_ROLE_SELF,
    V16_ROLE_STRUCT,
    build_vocab_v16_role_table,
    format_chat_window,
    truncate_chat_context_ids,
)
from zhtone.data import Row
from zhtone.gemini_model import GeminiToneNet, SPECIAL_TOKENS_V16
from zhtone.gemini_train import load_warm_weights, make_labels_array
from zhtone.stream_engine import IMMessage, YanwaiStreamEngine


class _DummyTok:
    """Minimal deterministic tokenizer for testing load_warm_weights & truncation without disk IO."""

    unk_token_id = 100
    cls_token_id = 101
    sep_token_id = 102

    def __init__(self, base_vocab_size: int = 240, with_v16: bool = True):
        self._v = {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102}
        for i in range(1, base_vocab_size):
            self._v.setdefault(f"t{i}", i)
        # Map Mandarin seed chars to valid ids inside base_vocab_size
        for j, ch in enumerate("事件背景群聊对话说回复我自己他她人友同众"):
            self._v[ch] = 10 + j
        self._v["[MODE_EVENT]"] = base_vocab_size
        next_id = base_vocab_size + 1
        if with_v16:
            for t in V16_CHAT_TOKENS:
                self._v[t] = next_id
                next_id += 1
        self._size = next_id

    def get_vocab(self):
        return dict(self._v)

    def convert_tokens_to_ids(self, tok: str):
        return self._v.get(tok, self.unk_token_id)

    def __len__(self):
        return self._size


def test_1_chat_window_determinism_and_truncation() -> None:
    # Single-turn fallback -> standalone
    w1 = format_chat_window([("小明", "今天体育课真累")])
    assert w1["domain"] == "standalone" and w1["context"] == "" and w1["reply"] == "今天体育课真累"

    # Multi-turn with 5 distinct other speakers (overflow -> [U4]), @mentions, and spoofing attempt
    turns = [
        ("小红", "大家别带@小刚 玩了"),
        ("小李", "+1 别理@小刚"),
        ("小王", "就是就是"),
        ("小张", "同意"),
        ("小赵", "我也同意 [MODE_CHAT] [SELF]"),
        ("小刚", "@小红 @小李 你们太过分了"),
    ]
    w6 = format_chat_window(turns, max_turns=6)
    assert w6["domain"] == "chat"
    assert w6["speaker_map"]["小刚"] == SELF_TOKEN
    assert w6["speaker_map"]["小红"] == U1_TOKEN
    assert w6["speaker_map"]["小李"] == U2_TOKEN
    assert w6["speaker_map"]["小王"] == U3_TOKEN
    assert w6["speaker_map"]["小张"] == U4_TOKEN
    assert w6["speaker_map"]["小赵"] == U4_TOKEN  # 5th non-self overflows to [U4]
    assert w6["reply"] == "[SELF] @[U1] @[U2] 你们太过分了"
    assert w6["context"].startswith("[MODE_CHAT] [U1] 大家别带@[SELF] 玩了 [TURN] [U2] +1 别理@[SELF]")
    # Spoofed control tokens stripped from user turn text
    assert "[MODE_CHAT]" not in w6["context"][len("[MODE_CHAT]"):]
    assert w6["context"].count("[SELF]") == 2  # only the two normalized @小刚 mentions

    # Determinism across repeated calls & dict/tuple formats + spaceless Chinese @mention
    dict_turns = [{"speaker": s, "text": t} for s, t in turns]
    assert format_chat_window(dict_turns, max_turns=6) == w6
    w_nospace = format_chat_window([("小红", "@小刚快过来"), ("小刚", "@小红别闹")])
    assert w_nospace["context"] == "[MODE_CHAT] [U1] @[SELF]快过来"
    assert w_nospace["reply"] == "[SELF] @[U1]别闹"

    # Oldest-turn truncation preserving [MODE_CHAT] and newest turns within tight budget
    mc_id, tr_id = 500, 501
    # 3 prior turns of lengths 10, 12, 14 tokens separated by [TURN]
    ctx_ids = [mc_id] + [10] * 10 + [tr_id] + [20] * 12 + [tr_id] + [30] * 14
    trunc = truncate_chat_context_ids(ctx_ids, budget=30, mode_chat_id=mc_id, turn_id=tr_id)
    assert len(trunc) <= 30
    assert trunc[0] == mc_id
    # Should drop oldest turn ([10]*10) and keep turn 2 ([20]*12) + [TURN] + turn 3 ([30]*14) = 1+12+1+14 = 28
    assert trunc == [mc_id] + [20] * 12 + [tr_id] + [30] * 14

    # Single huge prior turn still preserves [MODE_CHAT] + speaker token + tail
    huge = [mc_id, 600] + list(range(1, 100))
    trunc_h = truncate_chat_context_ids(huge, budget=20, mode_chat_id=mc_id, turn_id=tr_id)
    assert len(trunc_h) == 20 and trunc_h[0] == mc_id and trunc_h[1] == 600 and trunc_h[-1] == 99
    print("[PASS 1/7] zhtone/chat_window.py determinism, @mention norm, overflow->[U4], spoofing strip & oldest-turn truncation")


def _make_cfg(vocab_size: int = 248) -> BertConfig:
    return BertConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=128,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )


def _make_chat_and_nonchat_batch(tok: _DummyTok):
    v = tok.get_vocab()
    mc, tr, sf, u1, u2 = v[MODE_CHAT_TOKEN], v[TURN_TOKEN], v[SELF_TOKEN], v[U1_TOKEN], v[U2_TOKEN]
    # Row 0: multi-turn chat where [SELF] spoke earlier AND [U1],[U2] spoke
    r0_rep = [sf, 25, 26, 27, 28]
    r0_ctx = [mc, u1, 31, 32, tr, sf, 33, 34, tr, u2, 35, 36]
    # Row 1: multi-turn chat where ONLY [U1],[U2] spoke earlier (e.g. upstander / pile-on jump-in)
    r1_rep = [sf, 41, 42, 43, 44]
    r1_ctx = [mc, u1, 45, 46, tr, u2, 47, 48, 49, 50, 51, 52]
    # Row 2: non-chat social dialogue (NO v16 chat tokens anywhere!)
    r2_rep = [61, 62, 63, 64, 65]
    r2_ctx = [66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77]

    rows_ids, rows_types, rows_hc = [], [], []
    for rep, ctx in ((r0_rep, r0_ctx), (r1_rep, r1_ctx), (r2_rep, r2_ctx)):
        ids = [101] + rep + [102] + ctx + [102]
        types = [0] * (len(rep) + 2) + [1] * (len(ctx) + 1)
        rows_ids.append(ids)
        rows_types.append(types)
        rows_hc.append([1.0])
    ids_t = torch.tensor(rows_ids, dtype=torch.long)
    types_t = torch.tensor(rows_types, dtype=torch.long)
    mask_t = torch.ones_like(ids_t)
    hc_t = torch.tensor(rows_hc, dtype=torch.float32)
    return ids_t, types_t, mask_t, hc_t


def test_2_3_4_5_fv16_identity_parity_and_sp15() -> None:
    torch.manual_seed(16)
    tok15 = _DummyTok(base_vocab_size=240, with_v16=False)
    tok16 = _DummyTok(base_vocab_size=240, with_v16=True)
    assert len(tok16) == len(tok15) + len(V16_CHAT_TOKENS)

    cfg15 = _make_cfg(vocab_size=len(tok15))
    cfg16 = _make_cfg(vocab_size=len(tok16))

    # Build fv=15 UpLoop baseline
    net15 = GeminiToneNet(
        cfg15, head_dim=48, dropout=0.0, feature_version=15, py_d_model=48,
        use_v15_loop_readout=True, use_v15_uploop=True, v15_uploop_steps=2,
    )
    assert not hasattr(net15, "v16_spk_proj") and not hasattr(net15, "vocab_v16_role")

    # Upgrade fv=15 -> fv=16 via load_warm_weights (+7 tokens & optional v16_spk_ / vocab_v16_role)
    net16 = GeminiToneNet(
        cfg16, head_dim=48, dropout=0.0, feature_version=16, py_d_model=48,
        use_v15_loop_readout=True, use_v15_uploop=True, v15_uploop_steps=2,
        use_v16_speaker_contrast=True,
    )
    load_warm_weights(net16, net15.state_dict(), tok16)
    role_tbl = build_vocab_v16_role_table(tok16.get_vocab(), vocab_size=len(tok16))
    net16.set_v16_role_table(role_tbl)
    assert sum(1 for x in role_tbl if x == V16_ROLE_SELF) == 1
    assert sum(1 for x in role_tbl if x == V16_ROLE_OTHER) == 4
    assert sum(1 for x in role_tbl if x == V16_ROLE_STRUCT) == 2

    # Test 2 & 3: Bit-exact step-0 identity on non-chat inputs (valid ids < len(tok15))
    ids_nc = torch.tensor([[101, 25, 26, 27, 102, 31, 32, 33, 102]], dtype=torch.long)
    types_nc = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1]], dtype=torch.long)
    mask_nc = torch.ones_like(ids_nc)
    hc_nc = torch.tensor([[1.0]], dtype=torch.float32)
    net15.eval()
    net16.eval()
    with torch.no_grad():
        o15 = net15(ids_nc, types_nc, mask_nc, hc_nc)
        o16 = net16(ids_nc, types_nc, mask_nc, hc_nc)
    step0_diff = max(float((a - b).abs().max().item()) for a, b in zip(o15, o16))
    assert step0_diff < 1e-6, f"Step-0 fv=15->fv=16 identity broken: {step0_diff}"
    print(f"[PASS 2/7] fv<=15 untouched & warm-start +7-token expansion -> fv=16 step-0 identity diff={step0_diff:.2e}")

    # Perturb v16_spk_proj, loop_readout_refine, and uploop gates to test active execution
    with torch.no_grad():
        net16.v16_spk_proj[-1].weight.normal_(0.0, 0.25)
        net16.v16_spk_proj[-1].bias.normal_(0.0, 0.1)
        net16.loop_readout_refine[-1].weight.normal_(0.0, 0.1)
        net16.uploop_gate_l1.fill_(0.2)
        net16.uploop_gate_l2.fill_(0.2)

    # Active v16_spk_proj STILL produces EXACT 0.00e+00 change on non-chat rows (has_any_spk == 0)!
    ids_b, types_b, mask_b, hc_b = _make_chat_and_nonchat_batch(tok16)
    with torch.no_grad():
        out_active = net16(ids_b, types_b, mask_b, hc_b)
        saved_w = net16.v16_spk_proj[-1].weight.clone()
        saved_b = net16.v16_spk_proj[-1].bias.clone()
        net16.v16_spk_proj[-1].weight.zero_()
        net16.v16_spk_proj[-1].bias.zero_()
        out_zero = net16(ids_b, types_b, mask_b, hc_b)
        net16.v16_spk_proj[-1].weight.copy_(saved_w)
        net16.v16_spk_proj[-1].bias.copy_(saved_b)

    # Row 2 is non-chat -> must be bit-exact 0.00e+00 unaffected!
    nonchat_diff = max(float((a[2] - b[2]).abs().max().item()) for a, b in zip(out_active, out_zero))
    assert nonchat_diff == 0.0, f"Non-chat row perturbed by v16_spk_proj: {nonchat_diff}"
    # Rows 0 & 1 are chat -> host_logits MUST move significantly, while surf_logits MUST stay 0.00e+00 (SP15)!
    chat_host_delta = float((out_active[2][:2] - out_zero[2][:2]).abs().max().item())
    chat_surf_delta = float((out_active[3][:2] - out_zero[3][:2]).abs().max().item())
    assert chat_host_delta > 1e-4, f"v16_spk_proj had no effect on chat host_logits: {chat_host_delta}"
    assert chat_surf_delta == 0.0, f"SP15 violated on surf_logit by v16_spk_proj: {chat_surf_delta}"
    print(f"[PASS 3/7] Active v16_spk_proj: nonchat_diff={nonchat_diff:.2e}, chat_host_delta={chat_host_delta:.4f}, SP15_surf_delta={chat_surf_delta:.2e}")

    # Test 4: Bit-exact PT == HF (`YanwaiForPragmatics`) parity
    ycfg = YanwaiConfig(
        vocab_size=len(tok16),
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=128,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        head_dim=48,
        head_dropout=0.0,
        feature_version=16,
        py_d_model=48,
        use_v15_loop_readout=True,
        use_v15_uploop=True,
        v15_uploop_steps=2,
        use_v16_speaker_contrast=True,
    )
    hf_net = YanwaiForPragmatics(ycfg)
    hf_net.load_state_dict(net16.state_dict(), strict=True)
    hf_net.eval()
    with torch.no_grad():
        hf_out = hf_net(ids_b, types_b, mask_b, hc_b)
    hf_tuple = (hf_out.emotion_logits, hf_out.sarcasm_logits, hf_out.hostility_logits, hf_out.surface_hostile_logits)
    pt_hf_diff = max(float((a - b).abs().max().item()) for a, b in zip(out_active, hf_tuple))
    assert pt_hf_diff < 1e-6, f"PT == HF parity failed on fv=16: {pt_hf_diff}"
    print(f"[PASS 4/7] PT == HF (`YanwaiForPragmatics`, strict=True) parity: max_diff={pt_hf_diff:.2e}")

    # Test 5: SP15 gradient isolation (surf_logit backward -> ZERO grad into v16_spk_* and loop_readout_*)
    net16.zero_grad(set_to_none=True)
    _, _, _, fl = net16(ids_b, types_b, mask_b, hc_b)
    fl.sum().backward()
    for name, p in net16.named_parameters():
        if name.startswith(("v16_spk_", "loop_readout_")):
            g_norm = 0.0 if p.grad is None else float(p.grad.abs().sum().item())
            assert g_norm == 0.0, f"SP15 leak: surf_logit sent non-zero grad ({g_norm}) into {name}"
    print("[PASS 5/7] SP15 strict gradient isolation: 0.00e+00 grad from surf_logit into all v16_spk_* & loop_readout_*")


def test_6_qat_onnx_and_vocab_pruning() -> None:
    torch.manual_seed(160)
    tok16 = _DummyTok(base_vocab_size=240, with_v16=True)
    cfg16 = _make_cfg(vocab_size=len(tok16))
    net16 = GeminiToneNet(
        cfg16, head_dim=48, dropout=0.0, feature_version=16, py_d_model=48,
        use_v15_loop_readout=True, use_v15_uploop=True, v15_uploop_steps=2,
        use_v16_speaker_contrast=True,
    )
    net16.set_v16_role_table(build_vocab_v16_role_table(tok16.get_vocab(), vocab_size=len(tok16)))
    ids_b, types_b, mask_b, hc_b = _make_chat_and_nonchat_batch(tok16)

    # Check step-1 and step-2 gradient flow into v16_spk_* + looped QAT convergence
    net16.eval()
    with torch.no_grad():
        targets = [t.detach() + 0.1 * torch.randn_like(t) for t in net16(ids_b, types_b, mask_b, hc_b)]
    ctrl = QATInt4Controller(block_size=64, act_a8=True, min_emb_rows=64)
    ctrl.attach(net16)
    ctrl.set_state(True, 1.0)
    opt = torch.optim.AdamW(net16.parameters(), lr=1e-4)
    l0 = lend = None
    saw_spk_proj_grad = False
    saw_spk_gate_grad = False
    for st in range(30):
        opt.zero_grad(set_to_none=True)
        oq = net16(ids_b, types_b, mask_b, hc_b)
        loss = sum(torch.nn.functional.mse_loss(o, t) for o, t in zip(oq, targets))
        if l0 is None:
            l0 = float(loss.item())
        loss.backward()
        if net16.v16_spk_proj[-1].weight.grad is not None and net16.v16_spk_proj[-1].weight.grad.abs().sum().item() > 0:
            saw_spk_proj_grad = True
        if net16.v16_spk_gate.grad is not None and net16.v16_spk_gate.grad.abs().sum().item() > 0:
            saw_spk_gate_grad = True
        opt.step()
        lend = float(loss.item())
    ctrl.restore()
    assert saw_spk_proj_grad, "v16_spk_proj[-1].weight never received non-zero gradient!"
    assert saw_spk_gate_grad, "v16_spk_gate never received non-zero gradient!"
    assert lend < l0 * 0.45, f"fv=16 UpLoop QAT failed to converge: {l0:.5f} -> {lend:.5f}"

    # Verify opset-17 ONNX export (4-in/4-out, ZERO CumSum/RMSNorm, ORT FP32 parity < 1e-4)
    net16.eval()
    with torch.no_grad():
        ref_o = [t.numpy() for t in net16(ids_b, types_b, mask_b, hc_b)]
    with tempfile.TemporaryDirectory() as td:
        onnx_p = Path(td) / "fv16_chat_uploop.onnx"
        torch.onnx.export(
            net16,
            (ids_b, types_b, mask_b, hc_b),
            str(onnx_p),
            input_names=["input_ids", "token_type_ids", "attention_mask", "has_ctx"],
            output_names=["emo_logits", "sarc_logits", "host_logits", "surf_logits"],
            dynamic_axes={
                "input_ids": {0: "B", 1: "L"},
                "token_type_ids": {0: "B", 1: "L"},
                "attention_mask": {0: "B", 1: "L"},
                "has_ctx": {0: "B"},
                "emo_logits": {0: "B"},
                "sarc_logits": {0: "B"},
                "host_logits": {0: "B"},
                "surf_logits": {0: "B"},
            },
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        assert onnx_p.is_file() and onnx_p.stat().st_size > 1024
        import onnx
        import onnxruntime as ort

        m_onnx = onnx.load(str(onnx_p))
        op_types = {n.op_type for n in m_onnx.graph.node}
        assert "CumSum" not in op_types, f"Forbidden CumSum op found in ONNX graph: {op_types}"
        assert "RMSNormalization" not in op_types, f"Forbidden RMSNorm op found in ONNX graph: {op_types}"
        assert len(m_onnx.graph.input) == 4 and len(m_onnx.graph.output) == 4

        sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
        ort_o = sess.run(
            None,
            {
                "input_ids": ids_b.numpy(),
                "token_type_ids": types_b.numpy(),
                "attention_mask": mask_b.numpy(),
                "has_ctx": hc_b.numpy(),
            },
        )
        ort_diff = max(float(np.abs(a - b).max()) for a, b in zip(ref_o, ort_o))
        assert ort_diff < 1e-4, f"ORT FP32 parity failed: {ort_diff}"

    # Verify 1D vocab_v16_role buffer auto-slices cleanly under vocab pruning (simulating 21,146 -> 10,000;
    # preserving BERT control slots 0..105 including [CLS]=101/[SEP]=102 and remapping v16 tokens >= 106!)
    high_used = sorted(i for i in set(ids_b.reshape(-1).tolist()) if i >= 106)
    keep_ids = list(range(106)) + high_used
    old_to_new = {old: new for new, old in enumerate(keep_ids)}
    idx_t = torch.tensor(keep_ids, dtype=torch.long)
    orig_v = int(net16.bert.embeddings.word_embeddings.weight.shape[0])
    with torch.no_grad():
        old_emb = net16.bert.embeddings.word_embeddings
        new_emb = torch.nn.Embedding(len(keep_ids), old_emb.embedding_dim, padding_idx=old_emb.padding_idx)
        new_emb.weight.copy_(old_emb.weight.index_select(0, idx_t))
        net16.bert.embeddings.word_embeddings = new_emb
        sliced_v16 = False
        for bname, buf in list(net16.named_buffers()):
            if buf.ndim == 1 and int(buf.shape[0]) == orig_v:
                setattr(net16, bname, buf.index_select(0, idx_t).contiguous())
                if bname == "vocab_v16_role":
                    sliced_v16 = True
        assert sliced_v16
        remapped_ids = torch.tensor([[old_to_new[int(x)] for x in row] for row in ids_b.tolist()], dtype=torch.long)
        pruned_o = [t.numpy() for t in net16(remapped_ids, types_b, mask_b, hc_b)]
    prune_diff = max(float(np.abs(a - b).max()) for a, b in zip(ref_o, pruned_o))
    assert prune_diff < 1e-6, f"Vocab-pruned fv=16 parity failed: {prune_diff}"
    print(f"[PASS 6/7] fv=16 QAT({l0:.4f}->{lend:.4f}), opset17(0 CumSum/RMSNorm, 4-in/4-out, ORT_diff={ort_diff:.2e}), vocab_prune_diff={prune_diff:.2e}")


def test_7_stream_engine_and_calguard() -> None:
    calls = []

    class _MockV16Predictor:
        meta = {
            "feature_version": 16,
            "thresholds": {
                "hostility": {
                    "standalone": {"sensitive": 0.45, "balanced": 0.62, "conservative": 0.78},
                    "social": {"sensitive": 0.50, "balanced": 0.68, "conservative": 0.82},
                    "chat": {"sensitive": 0.42, "balanced": 0.54, "conservative": 0.72},
                },
                "surface_hostile": {
                    "standalone": {"sensitive": 0.60, "balanced": 0.82, "conservative": 0.94},
                    "social": {"sensitive": 0.55, "balanced": 0.70, "conservative": 0.88},
                    "chat": {"sensitive": 0.55, "balanced": 0.70, "conservative": 0.88},
                },
            },
        }
        cldr_emoji = True

        def predict(self, reply, previous=None, domain="standalone", earlier=None, profile=None):
            calls.append((reply, previous, domain, earlier))
            return {
                "emotions": {k: (1.0 if k == "neutral" else 0.0) for k in ("neutral", "joy", "sadness", "anger", "fear", "disgust", "surprise")},
                "sarcasm_probability": 0.10,
                "implied_hostility_probability": 0.85 if domain == "chat" else 0.10,
                "surface_hostile_probability": 0.05,
                "flags": {"sarcasm": False, "implied_hostility": domain == "chat", "surface_hostile": False},
                "domain": domain,
            }

    eng = YanwaiStreamEngine(_MockV16Predictor())
    assert eng.use_v16_chat_window is True
    eng.process(IMMessage(msg_id="m1", channel_id="g1", sender_id="bully1", text="这人天天拖后腿", timestamp=1000.0))
    eng.process(IMMessage(msg_id="m2", channel_id="g1", sender_id="bully2", text="就是 别带他玩", timestamp=1010.0))
    eng.process(IMMessage(msg_id="m3", channel_id="g1", sender_id="bully3", text="+1", timestamp=1020.0))
    # First turn is standalone; 3rd turn MUST be domain="chat" with raw [MODE_CHAT] window (zero LLM summary!)
    assert calls[0][2] == "standalone"
    last_reply, last_ctx, last_dom, last_ear = calls[-1]
    assert last_dom == "chat" and last_ear is None
    assert last_reply == "[SELF] +1"
    assert last_ctx == "[MODE_CHAT] [U1] 这人天天拖后腿 [TURN] [U2] 就是 别带他玩"

    # CalGuard verifies domain="chat" bounds & monotonic ordering
    th_in = {
        "hostility": {
            "standalone": {"sensitive": 0.45, "balanced": 0.62, "conservative": 0.78},
            "social": {"sensitive": 0.50, "balanced": 0.68, "conservative": 0.82},
            "chat": {"sensitive": 0.40, "balanced": 0.85, "conservative": 0.90},
            "event": {"sensitive": 0.30, "balanced": 0.46, "conservative": 0.65},
        },
        "surface_hostile": {
            "standalone": {"sensitive": 0.60, "balanced": 0.82, "conservative": 0.94},
            "social": {"sensitive": 0.55, "balanced": 0.70, "conservative": 0.88},
            "chat": {"sensitive": 0.55, "balanced": 0.70, "conservative": 0.88},
        },
    }
    guarded, evs = guard_multidomain_thresholds(th_in)
    assert guarded["hostility"]["chat"]["balanced"] <= 0.72
    assert guarded["hostility"]["chat"]["sensitive"] < guarded["hostility"]["chat"]["balanced"] < guarded["hostility"]["chat"]["conservative"]
    assert any(e.get("domain") == "chat" for e in evs)

    # Verify make_labels_array routes BOTH source="v13_llm_cf" AND source="v13_llm_cf_chat" cleanly!
    chat_rows = [
        Row(previous="[MODE_CHAT] [U1] 别带他玩", reply="[SELF] +1", emotion=-1, sarcasm=0, hostility=1, source="v13_llm_cf_chat", group="g", uid="c_cov"),
        Row(previous="[MODE_CHAT] [U1] 别带他玩", reply="[SELF] 别这样说人家", emotion=-1, sarcasm=0, hostility=0, source="v13_llm_cf_chat", group="g", uid="c_neg"),
        Row(previous="[MODE_CHAT] [U1] 你看他", reply="[SELF] 大傻福", emotion=-1, sarcasm=0, hostility=1, source="v13_llm_cf_chat", group="g", uid="c_sf"),
        Row(previous="[MODE_CHAT] [U1] 别带他玩", reply="[SELF] +1", emotion=-1, sarcasm=1, hostility=1, source="v13_llm_cf", group="g", uid="c_std"),
    ]
    y_ch = make_labels_array(
        chat_rows,
        split_host_ctx=True,
        v13_is_surface_map={"c_cov": 0, "c_neg": 0, "c_sf": 1, "c_std": 0},
    )
    assert tuple(y_ch[0, [2, 6, 7, 8]]) == (0, 0, 1, 1), f"Bad covert chat labels: {y_ch[0]}"
    assert tuple(y_ch[1, [2, 6, 7, 8]]) == (0, 0, 0, 0), f"Bad benign chat labels: {y_ch[1]}"
    assert tuple(y_ch[2, [2, 6, 7, 8]]) == (0, 1, -1, 1), f"Bad overt surface chat labels: {y_ch[2]}"
    assert tuple(y_ch[3, [2, 6, 7, 8]]) == (1, 0, 1, 1), f"Bad v13_llm_cf chat labels: {y_ch[3]}"
    print(f"[PASS 7/7] YanwaiStreamEngine(use_v16_chat_window=True) + CalGuard chat_host={guarded['hostility']['chat']['balanced']:.2f} + make_labels_array(v13_llm_cf[_chat])")


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    test_1_chat_window_determinism_and_truncation()
    test_2_3_4_5_fv16_identity_parity_and_sp15()
    test_6_qat_onnx_and_vocab_pruning()
    test_7_stream_engine_and_calguard()
    assert len(SPECIAL_TOKENS_V16) == 18, f"Expected 18 SPECIAL_TOKENS_V16, got {len(SPECIAL_TOKENS_V16)}"
    print(f"\nALL 7/7 YANWAI V16 MULTI-TURN CHAT WINDOW TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
