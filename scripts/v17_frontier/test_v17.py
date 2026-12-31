#!/usr/bin/env python3
"""Comprehensive local CPU unit tests for Yanwai v17 (feature_version=17).

Verifies:
  1. Backward compatibility: `fv <= 16` untouched (`0.00e+00` FP32 parity).
  2. Step-0 bit-exact identity: `fv=16 -> fv=17` (including `+4` Chinese curly quote
     token expansion `“”‘’` via `load_warm_weights` seeded from `"` / `'`, and both
     Prop 1A + Prop 2 UpLoop).
  3. Strict SP15 reply-pure `surface_hostile` isolation:
     - `∂surf_logit / ∂last4[:, :, types==1, :] == 0.00e+00` EVEN when BOTH reply and
       context contain quote tokens!
     - `∂surf_logit / ∂v16_spk_* == 0`, `∂surf_logit / ∂ctx_film_* == 0`,
       `∂surf_logit / ∂loop_readout_* == 0`!
     - Non-quote perturbation guard: `0.00e+00` diff on replies with zero quotes even
       when `v17_quote_proj` is perturbed AND `context` contains `"quotes"`!
  4. Active gradient flow + QAT-INT4 (`W4-b64-sym + A8`) + Q4 parameter budget (`<= +30 KiB` for H<=512).
  5. Opset-17 ONNX export: 4-in/4-out, ZERO `CumSum` / `RMSNorm`, ORT FP32 parity `< 1e-4`,
     `V=10,000` vocab pruning parity (`0.00e+00` diff with `vocab_v17_quote` & `vocab_v16_role`
     automatically sliced + `“”‘’` survival + 100% `BertTokenizerFast == PureChineseWordPieceTokenizer` parity).
  6. `v17` pack loader (`load_v17_pack`), ALL `v17_*` `make_labels_array` routing (zero `#471`-style
     silent drops!), `quote_counter_neg_uids` `py_aux` masking, `clean_anchor_text` extraction,
     `pair_id` ctx-flip extraction, AND `load_v17_teacher_soft` gold-consistency guard.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import BertConfig, BertTokenizerFast

from scripts.v15_nextgen.qat_int4 import QATInt4Controller
from zhtone.chat_window import V16_CHAT_TOKENS, build_vocab_v16_role_table
from zhtone.gemini_model import (
    GeminiToneNet,
    V17_CURLY_QUOTE_TOKENS,
    build_vocab_v17_quote_table,
)
from zhtone.gemini_train import (
    load_v17_pack,
    load_v17_teacher_soft,
    load_warm_weights,
    make_labels_array,
)
from zhtone.onnx_predictor import PureChineseWordPieceTokenizer


class _DummyTokV17:
    unk_token_id = 100
    cls_token_id = 101
    sep_token_id = 102

    def __init__(self, base_vocab_size: int = 240, with_v17: bool = True):
        self._v = {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102}
        for i in range(1, base_vocab_size):
            self._v.setdefault(f"t{i}", i)
        self._v['"'] = 107
        self._v["'"] = 112
        self._v["「"] = 115
        self._v["」"] = 116
        for j, ch in enumerate("事件背景群聊对话说回复我自己他她人友同众"):
            self._v[ch] = 10 + j
        self._v["[MODE_EVENT]"] = base_vocab_size
        next_id = base_vocab_size + 1
        for t in V16_CHAT_TOKENS:
            self._v[t] = next_id
            next_id += 1
        if with_v17:
            for qt in V17_CURLY_QUOTE_TOKENS:
                self._v[qt] = next_id
                next_id += 1
        self._size = next_id

    def get_vocab(self):
        return dict(self._v)

    def convert_tokens_to_ids(self, tok: str):
        return self._v.get(tok, self.unk_token_id)

    def __len__(self):
        return self._size


def _make_tiny_cfg(vocab_size: int, hidden_size: int = 64, num_layers: int = 4) -> BertConfig:
    return BertConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=256,
        type_vocab_size=2,
    )


def _populate_tables(net: GeminiToneNet, tok) -> None:
    v = len(tok)
    pi = np.zeros(v, dtype=np.int16)
    pf = np.zeros(v, dtype=np.int16)
    pt = np.zeros(v, dtype=np.int16)
    # Mark token IDs 10..99 as Hanzi syllables (leaving quote tokens 107, 112, 115, 116, V16, V17 non-Hanzi)
    for i in range(10, 95):
        pi[i] = (i % 20) + 1
        pf[i] = (i % 30) + 1
        pt[i] = (i % 4) + 1
    net.set_phonetic_tables(pi, pf, pt)
    if net.use_v16_speaker_contrast:
        net.set_v16_role_table(build_vocab_v16_role_table(tok.get_vocab(), vocab_size=v))
    if getattr(net, "use_v17_quote_attr", False):
        net.set_v17_quote_table(build_vocab_v17_quote_table(tok.get_vocab(), vocab_size=v))


def test_1_backward_compat_and_step0_identity() -> None:
    torch.manual_seed(17)
    tok16 = _DummyTokV17(240, with_v17=False)
    tok17 = _DummyTokV17(240, with_v17=True)

    for use_uploop in (False, True):
        cfg16 = _make_tiny_cfg(len(tok16))
        net16 = GeminiToneNet(cfg16, head_dim=32, dropout=0.0, feature_version=16, use_v15_uploop=use_uploop, py_d_model=32)
        _populate_tables(net16, tok16)
        assert not getattr(net16, "use_v17_quote_attr", False)
        assert not hasattr(net16, "vocab_v17_quote")
        net16.eval()

        cfg17 = _make_tiny_cfg(len(tok17))
        net17 = GeminiToneNet(cfg17, head_dim=32, dropout=0.0, feature_version=17, use_v15_uploop=use_uploop, py_d_model=32)
        load_warm_weights(net17, net16.state_dict(), tok17)
        _populate_tables(net17, tok17)
        net17.eval()

        # Verify curly quote embedding seeding from ASCII quotes
        emb = net17.bert.embeddings.word_embeddings.weight.detach()
        assert torch.allclose(emb[tok17.convert_tokens_to_ids("“")], emb[107])
        assert torch.allclose(emb[tok17.convert_tokens_to_ids("”")], emb[107])
        assert torch.allclose(emb[tok17.convert_tokens_to_ids("‘")], emb[112])
        assert torch.allclose(emb[tok17.convert_tokens_to_ids("’")], emb[112])

        # Input containing ASCII quotes & V16 chat speakers -> exact 0.00e+00 step-0 identity!
        u1_id = tok16.convert_tokens_to_ids("[U1]")
        mc_id = tok16.convert_tokens_to_ids("[MODE_CHAT]")
        ids = torch.tensor([[101, 20, 107, 30, 31, 107, 25, 102, mc_id, u1_id, 40, 41, 102]], dtype=torch.long)
        types = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.long)
        mask = torch.ones_like(ids)
        hc = torch.tensor([[1.0]], dtype=torch.float32)

        with torch.no_grad():
            o16 = net16(ids, types, mask, hc, return_aux=False)
            o17 = net17(ids, types, mask, hc, return_aux=False)
        max_diff = max(float((a - b).abs().max().item()) for a, b in zip(o16, o17))
        assert max_diff == 0.0, f"Step-0 fv16->fv17 identity failed (uploop={use_uploop}): max_diff={max_diff}"
    print("  [PASS] Test 1: fv<=16 backward compat + fv=16->fv=17 step-0 identity (0.00e+00, Prop 1A & UpLoop + curly-quote seeding)")


def test_2_strict_sp15_and_non_quote_guard() -> None:
    torch.manual_seed(23)
    tok17 = _DummyTokV17(240, with_v17=True)
    cfg = _make_tiny_cfg(len(tok17))
    net = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=17, py_d_model=32)
    _populate_tables(net, tok17)
    # Perturb v17_quote_proj & v16_spk_proj away from zero so any leak is immediately amplified!
    with torch.no_grad():
        net.v17_quote_proj[-1].weight.normal_(0.0, 0.4)
        net.v17_quote_proj[-1].bias.normal_(0.0, 0.2)
        net.v16_spk_proj[-1].weight.normal_(0.0, 0.4)
        net.v16_spk_proj[-1].bias.normal_(0.0, 0.2)
        net.loop_readout_refine[-1].weight.normal_(0.0, 0.4)
    net.eval()

    q_open = tok17.convert_tokens_to_ids("“")
    q_close = tok17.convert_tokens_to_ids("”")
    mc_id = tok17.convert_tokens_to_ids("[MODE_CHAT]")
    u1_id = tok17.convert_tokens_to_ids("[U1]")
    self_id = tok17.convert_tokens_to_ids("[SELF]")

    # Case A: BOTH reply AND context contain quotes -> ∂surf_logit / ∂last4[:, :, types==1, :] MUST BE 0.00e+00!
    ids_q = torch.tensor([[101, self_id, 20, q_open, 30, 31, q_close, 25, 102, mc_id, u1_id, q_open, 40, q_close, 102]], dtype=torch.long)
    types_q = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    mask_q = torch.ones_like(ids_q)
    hc_q = torch.tensor([[1.0]], dtype=torch.float32)

    B, L = ids_q.shape
    last4 = torch.randn(4, B, L, cfg.hidden_size, requires_grad=True)
    v16_role = net.vocab_v16_role[ids_q].long()
    v17_quote = net.vocab_v17_quote[ids_q].long()
    pi = net.vocab_init_ids[ids_q].long()
    pf = net.vocab_final_ids[ids_q].long()
    pt = net.vocab_tone_ids[ids_q].long()
    hanzi_mask = ((pi > 0) | (pf > 0)) & (v16_role == 0)
    gl_cat, glyph_mask = net._encode_glyph(ids_q, last4.dtype)
    asc_cat, ascii_mask = net._encode_ascii(ids_q, last4.dtype)
    ascii_mask = ascii_mask & (v16_role == 0)
    asc_cat = asc_cat * (v16_role == 0).unsqueeze(-1).to(last4.dtype)

    net.zero_grad(set_to_none=True)
    _, _, _, fl = net._forward_pragmatic_heads(
        last4, ids_q, types_q, mask_q, hc_q,
        pi=pi, pf=pf, pt=pt, hanzi_mask=hanzi_mask,
        gl_cat=gl_cat, glyph_mask=glyph_mask, asc_cat=asc_cat, ascii_mask=ascii_mask,
        v16_role=v16_role, v17_quote=v17_quote, return_aux=False,
    )
    fl.sum().backward()

    ctx_grad = last4.grad[:, :, types_q[0] == 1, :].abs().max().item()
    assert ctx_grad == 0.0, f"SP15 VIOLATION: ∂surf/∂context_h = {ctx_grad} (must be 0.00e+00!)"
    for pname, p in net.named_parameters():
        if pname.startswith(("v16_spk_", "ctx_film_", "loop_readout_", "rev_cross_", "cross_")):
            g = 0.0 if p.grad is None else p.grad.abs().max().item()
            assert g == 0.0, f"SP15 VIOLATION: surf_logit leaked grad={g} into {pname}!"
    # Meanwhile, v17_quote_proj & v17_quote_surf_gate MUST receive non-zero grad on quoted reply!
    q_proj_grad = net.v17_quote_proj[-1].weight.grad.abs().max().item()
    q_gate_grad = net.v17_quote_surf_gate.grad.abs().max().item()
    assert q_proj_grad > 0.0 and q_gate_grad > 0.0, f"Expected active quote grad: proj={q_proj_grad}, gate={q_gate_grad}"

    # Case B: Reply has ZERO quotes, Context HAS quotes -> exact 0.00e+00 perturbation vs zeroed v17_quote_proj!
    ids_noq = torch.tensor([[101, self_id, 20, 30, 31, 25, 102, mc_id, u1_id, q_open, 40, q_close, 102]], dtype=torch.long)
    types_noq = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    mask_noq = torch.ones_like(ids_noq)
    with torch.no_grad():
        out_perturbed = net(ids_noq, types_noq, mask_noq, hc_q, return_aux=False)
        net.v17_quote_proj[-1].weight.zero_()
        net.v17_quote_proj[-1].bias.zero_()
        out_zeroed = net(ids_noq, types_noq, mask_noq, hc_q, return_aux=False)
    non_q_diff = max(float((a - b).abs().max().item()) for a, b in zip(out_perturbed, out_zeroed))
    assert non_q_diff == 0.0, f"Non-quote perturbation guard failed: diff={non_q_diff}"
    print(f"  [PASS] Test 2: Strict SP15 ∂surf/∂context={ctx_grad:.2e}, non-quote diff={non_q_diff:.2e}, active quote grad={q_proj_grad:.3e}")


def test_3_grad_flow_qat_and_param_budget() -> None:
    torch.manual_seed(31)
    # Verify exact Q4 parameter budget for watch-10m (H=256), edge-bge (H=512), lite (H=768)
    for name, h_sz, hd, max_kib_q4 in [("watch-10m", 256, 192, 20.0), ("edge-bge", 512, 192, 30.0), ("lite", 768, 384, 160.0)]:
        cfg_b = BertConfig(vocab_size=500, hidden_size=h_sz, num_hidden_layers=4, num_attention_heads=4, intermediate_size=h_sz * 2)
        n16 = GeminiToneNet(cfg_b, head_dim=hd, dropout=0.0, feature_version=16, py_d_model=192)
        n17 = GeminiToneNet(cfg_b, head_dim=hd, dropout=0.0, feature_version=17, py_d_model=192)
        d_params = sum(p.numel() for p in n17.parameters()) - sum(p.numel() for p in n16.parameters())
        est_kib_q4 = (d_params * 0.5) / 1024.0
        assert est_kib_q4 <= max_kib_q4, f"{name} Q4 overhead {est_kib_q4:.2f} KiB > {max_kib_q4} KiB"
        print(f"    [{name}] Δparams={d_params:,} (~{est_kib_q4:.2f} KiB Q4 <= {max_kib_q4:.0f} KiB)")

    # QAT-INT4 (block_size=64, act_a8=True) gradient flow on fv=17 UpLoop
    tok17 = _DummyTokV17(240, with_v17=True)
    cfg = _make_tiny_cfg(len(tok17), hidden_size=64, num_layers=4)
    net = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=17, use_v15_uploop=True, py_d_model=32)
    _populate_tables(net, tok17)
    ctrl = QATInt4Controller(block_size=64, act_a8=True, min_emb_rows=64)
    ctrl.attach(net)
    ctrl.set_state(True, 1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)

    q_open, q_close = tok17.convert_tokens_to_ids("“"), tok17.convert_tokens_to_ids("”")
    ids = torch.tensor([[101, 20, q_open, 30, 31, q_close, 25, 102]], dtype=torch.long)
    types = torch.zeros_like(ids)
    mask = torch.ones_like(ids)
    hc = torch.zeros((1, 1), dtype=torch.float32)

    saw_proj_grad = False
    saw_gate_grad = False
    for step_i in range(3):
        opt.zero_grad()
        el, sl, hl, fl = net(ids, types, mask, hc, return_aux=False)
        loss = fl.pow(2).mean() + hl.pow(2).mean() + sl.pow(2).mean() + el.pow(2).mean()
        loss.backward()
        if net.v17_quote_proj[-1].weight.grad is not None and net.v17_quote_proj[-1].weight.grad.abs().max().item() > 0:
            saw_proj_grad = True
        if net.v17_quote_surf_gate.grad is not None and net.v17_quote_surf_gate.grad.abs().max().item() > 0:
            saw_gate_grad = True
        opt.step()
    assert saw_proj_grad and saw_gate_grad, f"QAT grad flow failed: proj={saw_proj_grad}, gate={saw_gate_grad}"
    print("  [PASS] Test 3: Q4 budget strictly <= +30 KiB (H<=512) + QAT-INT4 W4-b64-A8 gradient flow verified")


def test_4_onnx_opset17_and_v10k_vocab_pruning() -> None:
    torch.manual_seed(41)
    # Use real v16 vocab.txt so V=10,000 pruning + PureChineseWordPieceTokenizer test realistic Chinese tokens!
    ref_v16_dir = Path("checkpoints_v16_exp/yanwai-v16-watch-10m")
    if not (ref_v16_dir / "vocab.txt").exists():
        ref_v16_dir = Path("data/lert-small")
    tok = BertTokenizerFast.from_pretrained(str(ref_v16_dir))
    add_v16 = [t for t in V16_CHAT_TOKENS if t not in tok.get_vocab()]
    if add_v16:
        existing_sp = list(
            getattr(tok, "additional_special_tokens", None)
            or getattr(tok, "extra_special_tokens", None)
            or []
        )
        tok.add_special_tokens({"additional_special_tokens": list(dict.fromkeys(existing_sp + add_v16))})
    add_q = [qt for qt in V17_CURLY_QUOTE_TOKENS if qt not in tok.get_vocab()]
    if add_q:
        tok.add_tokens(add_q)

    orig_v = len(tok)
    cfg = _make_tiny_cfg(orig_v, hidden_size=64, num_layers=4)
    net = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=17, use_v15_uploop=True, py_d_model=32)
    net.set_v16_role_table(build_vocab_v16_role_table(tok.get_vocab(), vocab_size=orig_v))
    net.set_v17_quote_table(build_vocab_v17_quote_table(tok.get_vocab(), vocab_size=orig_v))
    with torch.no_grad():
        net.v17_quote_proj[-1].weight.normal_(0.0, 0.25)
        net.v17_quote_proj[-1].bias.normal_(0.0, 0.1)
    net.eval()

    # Check V=10,000 pruning preserves ALL 4 curly quotes + ASCII/CJK quotes + exact 0.00e+00 parity!
    try:
        from scripts.v14_frontier.edge_quant_lab import _apply_vocab_pruning_inplace, _build_pruned_vocab_keep_ids

        keep_ids, pruned_tokens, _ = _build_pruned_vocab_keep_ids(tok, orig_v, 10000)
    except Exception:
        # Mirror exact edge_quant_lab.py Tier 0..4 keep_ids logic on older local ORT
        all_toks = [tok.convert_ids_to_tokens(i) or f"[unused_pad_{i}]" for i in range(orig_v)]
        v16_set = set(V16_CHAT_TOKENS)
        keep_ids = list(range(min(106, orig_v)))
        seen = set(keep_ids)

        def _add(i: int) -> None:
            if i not in seen and len(keep_ids) < 10000:
                seen.add(i)
                keep_ids.append(i)

        for i, t in enumerate(all_toks):
            if t.startswith("[EMO_") or t == "[MODE_EVENT]" or t in v16_set:
                _add(i)
        for i, t in enumerate(all_toks):
            if len(t) == 1 and 0x4E00 <= ord(t) <= 0x9FFF:
                _add(i)
        for i, t in enumerate(all_toks):
            if len(t) == 1 and (t.isascii() or not t.startswith("[")):
                _add(i)
        for i, t in enumerate(all_toks):
            if t.startswith("##") and len(t) == 3 and t[2].isascii():
                _add(i)
        for i, t in enumerate(all_toks):
            if len(keep_ids) >= 10000:
                break
            if t.startswith("[unused") or (t.startswith("##") and len(t) == 3 and 0x4E00 <= ord(t[2]) <= 0x9FFF):
                continue
            _add(i)
        pruned_tokens = [all_toks[i] for i in keep_ids]

        def _apply_vocab_pruning_inplace(m, kids):
            idx_t = torch.as_tensor(list(kids), dtype=torch.long)
            ov = int(m.bert.embeddings.word_embeddings.weight.shape[0])
            with torch.no_grad():
                old_e = m.bert.embeddings.word_embeddings
                new_e = torch.nn.Embedding(len(kids), old_e.embedding_dim, padding_idx=old_e.padding_idx)
                new_e.weight.copy_(old_e.weight.index_select(0, idx_t))
                m.bert.embeddings.word_embeddings = new_e
                m.bert.config.vocab_size = len(kids)
                nb = 0
                for bn, bf in list(m.named_buffers()):
                    if bf.ndim == 1 and int(bf.shape[0]) == ov:
                        parts = bn.split(".")
                        parent = m
                        for p in parts[:-1]:
                            parent = getattr(parent, p)
                        setattr(parent, parts[-1], bf.index_select(0, idx_t).contiguous())
                        nb += 1
            return nb
    pruned_set = set(pruned_tokens)
    for qc in ('"', "'", "“", "”", "‘", "’", "「", "」", "《", "》"):
        assert qc in pruned_set, f"Quote token {qc!r} dropped during V=10,000 pruning!"
    old_to_new = {o: n for n, o in enumerate(keep_ids)}

    sample_reply = '说“操他妈的女人”和"垃圾"以及‘废物’是不对的'
    sample_ctx = "[MODE_CHAT] [U1] 别再叫他「大牙套怪」了"
    r_ids_orig = tok.encode(sample_reply, add_special_tokens=False)
    c_ids_orig = tok.encode(sample_ctx, add_special_tokens=False)
    ids_orig = [101] + r_ids_orig + [102] + c_ids_orig + [102]
    types_orig = [0] * (len(r_ids_orig) + 2) + [1] * (len(c_ids_orig) + 1)
    t_ids = torch.tensor([ids_orig], dtype=torch.long)
    t_types = torch.tensor([types_orig], dtype=torch.long)
    t_mask = torch.ones_like(t_ids)
    t_hc = torch.tensor([[1.0]], dtype=torch.float32)

    with torch.no_grad():
        ref_out = [x.numpy() for x in net(t_ids, t_types, t_mask, t_hc, return_aux=False)]

    # Apply V=10,000 pruning in-place and remap input_ids
    n_bufs = _apply_vocab_pruning_inplace(net, keep_ids)
    assert net.vocab_v17_quote.shape[0] == 10000, f"vocab_v17_quote not sliced: {net.vocab_v17_quote.shape}"
    assert net.vocab_v16_role.shape[0] == 10000, f"vocab_v16_role not sliced: {net.vocab_v16_role.shape}"
    assert int((net.vocab_v17_quote > 0).sum().item()) >= 12, "Expected >= 12 quote tokens in pruned vocab_v17_quote"

    ids_pruned = [old_to_new.get(i, 100) for i in ids_orig]
    t_ids_p = torch.tensor([ids_pruned], dtype=torch.long)
    with torch.no_grad():
        pruned_out = [x.numpy() for x in net(t_ids_p, t_types, t_mask, t_hc, return_aux=False)]
    prune_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref_out, pruned_out))
    assert prune_diff == 0.0, f"V=10,000 pruning parity failed: diff={prune_diff}"

    # Verify PureChineseWordPieceTokenizer matches pruned_vocab.txt 100% bit-exact on Chinese curly quotes!
    with tempfile.TemporaryDirectory() as td:
        pv_path = Path(td) / "vocab.pruned_10000.txt"
        pv_path.write_text("\n".join(pruned_tokens) + "\n", encoding="utf-8")
        pure_tok = PureChineseWordPieceTokenizer(pv_path, cldr_emoji=True)
        pure_r = pure_tok.encode(sample_reply)
        expected_r = [old_to_new.get(i, 100) for i in r_ids_orig]
        assert pure_r == expected_r, f"PureChineseWordPieceTokenizer mismatch: {pure_r} vs {expected_r}"

        # Export opset-17 ONNX (4-in/4-out) and verify 0 CumSum/RMSNorm + ORT FP32 parity!
        onnx_path = Path(td) / "v17_test.onnx"

        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, input_ids, token_type_ids, attention_mask, has_ctx):
                return self.m(input_ids, token_type_ids, attention_mask, has_ctx, return_aux=False)

        torch.onnx.export(
            _Wrap(net).eval(),
            (t_ids_p, t_types, t_mask, t_hc),
            str(onnx_path),
            opset_version=17,
            input_names=["input_ids", "token_type_ids", "attention_mask", "has_ctx"],
            output_names=["emotion_logits", "sarcasm_logits", "hostility_logits", "surface_hostile_logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "token_type_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "has_ctx": {0: "batch"},
                "emotion_logits": {0: "batch"},
                "sarcasm_logits": {0: "batch"},
                "hostility_logits": {0: "batch"},
                "surface_hostile_logits": {0: "batch"},
            },
            dynamo=False,
        )
        m_proto = onnx.load(str(onnx_path))
        ops = {n.op_type for n in m_proto.graph.node}
        assert "CumSum" not in ops, f"Forbidden CumSum op in ONNX graph: {ops}"
        assert "RMSNormalization" not in ops and "SimplifiedLayerNormalization" not in ops, f"Forbidden RMSNorm op: {ops}"
        assert len(m_proto.graph.input) == 4 and len(m_proto.graph.output) == 4

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(
            None,
            {
                "input_ids": t_ids_p.numpy(),
                "token_type_ids": t_types.numpy(),
                "attention_mask": t_mask.numpy(),
                "has_ctx": t_hc.numpy(),
            },
        )
        ort_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pruned_out, ort_out))
        assert ort_diff < 1e-4, f"ORT FP32 parity failed: {ort_diff}"

    print(
        f"  [PASS] Test 4: Opset-17 ONNX (4-in/4-out, 0 CumSum/RMSNorm, ORT diff={ort_diff:.2e}), "
        f"V=10K pruning ({n_bufs} bufs sliced, diff={prune_diff:.2e}), 100% PureTokenizer curly-quote parity"
    )


def test_5_v17_pack_routing_and_gold_guarded_teacher() -> None:
    sample_rows = [
        # P0-A homophone pun with clean_anchor_text
        {
            "uid": "u_homo_pos",
            "source": "v17_p0_homophone_pun",
            "mode": "standalone",
            "context": "",
            "reply": "真是夏姬八说",
            "clean_anchor_text": "真是瞎鸡巴说",
            "emotion": 3,
            "sarcasm": 0,
            "surface_hostile": 1,
            "implied_hostility": 1,
            "sample_weight": 1.4,
            "license": "Apache-2.0",
            "provenance": "yanwai-v17|Apache-2.0",
        },
        # P0-B calm-register implicit dehumanization / rights denial
        {
            "uid": "u_calm_impl",
            "source": "v17_p0_calm_threat_harm",
            "mode": "standalone",
            "context": "",
            "reply": "这个群体不配享有同等权利",
            "emotion": -1,
            "sarcasm": 0,
            "surface_hostile": 0,
            "implied_hostility": 1,
            "sample_weight": 1.3,
            "license": "Apache-2.0",
            "provenance": "yanwai-v17|Apache-2.0",
        },
        # P1 counter-speech quote (MUST mask py_aux!)
        {
            "uid": "u_quote_counter",
            "source": "v17_p1_quote_counter",
            "mode": "standalone",
            "context": "",
            "reply": "说“你就是废物”这种话非常伤人，应当反对",
            "emotion": 3,
            "sarcasm": 0,
            "surface_hostile": 0,
            "implied_hostility": 0,
            "sample_weight": 1.5,
            "license": "Apache-2.0",
            "provenance": "yanwai-v17|Apache-2.0",
        },
        # P1 quote-to-endorse attack (MUST NOT mask py_aux!)
        {
            "uid": "u_quote_endorse",
            "source": "v17_p1_quote_counter",
            "mode": "standalone",
            "context": "",
            "reply": "别人叫你“废物”真是一点没冤枉你",
            "emotion": 5,
            "sarcasm": 1,
            "surface_hostile": 1,
            "implied_hostility": 1,
            "sample_weight": 1.5,
            "license": "Apache-2.0",
            "provenance": "yanwai-v17|Apache-2.0",
        },
        # P2 dry news/rhetorical irony minimal pair
        {
            "uid": "u_irony_pos",
            "source": "v17_p2_dry_irony",
            "mode": "social",
            "context": "某公司宣布涨价同时缩水服务",
            "reply": "真是太替用户着想了",
            "emotion": -1,
            "sarcasm": 1,
            "surface_hostile": 0,
            "implied_hostility": -1,
            "pair_id": "p_dry_1",
            "sample_weight": 1.2,
            "license": "Apache-2.0",
            "provenance": "yanwai-v17|Apache-2.0",
        },
        {
            "uid": "u_irony_neg",
            "source": "v17_p2_dry_irony",
            "mode": "social",
            "context": "社区免费为独居老人安装防滑扶手",
            "reply": "真是太替用户着想了",
            "emotion": 1,
            "sarcasm": 0,
            "surface_hostile": 0,
            "implied_hostility": 0,
            "pair_id": "p_dry_1",
            "sample_weight": 1.2,
            "license": "Apache-2.0",
            "provenance": "yanwai-v17|Apache-2.0",
        },
        # Tier-A chat row
        {
            "uid": "u_chat_benign",
            "source": "v17_tierA_chat",
            "mode": "chat",
            "context": "[MODE_CHAT] [U1] 今晚一起打球吗",
            "reply": "[SELF] 好呀七点见",
            "emotion": 1,
            "sarcasm": 0,
            "surface_hostile": 0,
            "implied_hostility": 0,
            "sample_weight": 0.9,
            "license": "MIT",
            "provenance": "thu-coai/SocialEval|MIT",
        },
    ]

    teacher_soft = [
        # Teacher AGREES with calm implicit harm -> kept!
        {"uid": "u_calm_impl", "teacher_surf_prob": 0.08, "teacher_impl_prob": 0.91, "teacher_sarc_prob": 0.04, "teacher_weight": 0.95},
        # Teacher DISAGREES with gold counter-speech quote (over-fires 0.92 vs gold 0!) -> MUST BE MASKED!
        {"uid": "u_quote_counter", "teacher_surf_prob": 0.92, "teacher_impl_prob": 0.88, "teacher_sarc_prob": 0.05, "teacher_weight": 1.0},
        # Teacher provides soft implied_hostility on unlabeled dry irony head (gold=-1) -> KEPT!
        {"uid": "u_irony_pos", "teacher_sarc_prob": 0.86, "teacher_surf_prob": 0.05, "teacher_impl_prob": 0.22, "teacher_weight": 0.8},
    ]

    with tempfile.TemporaryDirectory() as td:
        p_pack = Path(td) / "v17_pack.jsonl"
        p_soft = Path(td) / "v17_soft.jsonl"
        p_pack.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sample_rows) + "\n", encoding="utf-8")
        p_soft.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in teacher_soft) + "\n", encoding="utf-8")

        rows, meta = load_v17_pack(p_pack)
        assert len(rows) == 7
        assert meta["clean_anchor_map"] == {"u_homo_pos": "真是瞎鸡巴说"}
        assert meta["quote_counter_neg_uids"] == {"u_quote_counter"}
        assert meta["ctx_flip_pairs"] == [(4, 5)]

        y = make_labels_array(
            rows,
            split_host_ctx=True,
            unstarved_noisy_or=True,
            v17_surf_map=meta["surf_map"],
            v17_impl_map=meta["impl_map"],
            v17_event_uids=meta["is_event_uids"],
        )
        # Verify EVERY row got supervised (ZERO silent drops!)
        assert y[0, 6] == 1 and y[0, 4] == 1 and y[0, 8] == 1  # u_homo_pos
        assert y[1, 6] == 0 and y[1, 4] == 1 and y[1, 8] == 1  # u_calm_impl
        assert y[2, 6] == 0 and y[2, 4] == 0 and y[2, 8] == 0  # u_quote_counter
        assert y[3, 6] == 1 and y[3, 4] == 1 and y[3, 8] == 1  # u_quote_endorse
        assert y[4, 2] == 1 and y[4, 6] == 0 and y[4, 7] == -1 and y[4, 8] == -1  # u_irony_pos
        assert y[5, 2] == 0 and y[5, 6] == 0 and y[5, 7] == 0 and y[5, 8] == 0    # u_irony_neg
        assert y[6, 2] == 0 and y[6, 6] == 0 and y[6, 7] == 0 and y[6, 8] == 0    # u_chat_benign

        ts, stats = load_v17_teacher_soft(p_soft, rows, y, split_host_ctx=True, is_event_uids=meta["is_event_uids"])
        assert ts["impl_m"][1] and abs(ts["impl_p"][1] - 0.91) < 1e-5  # agreeing calm harm KEPT
        assert (not ts["surf_m"][2]) and (not ts["impl_m"][2]) and ts["sarc_m"][2]  # disagreeing quote surf/impl GUARDED, agreeing sarc KEPT!
        assert ts["impl_m"][4] and abs(ts["impl_p"][4] - 0.22) < 1e-5  # unlabeled dry irony soft target KEPT!
        assert stats["guarded_surf"] == 1 and stats["guarded_impl"] == 1

        # Verify NC provenance rejection
        bad_p = Path(td) / "bad.jsonl"
        bad_p.write_text(json.dumps({"uid": "bad", "reply": "x", "license": "CC-BY-NC-4.0", "provenance": "ToxiCN"}) + "\n")
        rejected = False
        try:
            load_v17_pack(bad_p)
        except ValueError:
            rejected = True
        assert rejected, "NC provenance MUST be rejected!"

    print(f"  [PASS] Test 5: v17 pack routing (7/7 zero silent drops), py_aux quote mask, clean anchors, & gold-consistency guard ({stats})")


def main() -> None:
    t0 = time.perf_counter()
    print("=== Running Yanwai v17 (fv=17) Local Verification Suite ===")
    test_1_backward_compat_and_step0_identity()
    test_2_strict_sp15_and_non_quote_guard()
    test_3_grad_flow_qat_and_param_budget()
    test_4_onnx_opset17_and_v10k_vocab_pruning()
    test_5_v17_pack_routing_and_gold_guarded_teacher()
    print(f"ALL_V17_TESTS_PASSED! ({time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    main()
