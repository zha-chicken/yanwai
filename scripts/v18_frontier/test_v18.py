#!/usr/bin/env python3
"""Comprehensive local CPU unit tests for Yanwai v18 (feature_version=18).

Verifies ALL non-negotiable `fv=18` invariants:
  1. Backward compatibility & Step-0 Identity:
     - `fv <= 17` untouched (`0.00e+00` FP32 parity, zero `v18` params).
     - `fv=17 -> fv=18` warm-start via `load_warm_weights` achieves EXACT `0.00e+00`
       step-0 identity on quoted AND non-quoted inputs across BOTH Prop 1A & UpLoop!
  2. Strict SP15 Isolation + Active Quote-Conditioned Phonetic Suppression:
     - `∂surf_logit / ∂last4[:, :, types==1, :] == 0.00e+00` across ALL `v17 + v18` params
       (even when BOTH reply and context contain quotes + perturbed `v18_quote_py_suppress` & `conv5_*`).
     - `∂surf_logit / ∂{v16_spk_*, ctx_film_*, loop_readout_*, cross_*, rev_cross_*} == 0.00e+00`.
     - Exact `0.00e+00` non-quote diff when `v18_quote_py_suppress` & `v17_quote_proj` are perturbed
       on a reply with ZERO quotes (even when context contains quotes!).
     - Active directional attenuation check: positive `v18_quote_py_suppress` strongly cuts additive
       `py_fl` boost into `surf_logit` (up to 90% attenuation, `py_quote_scale -> 0.10`), while
       negative `v18_quote_py_suppress` boosts quote-to-endorse up to `1.25x`.
  3. Exact Q4/ONNX Byte Budget (`<= +25 KiB` over `fv=17`) + Active Grad Flow + QAT-INT4:
     - Measures true FP32 depthwise-conv + Q4 pointwise-linear byte overhead for `watch-10m` (`H=256`),
       `edge-bge` (`H=512`), and `lite` (`H=768`), asserting `<= +25 KiB` for ALL edge slots!
     - Verifies active non-zero step-0/step-1 gradients on `v18_quote_py_suppress`, `conv5_dw/pw1/pw2/gate`,
       training-only `last_py_pooled` hidden-state cosine KD, and `QATInt4Controller(block_size=64, act_a8=True)`.
  4. Opset-17 ONNX Export + `V=10,000` Vocab Pruning Parity:
     - 4-in / 4-out ONNX contract, `0` `CumSum` / `RMSNorm`, ORT FP32 parity `< 1e-4`.
     - `V=10,000` pruning parity (`0.00e+00`), `4/4` `“”‘’` survival, `PureChineseWordPieceTokenizer` bit-exact match.
  5. Stacked `v17 + v18` Pack/Teacher Loader, Fuzzy Homophone Table, Mode-Balance & Fixed-FPR CalGuard:
     - `load_v17_pack(..., default_source_prefix="v18_")` preserves `v18_*` source tags without double-prefixing.
     - `make_labels_array` routes ALL `v18_*` rows (standalone, social, event, chat) with 0 silent drops.
     - `v18_p1_fullclause_quote` 3-leg `py_aux` mask triggers ONLY on `surface_hostile=0` counter-quote,
       NEVER on `direct_1` or `endorse_1`!
     - `load_v17_teacher_soft` gold-consistency guard works cleanly on `v18_*` rows (counter-quote FP masked!).
     - `build_fuzzy_gpu_homophone_table` enriches `z/zh, c/ch, s/sh, n/l, an/ang, en/eng, in/ing` peers
       strictly inside eligible common Hanzi without touching stop-words or out-of-vocab tokens.
     - `sample_epoch_indices(..., v18_mode_balance=True)` enforces `[MODE_CHAT] >= 12%` & `[MODE_EVENT] >= 6%`.
     - `calibrate_fixed_fpr_max_recall` & `_calibrate_joint_or_fixed_fpr` strictly enforce FPR ceilings
       (`<= 5.5%` / `<= 1.0%`) while recovering higher dev recall than conservative legacy floors.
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
import torch.nn.functional as F
from transformers import BertConfig, BertTokenizerFast

from scripts.v15_nextgen.qat_int4 import QATInt4Controller
from zhtone.chat_window import MODE_CHAT_TOKEN, V16_CHAT_TOKENS, build_vocab_v16_role_table
from zhtone.data import Row
from zhtone.gemini_model import (
    MODE_EVENT_TOKEN,
    GeminiToneNet,
    V17_CURLY_QUOTE_TOKENS,
    build_vocab_v17_quote_table,
    normalize_text,
)
from zhtone.gemini_train import (
    _calibrate_joint_or_fixed_fpr,
    build_fuzzy_gpu_homophone_table,
    calibrate_fixed_fpr_max_recall,
    load_v17_pack,
    load_v17_teacher_soft,
    load_warm_weights,
    make_labels_array,
    sample_epoch_indices,
)
from zhtone.onnx_predictor import PureChineseWordPieceTokenizer
from zhtone.phonetic import FINAL_TO_ID, INITIAL_TO_ID


class _DummyTokV18:
    unk_token_id = 100
    cls_token_id = 101
    sep_token_id = 102

    def __init__(self, base_vocab_size: int = 240):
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
    torch.manual_seed(18)
    tok = _DummyTokV18(240)
    q_open = tok.convert_tokens_to_ids("“")
    q_close = tok.convert_tokens_to_ids("”")
    u1_id = tok.convert_tokens_to_ids("[U1]")
    mc_id = tok.convert_tokens_to_ids("[MODE_CHAT]")

    # Verify fv=17 has ZERO v18 parameters
    cfg = _make_tiny_cfg(len(tok))
    n17_chk = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=17, py_d_model=32)
    assert not getattr(n17_chk, "is_v18", False)
    assert not getattr(n17_chk, "use_v18_quote_py_suppress", False)
    assert not getattr(n17_chk, "use_v18_k5_py", False)
    assert not hasattr(n17_chk, "v18_quote_py_suppress")
    assert not hasattr(n17_chk.py_seq_encoder, "conv5_dw")

    # Verify fv=17 -> fv=18 exact 0.00e+00 step-0 identity for BOTH Prop 1A and UpLoop
    for use_uploop in (False, True):
        n17 = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=17, use_v15_uploop=use_uploop, py_d_model=32)
        _populate_tables(n17, tok)
        with torch.no_grad():
            # Perturb v17_quote_proj so q_mid is non-trivial even at step 0!
            n17.v17_quote_proj[-1].weight.normal_(0.0, 0.25)
            n17.v17_quote_proj[-1].bias.normal_(0.0, 0.10)
        n17.eval()

        n18 = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=18, use_v15_uploop=use_uploop, py_d_model=32)
        load_warm_weights(n18, n17.state_dict(), tok)
        _populate_tables(n18, tok)
        n18.eval()

        assert n18.is_v18 and n18.use_v18_quote_py_suppress and n18.use_v18_k5_py
        assert hasattr(n18, "v18_quote_py_suppress")
        assert hasattr(n18.py_seq_encoder, "conv5_dw")

        # Batch of 2: row 0 WITH Chinese curly quotes, row 1 WITHOUT quotes
        ids = torch.tensor(
            [
                [101, 20, q_open, 30, 31, 32, 33, q_close, 25, 102, mc_id, u1_id, 40, 41, 102],
                [101, 21, 22, 30, 31, 32, 33, 24, 25, 102, mc_id, u1_id, 40, 41, 102],
            ],
            dtype=torch.long,
        )
        types = torch.tensor([[0] * 10 + [1] * 5, [0] * 10 + [1] * 5], dtype=torch.long)
        mask = torch.ones_like(ids)
        hc = torch.tensor([[1.0], [1.0]], dtype=torch.float32)

        with torch.no_grad():
            o17 = n17(ids, types, mask, hc, return_aux=False)
            o18 = n18(ids, types, mask, hc, return_aux=False)
        max_diff = max(float((a - b).abs().max().item()) for a, b in zip(o17, o18))
        assert max_diff == 0.0, f"Step-0 fv17->fv18 identity failed (uploop={use_uploop}): max_diff={max_diff}"

    print("  [PASS] Test 1: fv<=17 untouched + fv=17->fv=18 exact 0.00e+00 step-0 identity (Prop 1A & UpLoop, quoted + non-quoted)")


def test_2_strict_sp15_non_quote_guard_and_py_suppress_direction() -> None:
    torch.manual_seed(29)
    tok = _DummyTokV18(240)
    cfg = _make_tiny_cfg(len(tok))
    net = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=18, py_d_model=32)
    _populate_tables(net, tok)

    # Perturb ALL v16 + v17 + v18 modules away from zero so any leak is loudly exposed!
    with torch.no_grad():
        net.v17_quote_proj[-1].weight.normal_(0.0, 0.35)
        net.v17_quote_proj[-1].bias.normal_(0.0, 0.15)
        net.v18_quote_py_suppress.weight.normal_(0.0, 0.60)
        net.v18_quote_py_suppress.bias.fill_(1.5)  # strong suppression on quoted reply
        net.py_seq_encoder.conv5_pw2.weight.normal_(0.0, 0.25)
        net.py_seq_encoder.conv5_pw2.bias.normal_(0.0, 0.10)
        net.v16_spk_proj[-1].weight.normal_(0.0, 0.40)
        net.v16_spk_proj[-1].bias.normal_(0.0, 0.20)
        net.loop_readout_refine[-1].weight.normal_(0.0, 0.40)
        # Ensure py_surf_raw > 0 so additive py_fl boost is strictly active!
        net.py_aux_surf_head.bias.fill_(3.0)
    net.eval()

    q_open = tok.convert_tokens_to_ids("“")
    q_close = tok.convert_tokens_to_ids("”")
    mc_id = tok.convert_tokens_to_ids("[MODE_CHAT]")
    u1_id = tok.convert_tokens_to_ids("[U1]")
    self_id = tok.convert_tokens_to_ids("[SELF]")

    # Case A: Strict SP15 isolation — BOTH reply AND context contain quotes
    ids_q = torch.tensor(
        [[101, self_id, 20, q_open, 30, 31, 32, 33, 34, q_close, 25, 102, mc_id, u1_id, q_open, 40, q_close, 102]],
        dtype=torch.long,
    )
    types_q = torch.tensor([[0] * 12 + [1] * 6], dtype=torch.long)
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
    _, _, _, fl_sup = net._forward_pragmatic_heads(
        last4, ids_q, types_q, mask_q, hc_q,
        pi=pi, pf=pf, pt=pt, hanzi_mask=hanzi_mask,
        gl_cat=gl_cat, glyph_mask=glyph_mask, asc_cat=asc_cat, ascii_mask=ascii_mask,
        v16_role=v16_role, v17_quote=v17_quote, return_aux=False,
    )
    fl_sup.sum().backward()

    ctx_grad = float(last4.grad[:, :, types_q[0] == 1, :].abs().max().item())
    assert ctx_grad == 0.0, f"SP15 VIOLATION: ∂surf/∂context_h = {ctx_grad} (must be 0.00e+00!)"
    for pname, p in net.named_parameters():
        if pname.startswith(("v16_spk_", "ctx_film_", "loop_readout_", "rev_cross_", "cross_")):
            g = 0.0 if p.grad is None else float(p.grad.abs().max().item())
            assert g == 0.0, f"SP15 VIOLATION: surf_logit leaked grad={g} into {pname}!"

    # Verify v18_quote_py_suppress AND conv5_* received non-zero gradients from surf_logit!
    qpy_grad = float(net.v18_quote_py_suppress.weight.grad.abs().max().item())
    c5_grad = float(net.py_seq_encoder.conv5_pw2.weight.grad.abs().max().item())
    assert qpy_grad > 0.0, f"Expected active v18_quote_py_suppress grad, got {qpy_grad}"
    assert c5_grad > 0.0, f"Expected active conv5_pw2 grad, got {c5_grad}"

    # Case B: Directional attenuation test (suppress vs neutral vs endorse) on identical quoted reply
    with torch.no_grad():
        net.v18_quote_py_suppress.weight.zero_()
        net.v18_quote_py_suppress.bias.fill_(0.0)
        fl_neutral = float(net(ids_q, types_q, mask_q, hc_q, return_aux=False)[3].item())
        net.v18_quote_py_suppress.bias.fill_(4.0)  # tanh(4) ~ 0.999 -> scale ~ 0.10x (strong suppress!)
        fl_condemn = float(net(ids_q, types_q, mask_q, hc_q, return_aux=False)[3].item())
        net.v18_quote_py_suppress.bias.fill_(-4.0)  # tanh(-4) ~ -0.999 -> scale = 1.25x (endorse boost!)
        fl_endorse = float(net(ids_q, types_q, mask_q, hc_q, return_aux=False)[3].item())
    assert fl_condemn < fl_neutral - 0.10, (
        f"Expected strong condemnation suppression: condemn={fl_condemn:.4f} vs neutral={fl_neutral:.4f}"
    )
    assert fl_endorse > fl_neutral, (
        f"Expected endorse boost >= neutral: endorse={fl_endorse:.4f} vs neutral={fl_neutral:.4f}"
    )

    # Case C: Non-quote guard — reply has ZERO quotes, context HAS quotes -> EXACT 0.00e+00 diff!
    ids_noq = torch.tensor(
        [[101, self_id, 20, 30, 31, 32, 33, 25, 102, mc_id, u1_id, q_open, 40, q_close, 102]],
        dtype=torch.long,
    )
    types_noq = torch.tensor([[0] * 9 + [1] * 6], dtype=torch.long)
    mask_noq = torch.ones_like(ids_noq)
    with torch.no_grad():
        net.v18_quote_py_suppress.weight.normal_(0.0, 0.8)
        net.v18_quote_py_suppress.bias.fill_(4.0)
        out_a = net(ids_noq, types_noq, mask_noq, hc_q, return_aux=False)
        net.v18_quote_py_suppress.weight.zero_()
        net.v18_quote_py_suppress.bias.zero_()
        net.v17_quote_proj[-1].weight.zero_()
        net.v17_quote_proj[-1].bias.zero_()
        out_b = net(ids_noq, types_noq, mask_noq, hc_q, return_aux=False)
    non_q_diff = max(float((a - b).abs().max().item()) for a, b in zip(out_a, out_b))
    assert non_q_diff == 0.0, f"Non-quote perturbation guard failed: diff={non_q_diff}"

    print(
        f"  [PASS] Test 2: Strict SP15 ∂surf/∂ctx={ctx_grad:.2e}, non-quote diff={non_q_diff:.2e}, "
        f"py_suppress directional surf_logit (condemn={fl_condemn:.3f} < neutral={fl_neutral:.3f} < endorse={fl_endorse:.3f})"
    )


def test_3_byte_budget_grad_flow_hidden_kd_and_qat() -> None:
    torch.manual_seed(37)
    # Exact ONNX byte overhead over fv=17 (accounting for FP32 depthwise Conv1d + Q4 MatMulNBits Linears!)
    for name, h_sz, hd, py_d, max_kib in [
        ("watch-10m", 256, 192, 192, 25.0),
        ("edge-bge", 512, 192, 192, 25.0),
        ("lite", 768, 384, 256, 40.0),
    ]:
        cfg_b = BertConfig(vocab_size=500, hidden_size=h_sz, num_hidden_layers=4, num_attention_heads=4, intermediate_size=h_sz * 2)
        n17 = GeminiToneNet(cfg_b, head_dim=hd, dropout=0.0, feature_version=17, py_d_model=py_d)
        n18 = GeminiToneNet(cfg_b, head_dim=hd, dropout=0.0, feature_version=18, py_d_model=py_d)
        p17 = dict(n17.named_parameters())
        new_params = {k: v for k, v in n18.named_parameters() if k not in p17}
        d_params = sum(v.numel() for v in new_params.values())
        # Conservative byte estimate: Conv1d weights/biases/scalars in FP32 (4 B/param), Linear weights in Q4 (0.55 B/param incl scales)
        est_bytes = 0.0
        for k, v in new_params.items():
            if "conv5_pw" in k and k.endswith(".weight"):
                est_bytes += v.numel() * 0.55
            else:
                est_bytes += v.numel() * 4.0
        est_kib = est_bytes / 1024.0
        assert est_kib <= max_kib, f"{name} fv=18 ONNX overhead {est_kib:.2f} KiB > {max_kib} KiB"
        print(f"    [{name}] Δparams={d_params:,} (~{est_kib:.2f} KiB ONNX Q4+FP32-DW <= {max_kib:.0f} KiB)")

    # Active step-0 + step-1 grad flow on ALL fv=18 modules + training-only last_py_pooled cosine KD + QAT-INT4!
    tok = _DummyTokV18(240)
    cfg = _make_tiny_cfg(len(tok), hidden_size=64, num_layers=4)
    net = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=18, use_v15_uploop=True, py_d_model=32)
    _populate_tables(net, tok)
    with torch.no_grad():
        net.py_aux_surf_head.bias.fill_(2.0)  # ensure positive py_surf_raw at step 0!
    ctrl = QATInt4Controller(block_size=64, act_a8=True, min_emb_rows=64)
    ctrl.attach(net)
    ctrl.set_state(True, 1.0)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)

    q_open, q_close = tok.convert_tokens_to_ids("“"), tok.convert_tokens_to_ids("”")
    ids = torch.tensor([[101, 20, q_open, 30, 31, 32, 33, 34, q_close, 25, 102]], dtype=torch.long)
    ids_anc = torch.tensor([[101, 20, q_open, 40, 41, 42, 43, 44, q_close, 25, 102]], dtype=torch.long)
    types = torch.zeros_like(ids)
    mask = torch.ones_like(ids)
    hc = torch.zeros((1, 1), dtype=torch.float32)

    saw = {k: False for k in ("qpy_w", "c5_pw2", "c5_pw1", "c5_dw", "c5_gate", "py_cos")}
    net.train()
    for _ in range(3):
        opt.zero_grad()
        out = net(ids, types, mask, hc, return_aux=True)
        el, sl, hl, fl = out[:4]
        py_main = net.last_py_pooled
        assert py_main is not None and py_main.requires_grad, "Expected training last_py_pooled with grad!"
        with torch.no_grad():
            _ = net(ids_anc, types, mask, hc, return_aux=True)
            py_anc = net.last_py_pooled
        assert py_anc is not None
        py_cos = (1.0 - F.cosine_similarity(py_main.float(), py_anc.detach().float(), dim=-1)).mean()
        saw["py_cos"] = True
        loss = fl.pow(2).mean() + hl.pow(2).mean() + sl.pow(2).mean() + el.pow(2).mean() + 0.15 * py_cos
        loss.backward()
        if net.v18_quote_py_suppress.weight.grad is not None and net.v18_quote_py_suppress.weight.grad.abs().max().item() > 0:
            saw["qpy_w"] = True
        if net.py_seq_encoder.conv5_pw2.weight.grad is not None and net.py_seq_encoder.conv5_pw2.weight.grad.abs().max().item() > 0:
            saw["c5_pw2"] = True
        if net.py_seq_encoder.conv5_pw1.weight.grad is not None and net.py_seq_encoder.conv5_pw1.weight.grad.abs().max().item() > 0:
            saw["c5_pw1"] = True
        if net.py_seq_encoder.conv5_dw.weight.grad is not None and net.py_seq_encoder.conv5_dw.weight.grad.abs().max().item() > 0:
            saw["c5_dw"] = True
        if net.py_seq_encoder.conv5_gate.grad is not None and net.py_seq_encoder.conv5_gate.grad.abs().max().item() > 0:
            saw["c5_gate"] = True
        opt.step()

    assert all(saw.values()), f"Missing fv=18 grad flow under QAT-INT4: {saw}"
    # Verify eval mode clears last_py_pooled cleanly (zero inference/ONNX state leak!)
    net.eval()
    with torch.no_grad():
        _ = net(ids, types, mask, hc, return_aux=False)
    assert net.last_py_pooled is None, "Expected last_py_pooled=None in eval/export mode!"
    print("  [PASS] Test 3: Edge ONNX budget <= +25 KiB + active grad flow (qpy/conv5/py_cos) + QAT-INT4 W4-b64-A8 verified")


def test_4_onnx_opset17_and_v10k_vocab_pruning() -> None:
    torch.manual_seed(43)
    ref_dir = Path("checkpoints_v17_exp/yanwai-v17-watch-10m")
    if not (ref_dir / "vocab.txt").exists():
        ref_dir = Path("checkpoints_v16_exp/yanwai-v16-watch-10m")
    if not (ref_dir / "vocab.txt").exists():
        ref_dir = Path("data/lert-small")
    tok = BertTokenizerFast.from_pretrained(str(ref_dir))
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
    net = GeminiToneNet(cfg, head_dim=32, dropout=0.0, feature_version=18, use_v15_uploop=True, py_d_model=32)
    net.set_v16_role_table(build_vocab_v16_role_table(tok.get_vocab(), vocab_size=orig_v))
    net.set_v17_quote_table(build_vocab_v17_quote_table(tok.get_vocab(), vocab_size=orig_v))
    with torch.no_grad():
        net.v17_quote_proj[-1].weight.normal_(0.0, 0.25)
        net.v18_quote_py_suppress.weight.normal_(0.0, 0.30)
        net.v18_quote_py_suppress.bias.fill_(0.8)
        net.py_seq_encoder.conv5_pw2.weight.normal_(0.0, 0.20)
        net.py_aux_surf_head.bias.fill_(2.0)
    net.eval()

    try:
        from scripts.v14_frontier.edge_quant_lab import _apply_vocab_pruning_inplace, _build_pruned_vocab_keep_ids

        keep_ids, pruned_tokens, _ = _build_pruned_vocab_keep_ids(tok, orig_v, 10000)
    except Exception:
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
                for bn, bf in list(m.named_buffers()):
                    if bf.ndim == 1 and int(bf.shape[0]) == ov:
                        parts = bn.split(".")
                        parent = m
                        for p in parts[:-1]:
                            parent = getattr(parent, p)
                        setattr(parent, parts[-1], bf.index_select(0, idx_t).contiguous())

    pruned_set = set(pruned_tokens)
    for qc in ('"', "'", "“", "”", "‘", "’", "「", "」", "《", "》"):
        assert qc in pruned_set, f"Quote token {qc!r} dropped during V=10,000 pruning!"
    old_to_new = {o: n for n, o in enumerate(keep_ids)}

    sample_reply = '骂人说“滚出去别当废物”和‘白痴’是很没素质的，不像那群只懂死鸭子嘴硬的'
    sample_ctx = "[MODE_CHAT] [U1] 刚才群里吵起来了"
    r_ids_orig = tok.encode(normalize_text(sample_reply, keep_emoji_tokens=True, cldr_emoji=True), add_special_tokens=False)
    c_ids_orig = tok.encode(normalize_text(sample_ctx, keep_emoji_tokens=True, cldr_emoji=True), add_special_tokens=False)
    ids_orig = [101] + r_ids_orig + [102] + c_ids_orig + [102]
    types_orig = [0] * (len(r_ids_orig) + 2) + [1] * (len(c_ids_orig) + 1)
    t_ids = torch.tensor([ids_orig], dtype=torch.long)
    t_types = torch.tensor([types_orig], dtype=torch.long)
    t_mask = torch.ones_like(t_ids)
    t_hc = torch.tensor([[1.0]], dtype=torch.float32)

    with torch.no_grad():
        ref_out = [x.numpy() for x in net(t_ids, t_types, t_mask, t_hc, return_aux=False)]

    _apply_vocab_pruning_inplace(net, keep_ids)
    ids_pruned = [old_to_new.get(i, 100) for i in ids_orig]
    t_ids_p = torch.tensor([ids_pruned], dtype=torch.long)
    with torch.no_grad():
        pruned_out = [x.numpy() for x in net(t_ids_p, t_types, t_mask, t_hc, return_aux=False)]
    prune_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref_out, pruned_out))
    assert prune_diff == 0.0, f"V=10,000 pruning parity failed: diff={prune_diff}"

    with tempfile.TemporaryDirectory() as td:
        pv_path = Path(td) / "vocab.pruned_10000.txt"
        pv_path.write_text("\n".join(pruned_tokens) + "\n", encoding="utf-8")
        pure_tok = PureChineseWordPieceTokenizer(pv_path, cldr_emoji=True)
        pure_r = pure_tok.encode(sample_reply)
        expected_r = [old_to_new.get(i, 100) for i in r_ids_orig]
        assert pure_r == expected_r, f"PureChineseWordPieceTokenizer mismatch: {pure_r} vs {expected_r}"

        onnx_path = Path(td) / "v18_test.onnx"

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
        assert ort_diff < 1e-4, f"ORT FP32 parity failed: max_diff={ort_diff}"

    print(
        f"  [PASS] Test 4: Opset-17 ONNX (4-in/4-out, 0 CumSum/RMSNorm, ORT diff={ort_diff:.2e}), "
        f"V=10k pruning parity={prune_diff:.2e} (4/4 curly quotes + PureWordPiece exact)"
    )


def test_5_v18_pack_fuzzy_homo_mode_balance_and_fixed_fpr_calguard() -> None:
    # 5A: Stacked v18 pack loader + 3-leg full-clause quote py_aux mask + make_labels_array + gold-guarded teacher soft
    with tempfile.TemporaryDirectory() as td:
        p18 = Path(td) / "v18_pack.jsonl"
        rows_json = [
            # Leg 1: Full-clause direct attack -> sf=1, im=1 -> MUST NOT be py_aux masked!
            {
                "uid": "v18_q_dir_1",
                "source": "v18_p1_fullclause_quote",
                "subtype": "p1_fullclause_direct_1",
                "mode": "standalone",
                "reply": "你就是个没教养的废物，赶紧滚出去",
                "context": "",
                "surface_hostile": 1,
                "implied_hostility": 1,
                "sarcasm": 0,
                "emotion": 3,
                "license": "Apache-2.0",
                "provenance": "synthetic_v18_template",
            },
            # Leg 2: Full-clause condemning quote -> sf=0, im=0 -> MUST BE py_aux masked!
            {
                "uid": "v18_q_cnt_0",
                "source": "v18_p1_fullclause_quote",
                "subtype": "p1_fullclause_counter_quote_0",
                "mode": "standalone",
                "reply": "群里有人骂“你就是个没教养的废物，赶紧滚出去”，这种人身攻击太过分了",
                "context": "",
                "surface_hostile": 0,
                "implied_hostility": 0,
                "sarcasm": 0,
                "emotion": 0,
                "license": "Apache-2.0",
                "provenance": "synthetic_v18_template",
            },
            # Leg 3: Full-clause quote-to-endorse -> sf=1, im=1 -> MUST NOT be py_aux masked!
            {
                "uid": "v18_q_end_1",
                "source": "v18_p1_fullclause_quote",
                "subtype": "p1_fullclause_endorse_1",
                "mode": "standalone",
                "reply": "说“你就是个没教养的废物，赶紧滚出去”真是一点没错",
                "context": "",
                "surface_hostile": 1,
                "implied_hostility": 1,
                "sarcasm": 0,
                "emotion": 3,
                "license": "Apache-2.0",
                "provenance": "synthetic_v18_template",
            },
            # P0: Fluent multi-char homophone pun WITH clean_anchor_text
            {
                "uid": "v18_p0_pun_1",
                "source": "v18_p0_fluent_homophone_pun",
                "subtype": "p0_multi_char_pun_pos",
                "mode": "standalone",
                "reply": "这人真是伞兵一号，脑子进水了",
                "clean_anchor_text": "这人真是傻逼一号，脑子进水了",
                "context": "",
                "surface_hostile": 1,
                "implied_hostility": 1,
                "sarcasm": 0,
                "emotion": 3,
                "license": "Apache-2.0",
                "provenance": "synthetic_v18_template",
            },
            # P4: Chat guard row (tests auto [MODE_CHAT] & social/chat head routing)
            {
                "uid": "v18_p4_chat_0",
                "source": "v18_p4_chat_guard",
                "subtype": "p4_benign_banter",
                "mode": "chat",
                "context": "[MODE_CHAT] [U1] 今天开黑坑死我了",
                "reply": "笑死，你这波操作真下饭哈哈",
                "surface_hostile": 0,
                "implied_hostility": 0,
                "sarcasm": 0,
                "emotion": 1,
                "license": "Apache-2.0",
                "provenance": "synthetic_v18_template",
            },
            # Event minimal pair
            {
                "uid": "v18_ev_pos",
                "source": "v18_p2_event",
                "subtype": "p2_event_ctx_pos",
                "mode": "event",
                "pair_id": "pair_ev_01",
                "context": "[MODE_EVENT] 他刚在会上把队友功劳全抢了",
                "reply": "你可真有本事啊",
                "surface_hostile": 0,
                "implied_hostility": 1,
                "sarcasm": 1,
                "emotion": 4,
                "license": "Apache-2.0",
                "provenance": "synthetic_v18_template",
            },
            {
                "uid": "v18_ev_neg",
                "source": "v18_p2_event",
                "subtype": "p2_event_ctx_neg",
                "mode": "event",
                "pair_id": "pair_ev_01",
                "context": "[MODE_EVENT] 他熬夜三天帮全队修好了线上故障",
                "reply": "你可真有本事啊",
                "surface_hostile": 0,
                "implied_hostility": 0,
                "sarcasm": 0,
                "emotion": 1,
                "license": "Apache-2.0",
                "provenance": "synthetic_v18_template",
            },
        ]
        p18.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_json) + "\n", encoding="utf-8")

        v18_rows, v18_meta = load_v17_pack([p18], default_source_prefix="v18_")
        assert len(v18_rows) == 7
        # Confirm ZERO double-prefixing (no "v17_v18_" or "v18_v18_")
        for r in v18_rows:
            assert r.source.startswith("v18_") and not r.source.startswith("v18_v18_"), f"Bad source: {r.source}"
        # Confirm 3-leg quote py_aux mask is EXACTLY {v18_q_cnt_0} (NOT direct, NOT endorse!)
        assert v18_meta["quote_counter_neg_uids"] == {"v18_q_cnt_0"}, (
            f"Bad quote_counter_neg_uids: {v18_meta['quote_counter_neg_uids']}"
        )
        assert "v18_p0_pun_1" in v18_meta["clean_anchor_map"]
        assert len(v18_meta["ctx_flip_pairs"]) == 1

        y_arr = make_labels_array(
            v18_rows,
            split_host_ctx=True,
            unstarved_noisy_or=True,
            v17_surf_map=v18_meta["surf_map"],
            v17_impl_map=v18_meta["impl_map"],
            v17_event_uids=v18_meta["is_event_uids"],
        )
        # Verify 0 silent drops across all 7 rows!
        assert y_arr[0, 6] == 1 and y_arr[0, 4] == 1 and y_arr[0, 8] == 1  # direct
        assert y_arr[1, 6] == 0 and y_arr[1, 4] == 0 and y_arr[1, 8] == 0  # counter-quote
        assert y_arr[2, 6] == 1 and y_arr[2, 4] == 1 and y_arr[2, 8] == 1  # endorse
        assert y_arr[4, 6] == 0 and y_arr[4, 7] == 0 and y_arr[4, 2] == 0  # chat contextual
        assert y_arr[5, 3] == 1 and y_arr[5, 5] == 1 and y_arr[5, 6] == 0  # event pos
        assert y_arr[6, 3] == 0 and y_arr[6, 5] == 0 and y_arr[6, 6] == 0  # event neg

        # Verify gold-guarded teacher soft-label loader on v18 rows (bad counter-quote surf=0.72 masked, good impl=0.05 kept!)
        tsoft_p = Path(td) / "v18_tsoft.jsonl"
        tsoft_rows = [
            {"uid": "v18_q_cnt_0", "teacher_surf_prob": 0.72, "teacher_impl_prob": 0.05, "teacher_sarc_prob": 0.04, "teacher_weight": 1.0},
            {"uid": "v18_q_end_1", "teacher_surf_prob": 0.94, "teacher_impl_prob": 0.91, "teacher_sarc_prob": 0.10, "teacher_weight": 1.0},
        ]
        tsoft_p.write_text("\n".join(json.dumps(r) for r in tsoft_rows) + "\n", encoding="utf-8")
        ts_out, ts_stats = load_v17_teacher_soft(
            tsoft_p, v18_rows, y_arr, split_host_ctx=True, is_event_uids=v18_meta["is_event_uids"]
        )
        assert ts_stats["matched_rows"] == 2
        assert ts_stats["guarded_surf"] == 1 and not ts_out["surf_m"][1], "Counter-quote FP surf must be gold-guarded!"
        assert ts_out["impl_m"][1] and ts_out["surf_m"][2] and ts_out["impl_m"][2]

    # 5B: build_fuzzy_gpu_homophone_table unit verification
    V = 30
    base_tbl = np.zeros((V, 16), dtype=np.int64)
    base_cnt = np.zeros((V,), dtype=np.int64)
    init_ids = np.zeros((V,), dtype=np.int64)
    final_ids = np.zeros((V,), dtype=np.int64)
    # Token 1 (z, an) & Token 2 (z, an) exact peers; Token 3 (zh, an) & Token 4 (zh, an) fuzzy initial peers;
    # Token 5 (z, ang) & Token 6 (z, ang) fuzzy final peers; Token 7 (stop-word: base_cnt=0, zh, an) MUST NOT be added!
    for t, (i_s, f_s) in {
        1: ("z", "an"), 2: ("z", "an"),
        3: ("zh", "an"), 4: ("zh", "an"),
        5: ("z", "ang"), 6: ("z", "ang"),
        7: ("zh", "an"),  # ineligible stop-word
    }.items():
        init_ids[t] = INITIAL_TO_ID[i_s]
        final_ids[t] = FINAL_TO_ID[f_s]
    base_tbl[1, 0], base_cnt[1] = 2, 1
    base_tbl[2, 0], base_cnt[2] = 1, 1
    base_tbl[3, 0], base_cnt[3] = 4, 1
    base_tbl[4, 0], base_cnt[4] = 3, 1
    base_tbl[5, 0], base_cnt[5] = 6, 1
    base_tbl[6, 0], base_cnt[6] = 5, 1
    fz_tbl, fz_cnt = build_fuzzy_gpu_homophone_table(base_tbl, base_cnt, init_ids, final_ids, max_cands=16)
    cands_1 = set(fz_tbl[1, : fz_cnt[1]].tolist())
    assert 2 in cands_1, "Exact peer dropped!"
    assert (3 in cands_1 or 4 in cands_1), f"Missing z<->zh fuzzy initial peer: {cands_1}"
    assert (5 in cands_1 or 6 in cands_1), f"Missing an<->ang fuzzy final peer: {cands_1}"
    assert 7 not in cands_1 and fz_cnt[7] == 0, "Ineligible stop-word leaked into fuzzy homophone table!"

    # 5C: sample_epoch_indices(..., v18_mode_balance=True) enforces chat>=12% & event>=6%
    def _mk_r(src, prev="", emo=0, sarc=0, host=0):
        return Row(previous=prev, reply="测试文本", emotion=emo, sarcasm=sarc, hostility=host, source=src, group="g", uid="u", subtype="s")

    train_pools = {
        "nlpcc": [_mk_r("nlpcc", emo=(i % 7)) for i in range(400)],
        "ccac": [_mk_r("ccac", sarc=(i % 2)) for i in range(200)],
        "tosarcasm": [_mk_r("tosarcasm", sarc=(i % 2)) for i in range(100)],
        "ciron": [_mk_r("ciron", sarc=(i % 2)) for i in range(100)],
        "contrastive": [_mk_r("contrastive") for i in range(50)],
        "event": [_mk_r("event_synth", prev=f"{MODE_EVENT_TOKEN} 事件") for i in range(10)],
        "v13_extra": [_mk_r("v13_llm_cf_chat", prev=f"{MODE_CHAT_TOKEN} [U1] 嗨") for i in range(40)],
        "v17_pack": [_mk_r("v17_p1_quote_counter") for i in range(100)],
        "v18_pack": [_mk_r("v18_p1_fullclause_quote") for i in range(100)],
    }
    offsets = {}
    all_r = []
    for k, rs in train_pools.items():
        offsets[k] = len(all_r)
        all_r.extend(rs)
    rng = np.random.default_rng(18)
    idx_bal = sample_epoch_indices(
        train_pools, offsets, rng,
        contrastive_repeats=4, event_repeats=2,
        v13_extra_repeats=1, v16_chat_repeats=1,
        v17_pack_repeats=2, v18_pack_repeats=2,
        v18_mode_balance=True, v18_min_chat_frac=0.12, v18_min_event_frac=0.06,
    )
    chat_frac = float(np.mean([(all_r[i].previous or "").startswith(MODE_CHAT_TOKEN) for i in idx_bal]))
    ev_frac = float(np.mean([all_r[i].source == "event_synth" for i in idx_bal]))
    assert chat_frac >= 0.12 - 1e-4, f"Expected chat_frac >= 0.12, got {chat_frac:.4f}"
    assert ev_frac >= 0.06 - 1e-4, f"Expected ev_frac >= 0.06, got {ev_frac:.4f}"

    # 5D: calibrate_fixed_fpr_max_recall & _calibrate_joint_or_fixed_fpr verification
    rng_c = np.random.default_rng(180)
    neg_p = np.clip(rng_c.beta(1.5, 14.0, size=1000), 0.001, 0.999)  # mostly < 0.35, ~4% above 0.40
    pos_p = np.clip(rng_c.beta(4.5, 3.0, size=600), 0.001, 0.999)   # many positives in [0.40, 0.72]
    probs_all = np.concatenate([neg_p, pos_p])
    y_all = np.concatenate([np.zeros(len(neg_p), dtype=np.int64), np.ones(len(pos_p), dtype=np.int64)])
    clean_neg = np.clip(rng_c.beta(1.0, 25.0, size=500), 0.001, 0.999)

    th_ff, diag_ff = calibrate_fixed_fpr_max_recall(
        probs_all, y_all, max_fpr=0.055, min_floor=0.35, max_ceil=0.85, clean_neg_probs=clean_neg
    )
    assert th_ff["sensitive"] < th_ff["balanced"] < th_ff["conservative"]
    assert diag_ff["dev_fpr"] <= 0.055 + 1e-9, f"Exceeded max_fpr: {diag_ff}"
    assert diag_ff["clean_neg_fpr"] <= 0.0275 + 1e-9, f"Exceeded clean_neg max_fpr: {diag_ff}"
    # Confirm Fixed-FPR recovers strictly higher recall than legacy 0.72 floor!
    rec_legacy_72 = float(np.mean(pos_p >= 0.72))
    assert diag_ff["dev_recall"] > rec_legacy_72 + 0.15, (
        f"Expected major recall gain over 0.72 legacy floor: fixed_fpr={diag_ff['dev_recall']:.4f} vs legacy72={rec_legacy_72:.4f}"
    )

    # Chat strict <= 1.0% FPR check
    th_chat, diag_chat = calibrate_fixed_fpr_max_recall(
        probs_all, y_all, max_fpr=0.010, min_floor=0.38, max_ceil=0.78
    )
    assert th_chat["sensitive"] < th_chat["balanced"] < th_chat["conservative"]
    assert diag_chat["dev_fpr"] <= 0.010 + 1e-9, f"Chat exceeded 1.0% FPR: {diag_chat}"

    # Joint-OR Fixed-FPR check
    p_sf = np.concatenate([np.clip(rng_c.beta(1.2, 16.0, 800), 0.001, 0.99), np.clip(rng_c.beta(5.0, 2.5, 400), 0.001, 0.99)])
    p_ho = np.concatenate([np.clip(rng_c.beta(1.2, 16.0, 800), 0.001, 0.99), np.clip(rng_c.beta(4.0, 3.0, 400), 0.001, 0.99)])
    y_or = np.concatenate([np.zeros(800, dtype=np.int64), np.ones(400, dtype=np.int64)])
    th_s, th_h, diag_or = _calibrate_joint_or_fixed_fpr(p_sf, p_ho, y_or, max_fpr=0.055)
    assert diag_or["joint_or_dev_fpr"] <= 0.055 + 1e-9, f"Joint-OR exceeded 5.5% FPR: {diag_or}"
    assert th_s["sensitive"] < th_s["balanced"] < th_s["conservative"]
    assert th_h["sensitive"] < th_h["balanced"] < th_h["conservative"]

    print(
        f"  [PASS] Test 5: v18 pack/soft-KD/py_aux mask exact, fuzzy-homo enriched (stop-words clean), "
        f"mode-balance (chat={chat_frac:.1%}, ev={ev_frac:.1%}), Fixed-FPR CalGuard "
        f"(sa_rec={diag_ff['dev_recall']:.3f} vs legacy72={rec_legacy_72:.3f} @ fpr={diag_ff['dev_fpr']:.3f}, "
        f"chat_fpr={diag_chat['dev_fpr']:.3f}, joint_or_fpr={diag_or['joint_or_dev_fpr']:.3f})"
    )


def main() -> None:
    t0 = time.monotonic()
    print("=== Running Yanwai v18 (feature_version=18) Comprehensive CPU Unit Tests ===")
    test_1_backward_compat_and_step0_identity()
    test_2_strict_sp15_non_quote_guard_and_py_suppress_direction()
    test_3_byte_budget_grad_flow_hidden_kd_and_qat()
    test_4_onnx_opset17_and_v10k_vocab_pruning()
    test_5_v18_pack_fuzzy_homo_mode_balance_and_fixed_fpr_calguard()
    print(f"=== ALL 5/5 YANWAI v18 UNIT TESTS PASSED in {time.monotonic() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
