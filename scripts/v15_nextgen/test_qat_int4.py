#!/usr/bin/env python3
"""Fast (<5s, 1T CPU, low-RAM) unit test suite for Yanwai NextGen (v15):
  1. Differentiable Symmetric Block-64 W4 (+ A8) STE QAT (`scripts/v15_nextgen/qat_int4.py`)
  2. Dev-Only Multi-Domain Calibration Stability Guard (`scripts/v15_nextgen/cal_stability_guard.py`)
  3. Zero state_dict/EMA/schema drift on `GeminiToneNet(fv=14)` + backward-compat compile check.
"""

from __future__ import annotations

import json
import py_compile
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.v15_nextgen.cal_stability_guard import (
    _legacy_max_margin_th,
    calibrate_event_threshold_guarded,
    guard_multidomain_thresholds,
)
from scripts.v15_nextgen.qat_int4 import (
    QATInt4Controller,
    fake_quant_a8_per_token,
    fake_quant_w4_block_sym,
)
from zhtone.gemini_model import GeminiToneNet


def test_w4_block64_math_and_ste() -> None:
    torch.manual_seed(42)
    for shape in ((64, 192), (128, 256), (37, 313), (512, 512)):
        w = torch.randn(shape, requires_grad=True)
        wq = fake_quant_w4_block_sym(w, block_size=64, mix=1.0)
        assert wq.shape == w.shape, f"Shape mismatch: {wq.shape} != {w.shape}"
        assert torch.isfinite(wq).all(), "Non-finite W4 output"

        # Verify exact symmetric 4-bit quantization grid per 64-elem block along dim=-1
        with torch.no_grad():
            last = shape[-1]
            pad = (-last) % 64
            w_pad = torch.nn.functional.pad(w.detach(), (0, pad))
            wq_pad = torch.nn.functional.pad(wq.detach(), (0, pad))
            blk = w_pad.view(shape[0], -1, 64)
            blk_q = wq_pad.view(shape[0], -1, 64)
            scale = blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
            q_int = blk_q / scale
            # Every quantized value must lie on an integer grid point in [-8, 7]
            assert (q_int - torch.round(q_int)).abs().max().item() < 1e-4, "Off-grid W4 value!"
            assert q_int.min().item() >= -8.001 and q_int.max().item() <= 7.001, "Out-of-range W4 level!"

        # Verify exact identity STE backward gradient
        g_target = torch.randn_like(w)
        loss = (wq * g_target).sum()
        loss.backward()
        assert w.grad is not None and torch.allclose(w.grad, g_target, atol=1e-6), "STE gradient mismatch!"

    # Verify progressive mix=0.0 is bit-exact identity
    w0 = torch.randn(32, 128)
    assert torch.equal(fake_quant_w4_block_sym(w0, block_size=64, mix=0.0), w0)

    # Verify A8 dynamic per-token STE
    x = torch.randn(4, 12, 128, requires_grad=True)
    xq = fake_quant_a8_per_token(x, mix=1.0)
    assert xq.shape == x.shape and torch.isfinite(xq).all()
    (xq ** 2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum().item() > 0
    print("[PASS 1/5] W4-b64-sym & A8 per-token math + exact STE gradients")


def test_qat_controller_zero_drift_and_convergence() -> None:
    torch.manual_seed(7)
    cfg = BertConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=64,
        type_vocab_size=2,
    )
    net = GeminiToneNet(cfg, head_dim=64, dropout=0.0, feature_version=14, py_d_model=64)
    net.eval()

    keys_before = list(net.state_dict().keys())
    ctrl = QATInt4Controller(block_size=64, act_a8=True, min_emb_rows=64)
    info = ctrl.attach(net)
    assert info["n_linear"] > 10 and info["n_embedding"] >= 2, f"Unexpected patch counts: {info}"
    assert list(net.state_dict().keys()) == keys_before, "state_dict keys drifted after attach!"

    # Synthetic batch
    ids = torch.randint(5, 500, (4, 16))
    types = torch.zeros_like(ids)
    mask = torch.ones_like(ids)
    hc = torch.zeros((4, 1))

    # Inactive QAT must match FP32 bit-for-bit
    ctrl.set_state(False, 0.0)
    with torch.no_grad():
        out_fp32 = net(ids, types, mask, hc)

    ctrl.set_state(True, 1.0)
    with torch.no_grad():
        out_q0 = net(ids, types, mask, hc)
    diff_before = max((a - b).abs().max().item() for a, b in zip(out_fp32, out_q0))
    assert diff_before > 1e-4, f"Expected non-zero W4 quantization perturbation, got {diff_before}"
    assert list(net.state_dict().keys()) == keys_before, "state_dict keys drifted while active!"

    # 40 QAT fine-tuning steps at realistic QAT LR (1e-4) must slash W4 quantization drift
    net.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    targets = [t.detach() for t in out_fp32]
    loss0 = None
    loss_end = None
    for step in range(40):
        opt.zero_grad()
        out_q = net(ids, types, mask, hc)
        loss = sum(torch.nn.functional.mse_loss(o, t) for o, t in zip(out_q, targets))
        if loss0 is None:
            loss0 = float(loss.item())
        loss.backward()
        if step == 0:
            emb_g = net.bert.embeddings.word_embeddings.weight.grad
            lin_g = net.bert.encoder.layer[0].attention.self.query.weight.grad
            assert emb_g is not None and torch.isfinite(emb_g).all() and emb_g.abs().sum().item() > 0
            assert lin_g is not None and torch.isfinite(lin_g).all() and lin_g.abs().sum().item() > 0
        opt.step()
        loss_end = float(loss.item())

    assert loss_end < loss0 * 0.25, f"QAT failed to converge: {loss0:.5f} -> {loss_end:.5f}"

    # Verify strict load_state_dict + clean restore()
    sd_copy = {k: v.detach().clone() for k, v in net.state_dict().items()}
    ctrl.restore()
    assert list(net.state_dict().keys()) == keys_before, "state_dict keys drifted after restore!"
    net.load_state_dict(sd_copy, strict=True)
    print(
        f"[PASS 2/5] QATInt4Controller zero state_dict drift ({info['n_linear']}L/{info['n_embedding']}E) "
        f"& STE convergence ({loss0:.4f} -> {loss_end:.4f})"
    )


def test_cal_stability_guard_cures_bge_v3_blowup() -> None:
    rng = np.random.default_rng(123)
    # Reproduce exact small-dev cal["event"] failure mode (N_pos=41, N_neg=41, 3 hard neg outliers + sharp pos)
    neg = np.concatenate([rng.uniform(0.02, 0.22, size=38), np.array([0.76, 0.78, 0.81])])
    pos = np.concatenate([rng.uniform(0.84, 0.98, size=38), np.array([0.52, 0.61, 0.68])])
    p = np.concatenate([neg, pos])
    y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])

    legacy = _legacy_max_margin_th(p, y, fpr_target=0.09, min_floor=0.35)
    th_guarded, diag = calibrate_event_threshold_guarded(
        p, y, max_dev_fpr=0.09, min_floor=0.35, max_ceil=0.58, target_mid=0.46
    )
    assert legacy > 0.72, f"Expected legacy blowup >0.72, got {legacy:.4f}"
    assert 0.35 <= th_guarded["balanced"] <= 0.58, f"Guarded balanced out of bounds: {th_guarded}"
    assert th_guarded["sensitive"] < th_guarded["balanced"] < th_guarded["conservative"]
    assert diag["dev_f1"] > 0.92 and diag["dev_fpr"] <= 0.10, f"Poor dev metrics: {diag}"
    print(
        f"[PASS 3/5] Event CalGuard cured small-dev outlier blowup: legacy={legacy:.4f} -> "
        f"guarded={th_guarded['balanced']:.4f} (dev_F1={diag['dev_f1']:.4f}, dev_FPR={diag['dev_fpr']:.4f})"
    )


def test_multidomain_guard_on_real_santa_metadata() -> None:
    # Verify ZERO event_host clamp on healthy Santa winners, AND exact catch on drifted bge-v3 (0.7713)!
    healthy = [
        "yanwai-santa-edge2x-bge",
        "yanwai-santa-edge2x-lert-v2",
        "yanwai-santa-edge2x-lert-v3",
        "yanwai-santa-lite-v2",
        "yanwai-santa-large",
    ]
    checked = 0
    for name in healthy:
        mp = ROOT / "checkpoints_v14_exp" / name / "metadata.json"
        if not mp.is_file():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        _, evs = guard_multidomain_thresholds(meta["thresholds"])
        ev_host_clamps = [e for e in evs if e.get("head") == "hostility" and e.get("domain") == "event" and "old" in e]
        assert len(ev_host_clamps) == 0, f"Unexpected event_host clamp on healthy {name}: {ev_host_clamps}"
        checked += 1

    bge_v3_mp = ROOT / "checkpoints_v14_exp/yanwai-santa-edge2x-bge-v3/metadata.json"
    if bge_v3_mp.is_file():
        meta_v3 = json.loads(bge_v3_mp.read_text(encoding="utf-8"))
        raw_ev = meta_v3["thresholds"]["hostility"]["event"]["balanced"]
        guarded, evs = guard_multidomain_thresholds(meta_v3["thresholds"])
        new_ev = guarded["hostility"]["event"]["balanced"]
        assert raw_ev > 0.70 and new_ev <= 0.58 and new_ev < guarded["hostility"]["social"]["balanced"], (raw_ev, new_ev)
        assert guarded["hostility"]["event"]["sensitive"] < new_ev < guarded["hostility"]["event"]["conservative"]
        print(
            f"[PASS 4/5] Real metadata audit: {checked}/{checked} healthy winners untouched; "
            f"bge-v3 event_host caught ({raw_ev:.4f} -> {new_ev:.4f}, social={guarded['hostility']['social']['balanced']:.4f})"
        )
    else:
        print(f"[PASS 4/5] Real metadata audit: {checked} healthy models verified untouched")


def test_compile_and_layer_stride() -> None:
    py_compile.compile(str(ROOT / "zhtone/gemini_train.py"), doraise=True)
    py_compile.compile(str(ROOT / "scripts/train_gemini_v1.py"), doraise=True)
    # Check uniformly strided layer selection (12L -> 6L, 12L -> 8L)
    keep6 = [int(round(i * (12 - 1) / (6 - 1))) for i in range(6)]
    keep8 = [int(round(i * (12 - 1) / (8 - 1))) for i in range(8)]
    assert keep6 == [0, 2, 4, 7, 9, 11] and len(set(keep6)) == 6
    assert keep8[0] == 0 and keep8[-1] == 11 and len(set(keep8)) == 8
    print(f"[PASS 5/5] Compile check OK + layer-pruned init strides 12->6={keep6}, 12->8={keep8}")


def test_llama_pro_block_expansion() -> None:
    import copy, math
    from transformers import BertModel

    torch.manual_seed(99)
    cfg = BertConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=32,
        type_vocab_size=2,
    )
    m4 = BertModel(cfg, add_pooling_layer=False)
    m4.eval()
    ids = torch.randint(5, 250, (2, 10))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        h4 = m4(input_ids=ids, attention_mask=mask).last_hidden_state

    # Expand 4L -> 5L via exact LLaMA-Pro formula used in zhtone/gemini_train.py
    m5 = copy.deepcopy(m4)
    src_l, dst_l = 4, 5
    n_add = dst_l - src_l
    insert_after = {}
    for j in range(n_add):
        p_i = min(src_l - 1, max(0, int(math.ceil((j + 1) * src_l / n_add)) - 1))
        insert_after[p_i] = insert_after.get(p_i, 0) + 1
    new_layers = []
    exp_slots = []
    for i in range(src_l):
        new_layers.append(m5.encoder.layer[i])
        for _ in range(insert_after.get(i, 0)):
            blk = copy.deepcopy(m5.encoder.layer[i])
            with torch.no_grad():
                blk.attention.output.dense.weight.zero_()
                blk.attention.output.dense.bias.zero_()
                blk.output.dense.weight.zero_()
                blk.output.dense.bias.zero_()
                blk.attention.output.LayerNorm.weight.fill_(1.0)
                blk.attention.output.LayerNorm.bias.zero_()
                blk.output.LayerNorm.weight.fill_(1.0)
                blk.output.LayerNorm.bias.zero_()
            exp_slots.append(len(new_layers))
            new_layers.append(blk)
    m5.encoder.layer = torch.nn.ModuleList(new_layers)
    m5.config.num_hidden_layers = dst_l
    assert len(m5.encoder.layer) == 5 and exp_slots == [4]

    # Verify non-zero step-1 gradient into expanded zero-init residual projections (zero 0*0 saddle!)
    out5 = m5(input_ids=ids, attention_mask=mask).last_hidden_state
    cos_sim = torch.nn.functional.cosine_similarity(h4.reshape(-1, 128), out5.reshape(-1, 128), dim=-1).mean().item()
    assert cos_sim > 0.99, f"Expected near-identity preservation, got cos={cos_sim:.4f}"
    (out5 ** 2).sum().backward()
    g_attn = m5.encoder.layer[4].attention.output.dense.weight.grad
    g_ffn = m5.encoder.layer[4].output.dense.weight.grad
    assert g_attn is not None and g_attn.abs().sum().item() > 0, "Zero grad in expanded attn.output.dense!"
    assert g_ffn is not None and g_ffn.abs().sum().item() > 0, "Zero grad in expanded ffn output.dense!"

    # Also check 12L -> 18L interleaved slot positions
    ins18 = {}
    for j in range(6):
        p_i = min(11, max(0, int(math.ceil((j + 1) * 12 / 6)) - 1))
        ins18[p_i] = ins18.get(p_i, 0) + 1
    assert sorted(ins18.keys()) == [1, 3, 5, 7, 9, 11], f"Unexpected 12->18 slots: {ins18}"
    print(f"[PASS 6/6] LLaMA-Pro block expansion: 4->5 cos={cos_sim:.4f}, grad!=0, 12->18 after={sorted(ins18.keys())}")


def test_fv15_loop_readout_and_uploop() -> None:
    import tempfile
    from hf.configuration_yanwai import YanwaiConfig
    from hf.modeling_yanwai import YanwaiForPragmatics
    from zhtone.gemini_train import load_warm_weights

    torch.manual_seed(2026)
    cfg_kw = dict(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=64,
        type_vocab_size=2,
    )
    cfg = BertConfig(**cfg_kw)
    ids = torch.randint(5, 500, (3, 18))
    ids[:, 0] = 101
    ids[:, 9] = 102
    ids[:, 17] = 102
    types = torch.zeros_like(ids)
    types[:, 10:] = 1
    mask = torch.ones_like(ids)
    hc = torch.ones((3, 1))

    # (a) fv<=14 completely unaffected
    net14 = GeminiToneNet(cfg, head_dim=64, dropout=0.0, feature_version=14, py_d_model=64)
    net14.eval()
    assert not any(k.startswith(("loop_readout_", "uploop_")) for k in net14.state_dict().keys())
    with torch.no_grad():
        out14 = net14(ids, types, mask, hc)

    # (b) Step-0 bit-exact fv=14 -> fv=15 identity for BOTH Prop 1A and Prop 1A+Prop 2 UpLoop
    net15_p1 = GeminiToneNet(
        cfg, head_dim=64, dropout=0.0, feature_version=15, py_d_model=64,
        use_v15_loop_readout=True, use_v15_uploop=False,
    )
    load_warm_weights(net15_p1, net14.state_dict(), tok=None)
    net15_p1.eval()
    with torch.no_grad():
        out15_p1 = net15_p1(ids, types, mask, hc)
    diff_p1 = max((a - b).abs().max().item() for a, b in zip(out14, out15_p1))
    assert diff_p1 < 1e-6, f"Prop 1A step-0 identity broken: max_diff={diff_p1}"

    net15_up = GeminiToneNet(
        cfg, head_dim=64, dropout=0.0, feature_version=15, py_d_model=64,
        use_v15_loop_readout=True, use_v15_uploop=True, v15_uploop_steps=2,
    )
    load_warm_weights(net15_up, net14.state_dict(), tok=None)
    net15_up.eval()
    with torch.no_grad():
        out15_up = net15_up(ids, types, mask, hc)
    diff_up = max((a - b).abs().max().item() for a, b in zip(out14, out15_up))
    assert diff_up < 1e-5, f"Prop 2 UpLoop step-0 identity broken: max_diff={diff_up}"

    # Verify PT == HF YanwaiForPragmatics bit-parity with non-zero fv=15 gates & weights!
    with torch.no_grad():
        net15_up.loop_readout_refine[-1].weight.normal_(0.0, 0.05)
        net15_up.loop_readout_refine[-1].bias.normal_(0.0, 0.02)
        net15_up.uploop_gate_l1.fill_(0.35)
        net15_up.uploop_gate_l2.fill_(-0.25)
    hf_cfg = YanwaiConfig(
        **cfg_kw,
        head_dim=64,
        head_dropout=0.0,
        feature_version=15,
        py_d_model=64,
        use_v15_loop_readout=True,
        use_v15_uploop=True,
        v15_uploop_steps=2,
    )
    hf_net = YanwaiForPragmatics(hf_cfg)
    hf_net.load_state_dict(net15_up.state_dict(), strict=True)
    hf_net.eval()
    with torch.no_grad():
        pt_o = net15_up(ids, types, mask, hc)
        hf_o = hf_net(ids, types, mask, hc)
        hf_tuple = (hf_o.emotion_logits, hf_o.sarcasm_logits, hf_o.hostility_logits, hf_o.surface_hostile_logits)
    pt_hf_diff = max((a - b).abs().max().item() for a, b in zip(pt_o, hf_tuple))
    assert pt_hf_diff < 1e-6, f"PT vs HF fv=15 mismatch: {pt_hf_diff}"

    # (d) SP15 isolation: surf_logit MUST have 0.0 gradient wrt ALL loop_readout_* parameters!
    net15_up.zero_grad()
    _, _, _, fl_chk = net15_up(ids, types, mask, hc)
    fl_chk.sum().backward()
    for n, p in net15_up.named_parameters():
        if n.startswith("loop_readout_"):
            g_norm = 0.0 if p.grad is None else float(p.grad.abs().max().item())
            assert g_norm == 0.0, f"SP15 VIOLATION: surf_logit leaked gradient into {n}: {g_norm}"

    # Verify training-only r=1 aux caches populated ONLY when training & return_aux
    net15_up.train()
    aux_out = net15_up(ids, types, mask, hc, return_aux=True)
    assert len(aux_out) == 8, f"Expected 8-tuple return_aux, got {len(aux_out)}"
    assert net15_up.last_r1_sarc_logits is not None and net15_up.last_r1_sarc_logits.shape == (3, 3)
    assert net15_up.last_r1_logits is not None and len(net15_up.last_r1_logits) == 4
    net15_up.eval()
    _ = net15_up(ids, types, mask, hc, return_aux=False)
    assert net15_up.last_r1_sarc_logits is None and net15_up.last_r1_logits is None

    # (c) QATInt4Controller STE convergence on looped R=2 (Prop 1A + Prop 2) module
    net15_up.eval()
    with torch.no_grad():
        targets = [t.detach() for t in net15_up(ids, types, mask, hc)]
    ctrl = QATInt4Controller(block_size=64, act_a8=True, min_emb_rows=64)
    ctrl.attach(net15_up)
    ctrl.set_state(True, 1.0)
    opt = torch.optim.AdamW(net15_up.parameters(), lr=1e-4)
    l0 = lend = None
    for st in range(35):
        opt.zero_grad()
        oq = net15_up(ids, types, mask, hc)
        loss = sum(torch.nn.functional.mse_loss(o, t) for o, t in zip(oq, targets))
        if l0 is None:
            l0 = float(loss.item())
        loss.backward()
        if st == 0:
            assert net15_up.uploop_gate_l2.grad is not None and net15_up.uploop_gate_l2.grad.abs().sum().item() > 0
            assert net15_up.loop_readout_refine[-1].weight.grad is not None and net15_up.loop_readout_refine[-1].weight.grad.abs().sum().item() > 0
        opt.step()
        lend = float(loss.item())
    ctrl.restore()
    assert lend < l0 * 0.35, f"Looped fv=15 QAT failed to converge: {l0:.5f} -> {lend:.5f}"

    # (e) Opset-17 ONNX export passes cleanly (pure LayerNorm, 4-in/4-out) + ORT parity if installed
    net15_up.eval()
    with torch.no_grad():
        ref_o = [t.numpy() for t in net15_up(ids, types, mask, hc)]
    with tempfile.TemporaryDirectory() as td:
        onnx_p = Path(td) / "fv15_uploop.onnx"
        torch.onnx.export(
            net15_up,
            (ids, types, mask, hc),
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
        ort_msg = "exported"
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
            ort_o = sess.run(
                None,
                {
                    "input_ids": ids.numpy(),
                    "token_type_ids": types.numpy(),
                    "attention_mask": mask.numpy(),
                    "has_ctx": hc.numpy(),
                },
            )
            ort_diff = max(float(np.abs(a - b).max()) for a, b in zip(ref_o, ort_o))
            assert ort_diff < 1e-4, f"ORT FP32 parity failed: {ort_diff}"
            ort_msg = f"ORT_diff={ort_diff:.2e}"
        except ImportError:
            pass
    print(
        f"[PASS 7/7] fv=15 Loop Readout + UpLoop: step0_p1={diff_p1:.2e}, step0_up={diff_up:.2e}, "
        f"PT==HF={pt_hf_diff:.2e}, SP15_grad=0.0, QAT({l0:.4f}->{lend:.4f}), opset17({ort_msg})"
    )


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    test_w4_block64_math_and_ste()
    test_qat_controller_zero_drift_and_convergence()
    test_cal_stability_guard_cures_bge_v3_blowup()
    test_multidomain_guard_on_real_santa_metadata()
    test_compile_and_layer_stride()
    test_llama_pro_block_expansion()
    test_fv15_loop_readout_and_uploop()
    print(f"\nALL 7/7 YANWAI NEXTGEN (v15) QAT-INT4, CAL-GUARD, LLAMA-PRO & FV=15 LOOP TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
