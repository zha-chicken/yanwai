#!/usr/bin/env python3
"""Self-cleaning Colab GPU availability, VRAM, BF16 throughput, and CU/hr probe.

Uses official `colab run` with isolated `--config /tmp/colab_infra.json`,
strict allocation timeouts (default 35s so 503 retries never hang), live CU/hr
sampling via `colab usage` during execution, and guaranteed session cleanup.

Usage:
    python3 scripts/colab_v12/probe_gpus.py
    python3 scripts/colab_v12/probe_gpus.py --gpus A100 H100 L4 --alloc-timeout 35
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

COLAB_BIN = os.environ.get("COLAB_BIN", "/Users/benjamin/.local/bin/colab")
DEFAULT_CONFIG = "/tmp/colab_infra.json"

REMOTE_PROBE_SCRIPT = r'''
import json
import os
import platform
import shutil
import sys
import time

print("PROBE_VM_ALIVE", flush=True)
t_live = time.perf_counter()

import torch
import transformers

info = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cpu_count": os.cpu_count(),
    "disk_free_gb": round(shutil.disk_usage("/content").free / (1024**3), 1),
}

try:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                info["ram_gb"] = round(kb / (1024**2), 1)
                break
except Exception:
    info["ram_gb"] = None

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    cc = torch.cuda.get_device_capability(0)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    info.update({
        "gpu_name": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 1),
        "compute_cap": f"{cc[0]}.{cc[1]}",
        "bf16_supported": bf16_ok,
    })

    # 1. Measure both FP16 and (if native SM >= 8.0 or supported) BF16 4096x4096 GEMM TFLOPS
    native_bf16 = bool(cc[0] >= 8 and bf16_ok)
    info["native_bf16"] = native_bf16
    n = 4096
    for label, dt_torch in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        if label == "bf16" and not bf16_ok:
            info["bf16_tflops"] = None
            continue
        a = torch.randn((n, n), device="cuda", dtype=dt_torch)
        b = torch.randn((n, n), device="cuda", dtype=dt_torch)
        for _ in range(5):
            _ = torch.matmul(a, b)
        torch.cuda.synchronize()
        iters = 30 if (label == "bf16" and not native_bf16) else 60
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = torch.matmul(a, b)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        flops = 2.0 * (n ** 3) * iters
        info[f"{label}_tflops"] = round(flops / dt / 1e12, 1)
        del a, b

    best_dtype = torch.bfloat16 if native_bf16 else torch.float16
    info["gemm_dtype"] = "bf16" if native_bf16 else "fp16"
    info["gemm_tflops"] = info["bf16_tflops"] if native_bf16 else info["fp16_tflops"]

    # 2. Realistic Yanwai-lite proxy: 12L BERT-base-sized encoder (H=768, bs=64, seq=224, fwd+bwd)
    bs, seq, d = 64, 224, 768
    layer = torch.nn.TransformerEncoderLayer(
        d_model=d, nhead=12, dim_feedforward=3072,
        activation="gelu", batch_first=True, norm_first=False,
    )
    enc = torch.nn.TransformerEncoder(layer, num_layers=12).cuda()
    x = torch.randn((bs, seq, d), device="cuda")

    for _ in range(3):
        with torch.amp.autocast("cuda", dtype=best_dtype):
            y = enc(x).sum()
        y.backward()
        enc.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    b_iters = 12
    t1 = time.perf_counter()
    for _ in range(b_iters):
        with torch.amp.autocast("cuda", dtype=best_dtype):
            y = enc(x).sum()
        y.backward()
        enc.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt_bert = time.perf_counter() - t1
    info["bert12l_dtype"] = info["gemm_dtype"]
    info["bert12l_samples_per_sec"] = round((bs * b_iters) / dt_bert, 1)
    info["bert12l_step_ms"] = round((dt_bert / b_iters) * 1000.0, 1)
    del enc, x, y
    torch.cuda.empty_cache()

# Keep VM live at least 3.5s after PROBE_VM_ALIVE so host `colab usage` captures CU/hr rate cleanly
elapsed = time.perf_counter() - t_live
if elapsed < 3.5:
    time.sleep(3.5 - elapsed)

print("PROBE_RESULT_JSON:" + json.dumps(info, ensure_ascii=False), flush=True)
'''


def parse_usage(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": text.strip()}
    m_bal = re.search(r"Current balance:\s*([0-9.]+)", text)
    m_rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", text)
    m_act = re.search(r"Active assignments:\s*(\d+)", text)
    if m_bal:
        out["balance"] = float(m_bal.group(1))
    if m_rate:
        out["rate_per_hr"] = float(m_rate.group(1))
    if m_act:
        out["active_assignments"] = int(m_act.group(1))
    return out


def run_colab_usage(colab_bin: str, config_path: str, timeout: float = 20.0) -> dict[str, Any]:
    try:
        res = subprocess.run(
            [colab_bin, "--config", config_path, "usage"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return parse_usage((res.stdout or "") + "\n" + (res.stderr or ""))
    except Exception as exc:
        return {"error": str(exc)}


def force_stop_session(colab_bin: str, config_path: str, session: str) -> None:
    try:
        subprocess.run(
            [colab_bin, "--config", config_path, "stop", "-s", session],
            capture_output=True,
            text=True,
            timeout=25.0,
            check=False,
        )
    except Exception:
        pass


def probe_one_gpu(
    gpu_spec: str,
    *,
    colab_bin: str,
    config_path: str,
    alloc_timeout: float,
    total_timeout: float,
    high_mem: bool,
    assign_retries: int = 0,
    public_api: bool = False,
) -> dict[str, Any]:
    if ":" in gpu_spec:
        gpu, suffix = gpu_spec.split(":", 1)
        if suffix.lower() in ("hm", "highmem", "high-mem"):
            high_mem = True
    else:
        gpu = gpu_spec
    ts = int(time.time()) % 100000
    tag = f"{gpu.lower()}-hm" if high_mem else gpu.lower()
    session = f"probe-{tag}-{ts}"
    result: dict[str, Any] = {
        "gpu_requested": f"{gpu} (high-mem)" if high_mem else gpu,
        "session": session,
        "high_mem": high_mem,
        "status": "unknown",
        "alloc_sec": None,
        "cu_per_hr": None,
        "error": None,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".py", prefix="colab_probe_", delete=False) as tf:
        tf.write(REMOTE_PROBE_SCRIPT)
        script_path = tf.name

    cmd = [
        colab_bin,
        "--config", config_path,
    ]
    if public_api:
        cmd.append("--public-api")
    cmd.extend([
        "run",
        "--gpu", gpu,
        "-s", session,
        "--timeout", "90",
    ])
    if high_mem:
        cmd.append("--high-mem")
    cmd.append(script_path)

    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = str(assign_retries)
    env["COLAB_CLI_RETRY_BACKOFF"] = "5"

    t_start = time.perf_counter()
    proc: subprocess.Popen[str] | None = None
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    alive_event = threading.Event()
    usage_holder: dict[str, Any] = {}
    usage_thread: threading.Thread | None = None

    def _sample_usage() -> None:
        # Small delay so server assignment registers in usage endpoint
        time.sleep(1.0)
        usage_holder["usage"] = run_colab_usage(colab_bin, config_path, timeout=15.0)

    def _read_stdout(pipe) -> None:
        nonlocal usage_thread
        for line in pipe:
            s = line.rstrip("\n")
            stdout_lines.append(s)
            if "PROBE_VM_ALIVE" in s and not alive_event.is_set():
                result["alloc_sec"] = round(time.perf_counter() - t_start, 2)
                alive_event.set()
                usage_thread = threading.Thread(target=_sample_usage, daemon=True)
                usage_thread.start()

    def _read_stderr(pipe) -> None:
        for line in pipe:
            stderr_lines.append(line.rstrip("\n"))

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            start_new_session=True,
        )
        t_out = threading.Thread(target=_read_stdout, args=(proc.stdout,), daemon=True)
        t_err = threading.Thread(target=_read_stderr, args=(proc.stderr,), daemon=True)
        t_out.start()
        t_err.start()

        # Phase 1: Wait for allocation (or early exit like 503/400) up to alloc_timeout
        deadline_alloc = t_start + alloc_timeout
        while time.perf_counter() < deadline_alloc:
            if alive_event.is_set():
                break
            if proc.poll() is not None:
                break
            time.sleep(0.15)

        if not alive_event.is_set() and proc.poll() is None:
            result["status"] = "timeout_alloc"
            result["error"] = f"Allocation did not complete within {alloc_timeout:.0f}s"
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        elif proc.poll() is None:
            # Phase 2: Wait for probe completion + colab run self-teardown
            rem = max(10.0, total_timeout - (time.perf_counter() - t_start))
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                result["status"] = "timeout_run"
                result["error"] = f"Probe timed out after {total_timeout:.0f}s"
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        pass

        t_out.join(timeout=3.0)
        t_err.join(timeout=3.0)
        if usage_thread is not None:
            usage_thread.join(timeout=10.0)

        if "usage" in usage_holder and "rate_per_hr" in usage_holder["usage"]:
            result["cu_per_hr"] = usage_holder["usage"]["rate_per_hr"]

        parsed = None
        for line in stdout_lines:
            if line.startswith("PROBE_RESULT_JSON:"):
                parsed = json.loads(line[len("PROBE_RESULT_JSON:"):])
                break

        if parsed is not None:
            result["status"] = "ok"
            result.update(parsed)
        elif result["status"] in ("unknown", "timeout_alloc", "timeout_run"):
            rc = proc.returncode if proc else -1
            if result["status"] == "unknown":
                result["status"] = f"failed(rc={rc})"
            err_tail = "\n".join(stderr_lines[-8:]).strip()
            out_tail = "\n".join(stdout_lines[-4:]).strip()
            detail = err_tail or out_tail
            if detail:
                result["error"] = (f"{result['error']} | {detail}" if result["error"] else detail)[:400]
            elif not result["error"]:
                result["error"] = f"Exited with code {rc}"

    finally:
        # Belt-and-suspenders cleanup: if timeout or non-zero exit, explicitly stop session
        if result["status"] != "ok":
            force_stop_session(colab_bin, config_path, session)
        try:
            os.unlink(script_path)
        except OSError:
            pass

    result["total_sec"] = round(time.perf_counter() - t_start, 2)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe Colab GPU availability, throughput, and CU/hr.")
    ap.add_argument("--gpus", nargs="+", default=["A100", "H100", "L4"], help="GPU types to probe (append :hm for --high-mem)")
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="Isolated Colab CLI config JSON path")
    ap.add_argument("--colab-bin", default=COLAB_BIN, help="Path to colab CLI binary")
    ap.add_argument("--alloc-timeout", type=float, default=35.0, help="Max seconds to wait for VM allocation")
    ap.add_argument("--total-timeout", type=float, default=90.0, help="Max total seconds per GPU probe")
    ap.add_argument("--assign-retries", type=int, default=0, help="COLAB_CLI_ASSIGN_RETRIES (0 = fail fast on 503)")
    ap.add_argument("--public-api", action="store_true", help="Pass --public-api to colab CLI")
    ap.add_argument("--high-mem", action="store_true", help="Request --high-mem shape for all GPUs")
    ap.add_argument("--out", default=None, help="Optional JSON path to write probe results")
    args = ap.parse_args()

    if not shutil.which(args.colab_bin) and not Path(args.colab_bin).exists():
        print(f"ERROR: colab binary not found at {args.colab_bin}", file=sys.stderr)
        return 2

    usage_before = run_colab_usage(args.colab_bin, args.config)
    print(
        f"[probe] Start usage: balance={usage_before.get('balance')} CU, "
        f"active={usage_before.get('active_assignments')}",
        flush=True,
    )

    results = []
    for gpu in args.gpus:
        print(f"\n[probe] Probing {gpu} (alloc_timeout={args.alloc_timeout:.0f}s)...", flush=True)
        res = probe_one_gpu(
            gpu,
            colab_bin=args.colab_bin,
            config_path=args.config,
            alloc_timeout=args.alloc_timeout,
            total_timeout=args.total_timeout,
            high_mem=args.high_mem,
            assign_retries=args.assign_retries,
            public_api=args.public_api,
        )
        results.append(res)
        if res["status"] == "ok":
            print(
                f"  -> OK: {res.get('gpu_name')} (SM {res.get('compute_cap')}) | VRAM={res.get('vram_gb')}GB | RAM={res.get('ram_gb')}GB | "
                f"alloc={res.get('alloc_sec')}s | FP16={res.get('fp16_tflops')} / BF16={res.get('bf16_tflops')} TFLOPS "
                f"(native_bf16={res.get('native_bf16')}) | BERT-12L({res.get('bert12l_dtype')})={res.get('bert12l_samples_per_sec')} samp/s | "
                f"rate={res.get('cu_per_hr')} CU/hr",
                flush=True,
            )
        else:
            print(
                f"  -> {res['status']} ({res['total_sec']}s): {res.get('error')}",
                flush=True,
            )

    # Final verification: wait briefly for server-side teardown propagation, then check usage
    time.sleep(2.0)
    usage_after = run_colab_usage(args.colab_bin, args.config)
    if usage_after.get("active_assignments", 0) != 0:
        print("[probe] WARNING: non-zero active assignments detected; stopping only our probe sessions", flush=True)
        for r in results:
            force_stop_session(args.colab_bin, args.config, r["session"])
        time.sleep(2.0)
        usage_after = run_colab_usage(args.colab_bin, args.config)

    print("\n=== GPU Probe Summary ===", flush=True)
    header = "| GPU | Status | Device | VRAM | RAM | Alloc | GEMM TFLOPS | BERT-12L (bs64,L224) | CU/hr |"
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    print(header)
    print(sep)
    for r in results:
        if r["status"] == "ok":
            print(
                f"| {r['gpu_requested']} | OK | {r.get('gpu_name')} | {r.get('vram_gb')} GB | "
                f"{r.get('ram_gb')} GB | {r.get('alloc_sec')}s | "
                f"{r.get('gemm_tflops')} ({r.get('gemm_dtype')}) | "
                f"{r.get('bert12l_samples_per_sec')} samp/s ({r.get('bert12l_step_ms')}ms) | "
                f"{r.get('cu_per_hr')} |"
            )
        else:
            err_short = (r.get("error") or "").replace("\n", " ")[:70]
            print(f"| {r['gpu_requested']} | {r['status']} | - | - | - | - | - | - | {err_short} |")

    print(
        f"\n[probe] End usage: balance={usage_after.get('balance')} CU, "
        f"rate={usage_after.get('rate_per_hr')}/hr, "
        f"active={usage_after.get('active_assignments')}",
        flush=True,
    )

    payload = {
        "usage_before": usage_before,
        "usage_after": usage_after,
        "results": results,
    }
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[probe] Saved report -> {out_p}", flush=True)

    return 0 if usage_after.get("active_assignments", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
