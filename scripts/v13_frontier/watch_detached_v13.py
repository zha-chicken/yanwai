#!/usr/bin/env python3
"""Resilient re-attach watcher for a live detached Colab job (holds endpoint lock + keepalive + streams log)."""

from __future__ import annotations

import argparse
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path


def run_colab_exec(config: str, session: str, code: str, timeout: float = 45.0) -> tuple[int, str]:
    cmd = [
        "/Users/benjamin/.local/bin/colab",
        "--config",
        config,
        "exec",
        "-s",
        session,
        "--timeout",
        str(int(timeout)),
    ]
    try:
        p = subprocess.run(cmd, input=code, text=True, capture_output=True, timeout=timeout + 20)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "LOCAL_TIMEOUT"
    except Exception as exc:
        return 1, f"LOCAL_EXC: {exc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--local-log", required=True)
    ap.add_argument("--poll-sec", type=int, default=60)
    ap.add_argument("--max-consec-err", type=int, default=60)
    args = ap.parse_args()

    lock_path = Path(f"/tmp/colab_v12_ep_lock_{args.endpoint}.lock")
    lock_fp = lock_path.open("a+", encoding="utf-8")
    fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(f"[watch] Acquired endpoint lock: {lock_path}", flush=True)

    # Discover exact remote job log + rc file via /proc/<pid>/fd/1 or newest /tmp/*job*.log
    discover_code = """
import glob, os, subprocess
log_p = ""
ps = subprocess.check_output("ps -eo pid,cmd | grep -E 'train_gemini_v1|train_llm_pragmatics|train_early_fusion|export_onnx_int8|eval_v13_suite|_colab_job_' | grep -v grep || true", shell=True, text=True).strip()
for ln in ps.splitlines():
    pid = ln.strip().split()[0]
    try:
        t = os.readlink(f"/proc/{pid}/fd/1")
        if t.endswith(".log"):
            log_p = t
            break
    except Exception:
        pass
if not log_p:
    cands = sorted(glob.glob("/tmp/*job*.log") + glob.glob("/content/_colab_job_*.log") + glob.glob("/content/yanwai/*job*.log"), key=os.path.getmtime, reverse=True)
    if cands:
        log_p = cands[0]
rc_p = log_p[:-4] + ".rc" if log_p.endswith(".log") else ""
print(f"DISCOVERED log={log_p} rc={rc_p}")
"""
    rc, out = run_colab_exec(args.config, args.session, discover_code, timeout=35)
    remote_log, remote_rc = "", ""
    for ln in out.splitlines():
        if ln.startswith("DISCOVERED "):
            for tok in ln.split()[1:]:
                if tok.startswith("log="):
                    remote_log = tok[4:]
                elif tok.startswith("rc="):
                    remote_rc = tok[3:]
    print(f"[watch] Remote log={remote_log!r} rc={remote_rc!r}", flush=True)
    if not remote_log:
        print(f"[watch] ERROR: could not locate remote job log. Raw output:\n{out}", flush=True)
        sys.exit(2)

    local_log = Path(args.local_log)
    local_log.parent.mkdir(parents=True, exist_ok=True)
    offset = 0
    # Start offset near current end of remote log (minus 2 KB overlap so we see current status cleanly)
    init_code = f"import os; sz=os.path.getsize({remote_log!r}) if os.path.exists({remote_log!r}) else 0; print('SIZE', sz)"
    rc0, out0 = run_colab_exec(args.config, args.session, init_code, timeout=30)
    for ln in out0.splitlines():
        if ln.startswith("SIZE "):
            offset = max(0, int(ln.split()[1]) - 2048)

    consec_err = 0
    while True:
        poll_code = f"""
import os, subprocess
lp, rp, off = {remote_log!r}, {remote_rc!r}, {offset}
data = b""
sz = os.path.getsize(lp) if os.path.exists(lp) else 0
if sz > off:
    with open(lp, "rb") as f:
        f.seek(off)
        data = f.read(262144)
done_rc = open(rp).read().strip() if (rp and os.path.exists(rp)) else ""
alive = subprocess.check_output("ps aux | grep -E 'train_gemini_v1|train_llm_pragmatics|train_early_fusion|export_onnx_int8|eval_v13_suite|_colab_job_' | grep -v grep | wc -l", shell=True, text=True).strip()
print(f"__HDR__ new_off={{off + len(data)}} done_rc={{done_rc}} alive={{alive}}")
if data:
    print(data.decode("utf-8", errors="replace"), end="", flush=True)
"""
        rc_p, out_p = run_colab_exec(args.config, args.session, poll_code, timeout=45)
        if rc_p != 0 or "__HDR__" not in out_p:
            consec_err += 1
            print(f"[watch {time.strftime('%H:%M:%S')}] Transient poll error ({consec_err}/{args.max_consec_err})", flush=True)
            if consec_err >= args.max_consec_err:
                print("[watch] Exceeded max consecutive poll errors; exiting!", flush=True)
                sys.exit(1)
            time.sleep(20)
            continue

        consec_err = 0
        lines = out_p.splitlines(keepends=True)
        hdr_idx = next(i for i, l in enumerate(lines) if l.startswith("__HDR__"))
        hdr = lines[hdr_idx].strip()
        body = "".join(lines[hdr_idx + 1 :])
        done_rc = ""
        alive = 1
        for tok in hdr.split()[1:]:
            if tok.startswith("new_off="):
                offset = int(tok.split("=", 1)[1])
            elif tok.startswith("done_rc="):
                done_rc = tok.split("=", 1)[1]
            elif tok.startswith("alive="):
                alive = int(tok.split("=", 1)[1])
        if body:
            sys.stdout.write(body)
            sys.stdout.flush()
            with local_log.open("a", encoding="utf-8") as lf:
                lf.write(body)
        if done_rc != "" or alive == 0:
            print(f"\n[watch {time.strftime('%H:%M:%S')}] Remote job finished! done_rc={done_rc!r} alive={alive}", flush=True)
            sys.exit(int(done_rc) if done_rc.lstrip("-").isdigit() else 0)
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
