#!/usr/bin/env python3
"""Lock-respecting keepalive pinger for live Colab A100 / TPU runtimes.

NEVER stops any runtime. For each requested endpoint:
  1. Checks runner.py's exclusive POSIX flock (`/tmp/colab_v12_ep_lock_<ep>.lock`).
     If another active runner holds the lock (e.g. training/eval in progress), skips
     touching that runtime so there is zero collision (the active runner's poller
     already maintains kernel liveness).
  2. Verifies the endpoint is still listed in `colab sessions`.
  3. If idle & live, briefly acquires the config + endpoint locks via ColabRunner,
     hydrates the session token, sends a lightweight kernel execution ping, and
     releases locks immediately.

Exit codes:
  0 = all requested endpoints are live (BUSY/locked or PING_OK)
  2 = one or more requested endpoints are MISSING from Colab or failed to ping
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import runner  # noqa: E402


def _run_colab(colab_bin: str, cfg: str, args: list[str], timeout: float = 30.0) -> tuple[int, str]:
    proc = subprocess.run(
        [colab_bin, "--config", cfg] + args,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")


def _ep_short_tag(endpoint: str) -> str:
    return hashlib.sha256(endpoint.encode("utf-8")).hexdigest()[:8]


def ping_endpoint(colab_bin: str, endpoint: str, live_map: dict[str, dict[str, str]]) -> tuple[str, str]:
    holder = runner._probe_lock_holder(runner._endpoint_lock_path(endpoint))
    if holder is not None:
        return (
            "BUSY",
            f"locked by pid={holder.get('pid')} session={holder.get('session')!r} (started {holder.get('started_at')})",
        )

    if endpoint not in live_map:
        return ("MISSING", "not listed in `colab sessions` on server")

    tag = _ep_short_tag(endpoint)
    sess = f"ka-{tag}"
    cfg = f"/tmp/colab_keepalive_{tag}.json"
    cr = runner.ColabRunner(colab_bin=colab_bin, config_path=cfg, session=sess, chunk_mb=4)
    try:
        try:
            cr.acquire_config_lock()
        except RuntimeError as exc:
            return ("BUSY", str(exc))
        try:
            cr.attach_existing(attach_endpoint=endpoint)
        except RuntimeError as exc:
            msg = str(exc)
            if "currently locked by active local runner" in msg:
                return ("BUSY", msg)
            return ("ERROR", msg)

        # attach_existing() already called ping_kernel("attach"), verify explicit ping if needed
        ok = cr.ping_kernel("keepalive")
        if not ok:
            time.sleep(2.0)
            ok = cr.ping_kernel("keepalive_retry")
        if ok:
            hw = live_map[endpoint].get("hardware", "?")
            var = live_map[endpoint].get("variant", "?")
            return ("PING_OK", f"{hw}/{var} kernel liveness refreshed")
        return ("PING_FAIL", "kernel keepalive ping returned False")
    finally:
        cr.release_locks()


def main() -> int:
    ap = argparse.ArgumentParser(description="Lock-respecting keepalive for live Colab GPU/TPU endpoints.")
    ap.add_argument("--endpoint", action="append", required=True, help="Colab endpoint ID (repeatable)")
    ap.add_argument("--colab-bin", default=runner.DEFAULT_COLAB_BIN, help="Path to colab CLI")
    args = ap.parse_args()

    probe_cfg = "/tmp/colab_keepalive_probe.json"
    rc_s, out_s = _run_colab(args.colab_bin, probe_cfg, ["sessions"])
    rc_u, out_u = _run_colab(args.colab_bin, probe_cfg, ["usage"])

    assignments = runner.parse_sessions_output(out_s) if rc_s == 0 else []
    live_map = {a["endpoint"]: a for a in assignments}
    usage = runner._parse_usage_text(out_u) if rc_u == 0 else {}

    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    bal = usage.get("balance", "?")
    rate = usage.get("rate_per_hr", "?")
    act = usage.get("active_assignments", len(assignments))
    print(f"[keepalive {ts}] balance={bal} CU | rate={rate} CU/hr | active={act}", flush=True)

    had_problem = False
    for ep in args.endpoint:
        status, detail = ping_endpoint(args.colab_bin, ep, live_map)
        print(f"[keepalive {ts}] {ep}: {status} ({detail})", flush=True)
        if status not in ("BUSY", "PING_OK"):
            had_problem = True
    return 2 if had_problem else 0


if __name__ == "__main__":
    raise SystemExit(main())
