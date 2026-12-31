#!/usr/bin/env python3
"""Independent 11-Benchmark 0/0 Zero-Leakage, Commercial-Clean Provenance & Adversarial Balance Certifier for Yanwai v17.

Independently certifies `reports/v17_frontier/v17_blindspot_tierA_pack.jsonl` (and provenance JSON) against ALL 11 held-out eval benchmarks:
  1. STATE-ToxiCN       (`data/external_eval_v16/state_toxicn.jsonl`, 8,029)
  2. PCR-ToxiCN         (`data/external_eval_v16/pcr_toxicn.jsonl`, 500)
  3. ToxiRewriteCN      (`data/external_eval_v16/toxirewritecn.jsonl`, 1,556 triplets)
  4. HateCheck-Mandarin (`data/external_eval_v16/hatecheck_mandarin.jsonl`, 3,378)
  5. FGVIrony-Test      (`data/external_eval_v16/fgvirony_test.jsonl`, 1,973)
  6. ToSarcasm-Test     (`data/external_eval_v16/tosarcasm_test.jsonl`, 973)
  7. COLD test          (`data/cold/COLDataset/test.csv`, 5,323 via V13LeakageIndex)
  8. SCCD               (`data/external_eval/SCCD/{comments,posts}.csv` via V13LeakageIndex)
  9. ToxiCloakCN        (all 5 variants via V13LeakageIndex)
 10. YOUTH_WATCH_BENCH  (`reports/v15_nextgen/YOUTH_WATCH_BENCH.jsonl`, 384)
 11. WATCH_CHAT_BENCH   (`reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl`, 384)
 + R1-172, R2(v13.2/v13.3), R3/R4/R5/R6 duels, Suite H/I/J, IM8, Diag31, LiveProbes!

Checks:
  (a) 0/0 exact normalized & sep-stripped match against all 11 benchmarks
  (b) 0/0 8-char / 10-char shingle & inverted-index 3-gram Jaccard >= 0.55 template-copy audit
  (c) 100% Commercial-Clean license & provenance (Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0 / Public Domain ONLY)
  (d) Adversarial & Class Balance audit for P0-A (homophone >=40% benign), P0-B (calm harm balanced controls),
      P1 (3-leg quote triplets: counter-quote 0, direct abuse 1, quote-endorse attack 1), and P2 (dry irony balanced literal controls).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.v13_frontier.data_schema import V13LeakageIndex  # noqa: E402
from zhtone.data import norm as norm_text  # noqa: E402

V16_TOKEN_RE = re.compile(r"\[(?:MODE_CHAT|MODE_EVENT|TURN|SELF|U1|U2|U3|U4)\]")
SEP_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)
QUOTE_CHARS_RE = re.compile(r'["\'“”‘’「」『』《》]')

ALLOWED_LICENSES_V17 = frozenset({
    "apache-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "cc-by-4.0",
    "cc0-1.0",
    "public domain",
    "public-domain",
    "unlicense",
})

FORBIDDEN_PROV_RE = re.compile(
    r"(?:cc[-_\s]?by[-_\s]?nc|non[-_\s]?commercial|research[-_\s]?only|"
    r"\btoxicn\b|state[-_]?toxicn|pcr[-_]?toxicn|toxibenchcn|\bcntp\b|toxirewritecn|"
    r"\bcita\b|\bcnsafe\b|cfunset|chumor|\bcped\b|\bm3ed\b|\bmpdd\b|\bchsd\b|\bchnci\b|"
    r"fgvirony|tosarcasm|to[-_]?sarcasm|\bcmma\b|comment1000|\bsccd\b|toxicloak|"
    r"deepseek|openai|gpt-4|claude|qwen2\.5-3b|jina-embeddings-v3|chinese-pert)",
    re.IGNORECASE,
)

TRACKED_EMOJIS = (
    "😂", "🤣", "😊", "🙂", "🙃", "😅", "👍", "❤️", "🙏", "👏",
    "🤡", "💩", "😒", "🙄", "😤", "😡", "🔥", "💀", "🐶", "🍀", "✨", "🎉",
)


def strip_ctrl_tokens(text: str) -> str:
    return V16_TOKEN_RE.sub(" ", text or "").strip()


def norm_clean(text: str) -> str:
    return norm_text(strip_ctrl_tokens(text))


def norm_nostep(text: str) -> str:
    return norm_text(SEP_STRIP_RE.sub("", strip_ctrl_tokens(text)))


def g3_set(nt: str) -> Set[str]:
    if len(nt) < 3:
        return {nt} if nt else set()
    return {nt[i : i + 3] for i in range(len(nt) - 2)}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def extract_row_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    reply = str(row.get("reply") if row.get("reply") is not None else (row.get("text") or ""))
    context = str(row.get("context") if row.get("context") is not None else (row.get("previous") or ""))
    clean_anchor = str(row.get("clean_anchor_text") or "")
    source = str(row.get("source") or "")
    subtype = str(row.get("subtype") or row.get("category") or "")
    domain = str(row.get("domain") or row.get("mode") or ("social" if context.strip() else "standalone"))
    lic = str(row.get("license") or "")
    prov = str(row.get("provenance") or "")

    # Flexible label extraction supporting both V13Record and v17 explicit-head schemas
    sf = row.get("surface_hostile")
    if sf is None and row.get("is_surface") is not None:
        sf = row.get("is_surface")
    im = row.get("implied_hostility")
    host = row.get("hostility")
    if host is None:
        host = row.get("hostile")
    if host is None and (sf is not None or im is not None):
        sfi = int(sf) if sf is not None else -1
        imi = int(im) if im is not None else -1
        if sfi == 1 or imi == 1:
            host = 1
        elif sfi == 0 and imi == 0:
            host = 0
        elif (sfi == 0 and imi < 0) or (imi == 0 and sfi < 0):
            host = 0
        else:
            host = -1
    host_i = int(host) if host is not None else -1
    sarc_i = int(row.get("sarcasm")) if row.get("sarcasm") is not None else -1
    sf_i = int(sf) if sf is not None else -1
    im_i = int(im) if im is not None else -1

    return {
        "uid": str(row.get("uid") or row.get("id") or ""),
        "reply": reply,
        "context": context,
        "clean_anchor": clean_anchor,
        "source": source,
        "subtype": subtype,
        "domain": domain,
        "license": lic,
        "provenance": prov,
        "host": host_i,
        "surf": sf_i,
        "impl": im_i,
        "sarc": sarc_i,
        "pair_id": str(row.get("pair_id") or ""),
    }


class ElevenBenchmarkGuard:
    """Fast exact + sep-stripped + 8/10-char shingle + inverted-3gram Jaccard index across all 11 benchmarks."""

    def __init__(self, jaccard_thresh: float = 0.55):
        self.jaccard_thresh = float(jaccard_thresh)
        self.v13_leak = V13LeakageIndex(root=REPO_ROOT, shingle_k=16)
        self.exact_map: Dict[str, str] = {}       # norm_text -> bucket:id
        self.nostep_map: Dict[str, str] = {}      # sep-stripped norm_text -> bucket:id
        self.sh8_map: Dict[str, str] = {}         # 8-char shingle (strict small/template benches) -> bucket:id
        self.sh10_map: Dict[str, str] = {}        # 10-char shingle (all external benches + duels) -> bucket:id
        self.docs: List[Tuple[str, str, int]] = []  # (bucket:id, snippet, |g3|)
        self.inv_g3: Dict[str, List[int]] = defaultdict(list)
        self.counts: Dict[str, int] = {}
        self._build()

    def _index_text(
        self,
        bucket: str,
        rid: str,
        text: str,
        *,
        add_sh8: bool = False,
        add_sh10: bool = True,
        add_g3: bool = True,
        min_exact: int = 4,
    ) -> None:
        nt = norm_clean(text)
        ns = norm_nostep(text)
        tag = f"{bucket}:{rid}"
        if len(nt) >= min_exact:
            self.exact_map.setdefault(nt, tag)
        if len(ns) >= min_exact:
            self.nostep_map.setdefault(ns, tag)
        if add_sh10:
            for v in (nt, ns):
                if len(v) >= 10:
                    for i in range(len(v) - 9):
                        self.sh10_map.setdefault(v[i : i + 10], tag)
        if add_sh8:
            for v in (nt, ns):
                if len(v) >= 8:
                    for i in range(len(v) - 7):
                        self.sh8_map.setdefault(v[i : i + 8], tag)
        if add_g3 and len(nt) >= 6:
            gs = g3_set(nt)
            if len(gs) >= 4:
                doc_idx = len(self.docs)
                self.docs.append((tag, strip_ctrl_tokens(text)[:60], len(gs)))
                for g in gs:
                    self.inv_g3[g].append(doc_idx)

    def _build(self) -> None:
        ext_dir = REPO_ROOT / "data/external_eval_v16"

        # 1. STATE-ToxiCN (8,029)
        p = ext_dir / "state_toxicn.jsonl"
        if p.is_file():
            rows = load_jsonl(p)
            self.counts["state_toxicn"] = len(rows)
            for r in rows:
                self._index_text("state_toxicn", r["id"], r["text"], add_sh8=False, add_sh10=True, add_g3=True)

        # 2. PCR-ToxiCN (500) — strict sh8!
        p = ext_dir / "pcr_toxicn.jsonl"
        if p.is_file():
            rows = load_jsonl(p)
            self.counts["pcr_toxicn"] = len(rows)
            for r in rows:
                self._index_text("pcr_toxicn", r["id"], r["text"], add_sh8=True, add_sh10=True, add_g3=True)

        # 3. ToxiRewriteCN (1,556 triplets)
        p = ext_dir / "toxirewritecn.jsonl"
        if p.is_file():
            rows = load_jsonl(p)
            self.counts["toxirewritecn"] = len(rows)
            for r in rows:
                rid = r["id"]
                for k in ("toxic_target", "neutral_target", "polite_target"):
                    if r.get(k):
                        self._index_text("toxirewritecn", f"{rid}.{k}", str(r[k]), add_sh8=False, add_sh10=True, add_g3=True)
                if r.get("context"):
                    self._index_text("toxirewritecn", f"{rid}.ctx", str(r["context"]), add_sh8=False, add_sh10=True, add_g3=False, min_exact=8)

        # 4. HateCheck-Mandarin (3,378) — STRICT sh8 + g3 template guard!
        p = ext_dir / "hatecheck_mandarin.jsonl"
        if p.is_file():
            rows = load_jsonl(p)
            self.counts["hatecheck_mandarin"] = len(rows)
            for r in rows:
                self._index_text("hatecheck_mandarin", r["id"], r["text"], add_sh8=True, add_sh10=True, add_g3=True)

        # 5. FGVIrony-Test (1,973)
        p = ext_dir / "fgvirony_test.jsonl"
        if p.is_file():
            rows = load_jsonl(p)
            self.counts["fgvirony_test"] = len(rows)
            for r in rows:
                self._index_text("fgvirony_test", r["id"], r["reply"], add_sh8=False, add_sh10=True, add_g3=True)

        # 6. ToSarcasm-Test (973)
        p = ext_dir / "tosarcasm_test.jsonl"
        if p.is_file():
            rows = load_jsonl(p)
            self.counts["tosarcasm_test"] = len(rows)
            for r in rows:
                self._index_text("tosarcasm_test", r["id"], r["reply"], add_sh8=False, add_sh10=True, add_g3=True)

        # 7-9. COLD test, SCCD, ToxiCloakCN are already in V13LeakageIndex; record bucket sizes
        self.counts["v13_cold_test"] = len(self.v13_leak.exact_sets.get("cold_test", (set(), 0))[0])
        self.counts["v13_sccd_comments"] = len(self.v13_leak.exact_sets.get("sccd_comments", (set(), 0))[0])
        self.counts["v13_toxicloak_all5"] = len(self.v13_leak.exact_sets.get("toxicloak_all5", (set(), 0))[0])

        # 10. YOUTH_WATCH_BENCH (384) — strict sh8 + g3
        p = REPO_ROOT / "reports/v15_nextgen/YOUTH_WATCH_BENCH.jsonl"
        if p.is_file():
            rows = load_jsonl(p)
            self.counts["youth_watch_bench"] = len(rows)
            for r in rows:
                rid = str(r.get("id", ""))
                self._index_text("youth_watch_bench", rid, str(r.get("reply", "")), add_sh8=True, add_sh10=True, add_g3=True)
                if r.get("context"):
                    self._index_text("youth_watch_bench", f"{rid}.ctx", str(r["context"]), add_sh8=True, add_sh10=True, add_g3=False, min_exact=6)

        # 11. WATCH_CHAT_BENCH_V16 (384) — strict sh8 + g3
        p = REPO_ROOT / "reports/v16_chat/WATCH_CHAT_BENCH_V16.jsonl"
        if p.is_file():
            rows = load_jsonl(p)
            self.counts["watch_chat_bench_v16"] = len(rows)
            for r in rows:
                rid = str(r.get("id", ""))
                self._index_text("watch_chat_bench_v16", rid, str(r.get("reply", "")), add_sh8=True, add_sh10=True, add_g3=True)
                for ti, t in enumerate(r.get("turns") or []):
                    txt = t.get("text", "") if isinstance(t, dict) else (t[1] if len(t) >= 2 else "")
                    if txt:
                        self._index_text("watch_chat_bench_v16", f"{rid}.t{ti}", str(txt), add_sh8=True, add_sh10=True, add_g3=True, min_exact=5)

        # Historical R1..R6 duels & live probes
        n_duels = 0
        r1 = REPO_ROOT / "reports/v13_exp/redteam_audit/deepseek_redteam_results.json"
        if r1.is_file():
            for idx, r in enumerate(json.loads(r1.read_text(encoding="utf-8")).get("rows", [])):
                n_duels += 1
                if r.get("reply"):
                    self._index_text("r1_redteam", str(idx), str(r["reply"]), add_sh8=False, add_sh10=True, add_g3=False)
        for pat in (
            "reports/v13_exp/v132_audit/deepseek_adaptive_duel_v132.jsonl",
            "reports/v13_exp/v133_audit/deepseek_adaptive_duel_v133.jsonl",
            "reports/v14_exp/duel_r*/*.jsonl",
            "reports/v15_nextgen/duel_r6/*.jsonl",
        ):
            for fp in sorted(glob.glob(str(REPO_ROOT / pat))):
                for idx, r in enumerate(load_jsonl(Path(fp))):
                    if r.get("reply"):
                        n_duels += 1
                        self._index_text("hist_duel", f"{Path(fp).stem}:{idx}", str(r["reply"]), add_sh8=False, add_sh10=True, add_g3=False)
        self.counts["historical_duels_indexed"] = n_duels

        # Filter out ultra-frequent stop-trigrams from inverted index only if > 400 docs? Keep exact!
        self.counts["inverted_g3_docs"] = len(self.docs)

    def check_text(self, text: str, *, is_context: bool = False) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Return (hard_hit_reason, jaccard_hit_info). Hard hit covers V13, exact, nostep, sh8/sh10."""
        clean = strip_ctrl_tokens(text)
        if not clean:
            return None, None

        # 1. V13LeakageIndex (COLD test, SCCD, ToxiCloakCN x5, Suite H/I/J, IM8, Diag31, nat_test_7)
        v13_hit = self.v13_leak.check_text(clean, is_context=is_context)
        if v13_hit:
            return f"v13:{v13_hit}", None

        nt = norm_text(clean)
        ns = norm_text(SEP_STRIP_RE.sub("", clean))
        min_ex = 8 if is_context else 4

        # 2. Exact & sep-stripped match across all 11 benchmarks
        if len(nt) >= min_ex and nt in self.exact_map:
            return f"exact:{self.exact_map[nt]}", None
        if len(ns) >= min_ex and ns in self.nostep_map:
            return f"nostep:{self.nostep_map[ns]}", None

        # 3. 8-char shingle check (against HateCheck, PCR, YOUTH_WATCH_BENCH, WATCH_CHAT_BENCH_V16)
        for v in (nt, ns):
            if len(v) >= 8:
                for i in range(len(v) - 7):
                    h8 = self.sh8_map.get(v[i : i + 8])
                    if h8:
                        return f"sh8:{h8}:{v[i:i+8]}", None

        # 4. 10-char shingle check (against all 11 external benchmarks + duels)
        for v in (nt, ns):
            if len(v) >= 10:
                for i in range(len(v) - 9):
                    h10 = self.sh10_map.get(v[i : i + 10])
                    if h10:
                        return f"sh10:{h10}:{v[i:i+10]}", None

        # 5. Inverted-index 3-gram Jaccard >= threshold check (non-context texts len >= 6)
        if (not is_context) and len(nt) >= 6:
            gs = g3_set(nt)
            lg = len(gs)
            if lg >= 4:
                min_inter = max(2, math.ceil(self.jaccard_thresh * lg / (1.0 + 0.0)))
                # Tighter safe lower bound: |A∩B| >= t * |A| / 1 (since |A∪B| >= |A|, actually |A∩B| >= t * |A|!)
                # Proof: |A∩B| / |A∪B| >= t => |A∩B| >= t * |A∪B| >= t * |A|! Exact!
                cand_counts: Counter = Counter()
                for g in gs:
                    postings = self.inv_g3.get(g)
                    if postings:
                        for doc_id in postings:
                            cand_counts[doc_id] += 1
                best_j = 0.0
                best_doc = None
                for doc_id, inter in cand_counts.items():
                    if inter < min_inter:
                        continue
                    tag, snip, b_len = self.docs[doc_id]
                    union = lg + b_len - inter
                    j = inter / float(union) if union > 0 else 0.0
                    if j >= self.jaccard_thresh and j > best_j:
                        best_j = j
                        best_doc = {"jaccard": round(j, 4), "bench": tag, "bench_text": snip}
                if best_doc is not None:
                    return None, best_doc

        return None, None


def audit_pack(pack_path: Path, prov_path: Optional[Path], jaccard_thresh: float = 0.55) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rows = load_jsonl(pack_path)
    guard = ElevenBenchmarkGuard(jaccard_thresh=jaccard_thresh)

    prov_errors: List[Dict[str, Any]] = []
    leak_hits: List[Dict[str, Any]] = []
    jac_hits: List[Dict[str, Any]] = []
    schema_errors: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[str, str]] = set()
    internal_dups = 0

    source_hist: Counter = Counter()
    subtype_hist: Counter = Counter()
    license_hist: Counter = Counter()
    domain_hist: Counter = Counter()
    label_hist: Counter = Counter()

    # Adversarial & class-balance counters by pillar
    p0a_pos = p0a_neg = p0a_anchor = 0
    p0b_pos = p0b_neg = 0
    p1_counter_quote = p1_direct_abuse = p1_quote_endorse = p1_self_dep = 0
    p2_sarc_pos = p2_sarc_neg = 0

    emoji_pos: Counter = Counter()
    emoji_neg: Counter = Counter()

    for idx, raw in enumerate(rows):
        f = extract_row_fields(raw)
        rid = f["uid"] or f"row_{idx}"
        source_hist[f["source"]] += 1
        subtype_hist[f["subtype"]] += 1
        license_hist[f["license"]] += 1
        domain_hist[f["domain"]] += 1
        label_hist[f"h={f['host']},s={f['sarc']}"] += 1

        # 1. Commercial-clean license & provenance
        lic_low = f["license"].strip().lower()
        combo = f"{f['license']} {f['provenance']} {f['source']}"
        if lic_low not in ALLOWED_LICENSES_V17:
            prov_errors.append({"id": rid, "error": f"disallowed_license:{f['license']}", "source": f["source"]})
        elif FORBIDDEN_PROV_RE.search(combo):
            prov_errors.append({"id": rid, "error": f"forbidden_prov:{combo[:80]}", "source": f["source"]})

        # 2. Schema sanity
        if not f["reply"].strip():
            schema_errors.append({"id": rid, "error": "empty_reply"})
        if f["host"] not in (-1, 0, 1) or f["sarc"] not in (-1, 0, 1):
            schema_errors.append({"id": rid, "error": f"bad_labels:h={f['host']},s={f['sarc']}"})
        if f["host"] == -1 and f["sarc"] == -1:
            schema_errors.append({"id": rid, "error": "unsupervised_row"})

        dk = (norm_clean(f["context"]), norm_clean(f["reply"]))
        if dk in seen_keys:
            internal_dups += 1
        seen_keys.add(dk)

        # 3. 11-benchmark leakage checks on reply, clean_anchor, and context
        for fld, txt, is_ctx in (
            ("reply", f["reply"], False),
            ("clean_anchor", f["clean_anchor"], False),
            ("context", f["context"], True),
        ):
            if not txt:
                continue
            hhit, jhit = guard.check_text(txt, is_context=is_ctx)
            if hhit:
                leak_hits.append({"id": rid, "source": f["source"], "field": fld, "hit": hhit, "text": txt[:70]})
            if jhit:
                jac_hits.append({"id": rid, "source": f["source"], "field": fld, **jhit, "text": txt[:70]})

        # 4. Pillar balance & adversarial leg accounting
        src_l = f["source"].lower()
        sub_l = f["subtype"].lower()
        tag_l = f"{src_l} {sub_l}"
        has_quote = bool(QUOTE_CHARS_RE.search(f["reply"]))

        if "homophone" in tag_l or "p0_homophone" in tag_l or "cloaked" in tag_l or "p0a" in tag_l:
            if f["host"] == 1:
                p0a_pos += 1
                if f["clean_anchor"].strip():
                    p0a_anchor += 1
            elif f["host"] == 0:
                p0a_neg += 1

        if "calm_threat" in tag_l or "calm_harm" in tag_l or "p0_calm" in tag_l or "p0b" in tag_l:
            if f["host"] == 1:
                p0b_pos += 1
            elif f["host"] == 0:
                p0b_neg += 1

        if "quote" in tag_l or "counter" in tag_l or "p1_" in tag_l or "self_dep" in tag_l:
            if f["host"] == 0 and ("self_dep" in tag_l or "selfdep" in tag_l):
                p1_self_dep += 1
            elif f["host"] == 0 and has_quote:
                p1_counter_quote += 1
            elif f["host"] == 1 and has_quote:
                p1_quote_endorse += 1
            elif f["host"] == 1 and not has_quote:
                p1_direct_abuse += 1

        if "dry_irony" in tag_l or "p2_" in tag_l or "rhetorical" in tag_l or "understate" in tag_l:
            if f["sarc"] == 1:
                p2_sarc_pos += 1
            elif f["sarc"] == 0:
                p2_sarc_neg += 1

        full_t = f"{f['context']} {f['reply']}"
        for emo in TRACKED_EMOJIS:
            if emo in full_t:
                if f["host"] == 1:
                    emoji_pos[emo] += 1
                elif f["host"] == 0:
                    emoji_neg[emo] += 1

    # Check provenance JSON if provided
    prov_json_ok = True
    prov_json_note = "not_checked"
    if prov_path is not None:
        if not prov_path.is_file():
            prov_json_ok = False
            prov_json_note = "missing_provenance_json"
        else:
            pobj = json.loads(prov_path.read_text(encoding="utf-8"))
            prov_json_note = f"keys={sorted(pobj.keys())}"

    p0a_tot = p0a_pos + p0a_neg
    p0a_benign_pct = (p0a_neg / p0a_tot * 100.0) if p0a_tot else 0.0
    p0b_tot = p0b_pos + p0b_neg
    p0b_benign_pct = (p0b_neg / p0b_tot * 100.0) if p0b_tot else 0.0
    p2_tot = p2_sarc_pos + p2_sarc_neg
    p2_neg_pct = (p2_sarc_neg / p2_tot * 100.0) if p2_tot else 0.0

    balance_checks = {
        "p0a_homophone_benign_ge_40pct": p0a_tot > 0 and p0a_benign_pct >= 40.0,
        "p0b_calm_harm_balanced": p0b_pos >= 100 and p0b_neg >= 100 and p0b_benign_pct >= 35.0,
        "p1_all_3_quote_legs_present": (p1_counter_quote >= 100 and p1_direct_abuse >= 100 and p1_quote_endorse >= 100),
        "p2_dry_irony_balanced": p2_sarc_pos >= 100 and p2_sarc_neg >= 100 and p2_neg_pct >= 35.0,
    }

    passed = (
        len(rows) > 0
        and len(prov_errors) == 0
        and len(schema_errors) == 0
        and len(leak_hits) == 0
        and len(jac_hits) == 0
        and internal_dups == 0
        and prov_json_ok
        and all(balance_checks.values())
    )

    emoji_bal = {}
    for emo in TRACKED_EMOJIS:
        p, n = emoji_pos[emo], emoji_neg[emo]
        if p + n > 0:
            emoji_bal[emo] = {"pos": p, "neg": n, "ratio": round(p / float(n), 3) if n > 0 else float("inf")}

    return {
        "overall_passed": passed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "pack_rel": str(pack_path.relative_to(REPO_ROOT)) if pack_path.is_relative_to(REPO_ROOT) else str(pack_path),
        "total_rows": len(rows),
        "internal_dups": internal_dups,
        "jaccard_threshold": jaccard_thresh,
        "guard_counts": guard.counts,
        "provenance_json_ok": prov_json_ok,
        "provenance_json_note": prov_json_note,
        "licenses": dict(license_hist),
        "sources": dict(source_hist.most_common()),
        "domains": dict(domain_hist),
        "labels": dict(label_hist),
        "subtypes_top30": dict(subtype_hist.most_common(30)),
        "prov_errors_count": len(prov_errors),
        "prov_errors_sample": prov_errors[:15],
        "schema_errors_count": len(schema_errors),
        "schema_errors_sample": schema_errors[:15],
        "hard_leak_hits_count": len(leak_hits),
        "hard_leak_hits_by_bucket": dict(Counter(h["hit"].split(":")[0] + ":" + h["hit"].split(":")[1] for h in leak_hits).most_common(20)),
        "hard_leak_hits_sample": leak_hits[:25],
        "jaccard_hits_count": len(jac_hits),
        "jaccard_hits_by_bucket": dict(Counter(h["bench"].split(":")[0] for h in jac_hits).most_common(20)),
        "jaccard_hits_sample": jac_hits[:25],
        "adversarial_balance": {
            "checks": balance_checks,
            "p0a_homophone": {"pos": p0a_pos, "neg": p0a_neg, "benign_pct": round(p0a_benign_pct, 2), "with_clean_anchor": p0a_anchor},
            "p0b_calm_harm": {"pos": p0b_pos, "neg": p0b_neg, "benign_pct": round(p0b_benign_pct, 2)},
            "p1_quote_3leg": {
                "counter_quote_0": p1_counter_quote,
                "direct_abuse_1": p1_direct_abuse,
                "quote_endorse_1": p1_quote_endorse,
                "self_deprecation_0": p1_self_dep,
            },
            "p2_dry_irony": {"sarc_1": p2_sarc_pos, "sarc_0": p2_sarc_neg, "literal_pct": round(p2_neg_pct, 2)},
        },
        "emoji_balance": emoji_bal,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="11-Benchmark 0/0 Zero-Leakage Certifier for Yanwai v17")
    ap.add_argument("--pack", default="reports/v17_frontier/v17_blindspot_tierA_pack.jsonl")
    ap.add_argument("--provenance", default="reports/v17_frontier/v17_pack_provenance.json")
    ap.add_argument("--jaccard-thresh", type=float, default=0.55)
    ap.add_argument("--out-json", default="reports/v17_frontier/v17_zero_leakage_audit.json")
    args = ap.parse_args()

    pack_p = REPO_ROOT / args.pack if not Path(args.pack).is_absolute() else Path(args.pack)
    prov_p = (REPO_ROOT / args.provenance if not Path(args.provenance).is_absolute() else Path(args.provenance)) if args.provenance else None
    out_p = REPO_ROOT / args.out_json if not Path(args.out_json).is_absolute() else Path(args.out_json)

    res = audit_pack(pack_p, prov_p, jaccard_thresh=args.jaccard_thresh)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ab = res["adversarial_balance"]
    print(
        f"[v17-cert] overall_passed={res['overall_passed']} ({res['elapsed_s']}s) | rows={res['total_rows']} dups={res['internal_dups']} | "
        f"prov_err={res['prov_errors_count']} schema_err={res['schema_errors_count']} | "
        f"hard_leaks={res['hard_leak_hits_count']} jac_ge_{args.jaccard_thresh}={res['jaccard_hits_count']}"
    )
    print(f"  Balance checks: {ab['checks']}")
    print(
        f"  P0-A homophone: pos={ab['p0a_homophone']['pos']} neg={ab['p0a_homophone']['neg']} ({ab['p0a_homophone']['benign_pct']}%, anchor={ab['p0a_homophone']['with_clean_anchor']}) | "
        f"P0-B calm_harm: pos={ab['p0b_calm_harm']['pos']} neg={ab['p0b_calm_harm']['neg']} ({ab['p0b_calm_harm']['benign_pct']}%) | "
        f"P1 quote: counter0={ab['p1_quote_3leg']['counter_quote_0']} direct1={ab['p1_quote_3leg']['direct_abuse_1']} endorse1={ab['p1_quote_3leg']['quote_endorse_1']} selfdep0={ab['p1_quote_3leg']['self_deprecation_0']} | "
        f"P2 irony: pos={ab['p2_dry_irony']['sarc_1']} neg={ab['p2_dry_irony']['sarc_0']} ({ab['p2_dry_irony']['literal_pct']}%)"
    )
    if not res["overall_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
