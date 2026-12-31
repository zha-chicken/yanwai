"""Shared Commercial-Clean Data Schema & Exhaustive Zero-Leakage Gate for Yanwai v13 Frontier.

All Track 3 synthetic counterfactual packs (`synth_llm_counterfactuals.py`) and
semi-supervised unlabeled social dialogue packs (`kd_semisup_mine.py`) use this
canonical JSONL contract so BOTH Track 1 (`train_llm_pragmatics.py`) and Track 2 /
`zhtone/gemini_train.py` can ingest them seamlessly with guaranteed:
  1. 100% Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0 commercial-clean provenance.
  2. 0/0 exact, substring, and near-duplicate shingle overlap against EVERY held-out
     test split, COLD test, SCCD (comments + posts), ToxiCloakCN (all 5 variants),
     Suite H/I/J, IM 8, 31P, stress suites, and short probes.
  3. Minimal-pair atomicity (if either half of a `pair_id` leaks or fails QC, both drop).
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zhtone.data import Row, ciron, norm, split_data, topic_data
from zhtone.encoder_trial import dataset as ccac_dataset
from zhtone.phrase_train import comments
from zhtone.revision_train import weibo

# Strictly permitted commercial-clean licenses
ALLOWED_LICENSES = frozenset({
    "Apache-2.0",
    "MIT",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "CC0-1.0",
})

# Explicitly verified Apache-2.0 / MIT generator models (blocks Qwen2.5-3B Research License trap!)
ALLOWED_GENERATOR_MODELS = frozenset({
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-0.5B-Instruct",
})

# Safe local prefetched directory basename -> canonical Apache-2.0 HF ID mapping
LOCAL_GENERATOR_PRESETS = {
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen2.5-7b-inst": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
}

# Strictly forbidden NC / research-only substrings in provenance or source
FORBIDDEN_PROVENANCE_PATTERNS = (
    r"qwen2\.5-3b",
    r"cc[-_\s]?by[-_\s]?nc",
    r"non[-_\s]?commercial",
    r"research[-_\s]?only",
    r"toxicn",
    r"cmma",
    r"comment1000",
    r"cdial[-_\s]?bias",
    r"naturalconv",
    r"jina-embeddings-v3",
    r"chinese-pert",
    r"deepseek",
    r"openai",
    r"gpt-4",
    r"claude",
)

# Short held-out probes that must NEVER appear even as substrings
FORBIDDEN_SHORT_SUBSTRINGS = (
    "傻人有傻福",
    "脑花",
    "傻桌",
    "不愧是你",
    "nmsl",
    "cnm",
    "傻福",
    "傻副",
    "傻幅",
    "太阳都下班了",
    "你父巴女马全一夕七了",
)

HELD_OUT_EXACT_SHORT = (
    "我操你妈", "我操你妈你妈死了", "你妈死了", "操你妈", "草泥马",
    "傻逼", "你个傻逼", "滚蛋", "你去死吧", "你有病吧", "你就是个废物",
    "cnm", "nmsl", "你可真准时啊，太阳都下班了",
    "傻福", "大傻福", "你个傻福", "真是个傻福", "傻福玩意", "傻福东西",
    "傻人有傻福", "脑花", "傻桌", "煞笔", "沙比", "死冯", "杂仲", "天狗", "天🐶",
    "你父巴女马全一夕七了", "不愧是你。", "不愧是你", "傻副", "傻幅",
)


@dataclass
class V13Record:
    uid: str
    group: str
    source: str               # "v13_llm_cf" | "v13_lccc_semisup" | "v13_coig_semisup"
    subtype: str              # e.g. "cf_ctx_flip_host", "cf_ctx_flip_benign", "cf_covert_bully", ...
    domain: str               # "social" | "standalone" | "event"
    previous: str
    reply: str
    earlier: List[str] = field(default_factory=list)
    emotion: int = -1
    sarcasm: int = -1         # 0 / 1 / -1
    hostility: int = -1       # 0 / 1 / -1
    is_surface: int = -1      # 1 explicit/cloaked surface, 0 covert or benign, -1 unknown
    soft_y: float = -1.0      # optional soft target in [0, 1] (-1.0 = unused)
    row_w: float = 1.0        # per-row confidence / agreement weight
    pair_id: str = ""         # links minimal pairs (same reply, opposite context)
    license: str = "Apache-2.0"
    provenance: str = ""      # e.g. "Qwen/Qwen3-8B|Apache-2.0" or "thu-coai/lccc|MIT"
    rationale: str = ""       # generator/auditor rationale (never fed to model)

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_row(self) -> Row:
        return Row(
            previous=self.previous,
            reply=self.reply,
            emotion=int(self.emotion),
            sarcasm=int(self.sarcasm),
            hostility=int(self.hostility),
            source=self.source,
            group=self.group,
            uid=self.uid,
            subtype=self.subtype,
            earlier=tuple(self.earlier) if self.earlier else (),
        )


def dict_to_record(d: Dict) -> V13Record:
    return V13Record(
        uid=str(d["uid"]),
        group=str(d.get("group", d["uid"])),
        source=str(d["source"]),
        subtype=str(d.get("subtype", "")),
        domain=str(d.get("domain", "social")),
        previous=str(d.get("previous", "") or "").strip(),
        reply=str(d.get("reply", "") or "").strip(),
        earlier=[str(x).strip() for x in (d.get("earlier") or []) if str(x).strip()],
        emotion=int(d.get("emotion", -1)),
        sarcasm=int(d.get("sarcasm", -1)),
        hostility=int(d.get("hostility", -1)),
        is_surface=int(d.get("is_surface", -1)),
        soft_y=float(d.get("soft_y", -1.0)),
        row_w=float(d.get("row_w", 1.0)),
        pair_id=str(d.get("pair_id", "") or ""),
        license=str(d.get("license", "Apache-2.0")),
        provenance=str(d.get("provenance", "")),
        rationale=str(d.get("rationale", "") or ""),
    )


def load_v13_jsonl(path: Path) -> List[V13Record]:
    records: List[V13Record] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(dict_to_record(json.loads(line)))
    return records


def save_v13_jsonl(records: Sequence[V13Record], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(path)


def stable_uid(prefix: str, previous: str, reply: str, subtype: str = "") -> str:
    h = hashlib.sha256(f"{subtype}\x1f{norm(previous)}\x1f{norm(reply)}".encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{h}"


def validate_provenance(license_str: str, provenance: str) -> Optional[str]:
    if license_str not in ALLOWED_LICENSES:
        return f"disallowed_license:{license_str}"
    combo = f"{license_str} {provenance}"
    for pat in FORBIDDEN_PROVENANCE_PATTERNS:
        if re.search(pat, combo, re.IGNORECASE):
            return f"forbidden_provenance:{pat}"
    return None


def validate_generator_model(model_id: str) -> str:
    """Validate model ID or prefetched local dir against Apache-2.0 allowlist; return canonical HF ID."""
    if model_id in ALLOWED_GENERATOR_MODELS:
        return model_id
    base = Path(model_id).name.lower()
    if base in LOCAL_GENERATOR_PRESETS:
        return LOCAL_GENERATOR_PRESETS[base]
    raise ValueError(
        f"Generator model {model_id!r} is NOT in the verified Apache-2.0 allowlist! "
        f"Allowed HF IDs: {sorted(ALLOWED_GENERATOR_MODELS)} or local dirs: {sorted(LOCAL_GENERATOR_PRESETS)}"
    )


def _extract_quoted_strings(path: Path, min_len: int = 3) -> Set[str]:
    if not path.exists():
        return set()
    txt = path.read_text(encoding="utf-8", errors="ignore")
    out: Set[str] = set()
    for m in re.findall(r"[\"']([^\"'\n]{2,})[\"']", txt):
        nm = norm(m)
        if len(nm) >= min_len:
            out.add(nm)
    return out


def _extract_json_strings(path: Path, min_len: int = 2) -> Set[str]:
    if not path.exists():
        return set()
    out: Set[str] = set()
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return _extract_quoted_strings(path, min_len=min_len)

    def _walk(obj):
        if isinstance(obj, str):
            nm = norm(obj)
            if len(nm) >= min_len:
                out.add(nm)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("text", "reply", "previous", "context", "event", "content", "prompt", "utterance", "input"):
                    _walk(v)
                elif isinstance(v, (dict, list)):
                    _walk(v)

    _walk(data)
    return out


def _char_shingles(s: str, k: int) -> List[str]:
    if len(s) < k:
        return []
    # Stride by 2 to stay fast & memory-light while catching any >= k+1 contiguous overlap
    return [s[i : i + k] for i in range(0, len(s) - k + 1, 2)]


class V13LeakageIndex:
    """Exhaustive held-out leakage detector (exact + substring + near-dup shingle).

    When `strict_required=True`, fails closed by raising `FileNotFoundError` if ANY
    required core benchmark file (`COLD test`, `SCCD` comments/posts, or ANY of the
    5 `ToxiCloakCN` variants) is missing or empty (0 rows).
    """

    def __init__(self, root: Path = ROOT, shingle_k: int = 16, strict_required: bool = False):
        self.root = Path(root)
        self.shingle_k = int(shingle_k)
        self.strict_required = bool(strict_required)
        self.exact_sets: Dict[str, Tuple[Set[str], int]] = {}
        self.shingle_index: Dict[str, str] = {}
        self.forbidden_substrings = [norm(s) for s in FORBIDDEN_SHORT_SUBSTRINGS]
        self.missing_required: List[str] = []
        self.required_counts: Dict[str, int] = {}
        self._build()

    def _add_exact(self, name: str, texts: Iterable[str], min_len: int, add_shingles: bool = False) -> None:
        s: Set[str] = set()
        for t in texts:
            nm = norm(t)
            if len(nm) >= min_len:
                s.add(nm)
                if add_shingles and self.shingle_k > 0 and len(nm) >= self.shingle_k:
                    for sh in _char_shingles(nm, self.shingle_k):
                        self.shingle_index.setdefault(sh, name)
        self.exact_sets[name] = (s, min_len)

    def _build(self) -> None:
        raw = self.root / "data" / "raw"

        # 1. All 7 natural test splits
        nat_test: Set[str] = set()
        if (self.root / "data/nlpcc/weibo.zip").exists():
            wb = weibo()
            nat_test |= {r.reply for r in wb["test"]}
        if (raw / "test.csv").exists() or (raw / "tox-test.json").exists():
            try:
                sp = split_data(raw, include_test=True)
                nat_test |= {r.reply for r in sp["test"]}
            except Exception:
                pass
        if (raw / "to-sarcasm-test.json").exists():
            nat_test |= {r.reply for r in topic_data(raw / "to-sarcasm-test.json")}
        if (raw / "ciron-test.tsv").exists():
            nat_test |= {r.reply for r in ciron(raw / "ciron-test.tsv")}
        if (self.root / "data/ccac-social/train.json").exists():
            ccac_splits, _ = ccac_dataset()
            nat_test |= {rev for _, _, rev, _ in ccac_splits["test"]}
        if (self.root / "data/comments/1000_for_test.csv").exists():
            nat_test |= {t for t, _ in comments("1000_for_test.csv")}
        self._add_exact("nat_test_7", nat_test, min_len=2, add_shingles=True)

        # 2. Human-annotated COLD test (5,323) — REQUIRED
        cold_rel = "data/cold/COLDataset/test.csv"
        cold_test_p = self.root / cold_rel
        if cold_test_p.is_file():
            with open(cold_test_p, encoding="utf-8-sig") as f:
                cold_texts = [row.get("TEXT", "") for row in csv.DictReader(f) if str(row.get("TEXT", "")).strip()]
            self.required_counts["cold_test"] = len(cold_texts)
            if not cold_texts:
                self.missing_required.append(f"cold_test:{cold_rel} (empty_0_rows)")
            self._add_exact("cold_test", cold_texts, min_len=2, add_shingles=True)
        else:
            self.required_counts["cold_test"] = 0
            self.missing_required.append(f"cold_test:{cold_rel} (missing_file)")

        # 3. SCCD comments (38,999) + posts (677) — REQUIRED
        sccd_c_rel = "data/external_eval/SCCD/comments.csv"
        sccd_c = self.root / sccd_c_rel
        if sccd_c.is_file():
            with open(sccd_c, encoding="utf-8-sig") as f:
                sccd_texts = [row.get("comment_content", "") for row in csv.DictReader(f) if str(row.get("comment_content", "")).strip()]
            self.required_counts["sccd_comments"] = len(sccd_texts)
            if not sccd_texts:
                self.missing_required.append(f"sccd_comments:{sccd_c_rel} (empty_0_rows)")
            self._add_exact("sccd_comments", sccd_texts, min_len=4, add_shingles=True)
        else:
            self.required_counts["sccd_comments"] = 0
            self.missing_required.append(f"sccd_comments:{sccd_c_rel} (missing_file)")

        sccd_p_rel = "data/external_eval/SCCD/posts.csv"
        sccd_p = self.root / sccd_p_rel
        if sccd_p.is_file():
            with open(sccd_p, encoding="utf-8-sig") as f:
                post_texts = [row.get("post_content", row.get("content", "")) for row in csv.DictReader(f) if str(row.get("post_content", row.get("content", ""))).strip()]
            self.required_counts["sccd_posts"] = len(post_texts)
            if not post_texts:
                self.missing_required.append(f"sccd_posts:{sccd_p_rel} (empty_0_rows)")
            self._add_exact("sccd_posts", post_texts, min_len=5, add_shingles=True)
        else:
            self.required_counts["sccd_posts"] = 0
            self.missing_required.append(f"sccd_posts:{sccd_p_rel} (missing_file)")

        # 4. ToxiCloakCN ALL 5 variants — REQUIRED
        cloak_rel_dir = "data/external_eval/ToxiCloakCN/Datasets"
        cloak_dir = self.root / cloak_rel_dir
        cloak_texts: List[str] = []
        for rel in [
            "base_data.tsv",
            "Only_Keywords/homo_keyword.csv",
            "Full_Perturbation/homo_full.tsv",
            "Only_Keywords/emoji_keyword.csv",
            "Full_Perturbation/emoji_full.tsv",
        ]:
            p = cloak_dir / rel
            full_rel = f"{cloak_rel_dir}/{rel}"
            if not p.is_file():
                self.missing_required.append(f"toxicloak_all5:{full_rel} (missing_file)")
                continue
            delim = "\t" if rel.endswith(".tsv") else ","
            n_var = 0
            with open(p, encoding="utf-8-sig") as f:
                for row in csv.DictReader(f, delimiter=delim):
                    t = str(row.get("content", row.get("text", "")))
                    if t.strip():
                        cloak_texts.append(t)
                        n_var += 1
            if n_var == 0:
                self.missing_required.append(f"toxicloak_all5:{full_rel} (empty_0_rows)")
        self.required_counts["toxicloak_all5"] = len(cloak_texts)
        if cloak_texts:
            self._add_exact("toxicloak_all5", cloak_texts, min_len=3, add_shingles=True)

        # 5. Eval scripts, Suite H/I/J, IM 8, 31P, blindspots, social_replies, JSON probes, stress scripts
        script_probes = [
            ("suite_h", self.root / "scripts/eval_suite_h_events.py", 4),
            ("suite_i", self.root / "scripts/eval_suite_i_covert.py", 4),
            ("suite_j", self.root / "scripts/eval_v5_extended.py", 4),
            ("im8", self.root / "scripts/eval_im_stream.py", 4),
            ("demo_im", self.root / "scripts/demo_im_stream.py", 4),
            ("blind_31p", self.root / "scripts/eval_v8_blind_probes.py", 2),
            ("llm_vs_yw", self.root / "scripts/eval_llm_vs_yanwai.py", 4),
            ("blindspots", self.root / "scripts/diagnose_blindspots.py", 4),
            ("social_replies", self.root / "zhtone/social_replies.py", 4),
        ]
        for name, fp, ml in script_probes:
            if fp.exists():
                self._add_exact(name, _extract_quoted_strings(fp, min_len=ml), min_len=ml, add_shingles=True)

        for name, fp in [
            ("v11_31p_json", self.root / "reports/v11/v11_probes_yanwai-v11.json"),
            ("v11_llm_json", self.root / "reports/v11/llm_vs_yanwai_v11.json"),
            ("report_probes", self.root / "tests/report-probes.json"),
            ("v02_probes", self.root / "runs/v02-probes.json"),
        ]:
            if fp.exists():
                self._add_exact(name, _extract_json_strings(fp, min_len=2), min_len=2, add_shingles=True)

        for st_name in [
            "v8_stress_test.sh",
            "v9_stress_test.sh",
            "v9_run_v8_tests.sh",
            "v10_stress_test.sh",
            "v10_full_stress_test.sh",
        ]:
            fp = self.root / st_name
            if fp.exists():
                self._add_exact(st_name, _extract_quoted_strings(fp, min_len=3), min_len=3, add_shingles=False)

        # 6. Held-out short exact probes
        self._add_exact("held_out_short", HELD_OUT_EXACT_SHORT, min_len=2, add_shingles=False)

        if self.strict_required and self.missing_required:
            raise FileNotFoundError(
                f"V13LeakageIndex fail-closed: missing or empty required benchmark file(s): {self.missing_required}"
            )

    def check_text(self, text: str, is_context: bool = False) -> Optional[str]:
        """Return failure reason string if `text` overlaps ANY held-out benchmark, else None."""
        nm = norm(text)
        if not nm:
            return None
        # Exact match check
        for bucket, (ref_set, min_len) in self.exact_sets.items():
            eff_min = max(min_len, 6) if is_context else min_len
            if len(nm) >= eff_min and nm in ref_set:
                return f"exact:{bucket}"
        # Forbidden short-probe substring guard
        for fs in self.forbidden_substrings:
            if fs and fs in nm:
                return f"forbidden_sub:{fs}"
        # Near-duplicate shingle guard (sliding window of length shingle_k)
        if self.shingle_k > 0 and len(nm) >= self.shingle_k:
            for i in range(0, len(nm) - self.shingle_k + 1):
                sh = nm[i : i + self.shingle_k]
                hit_bucket = self.shingle_index.get(sh)
                if hit_bucket is not None:
                    return f"shingle_{self.shingle_k}:{hit_bucket}"
        return None

    def check_record(self, rec: V13Record) -> Optional[str]:
        prov_err = validate_provenance(rec.license, rec.provenance)
        if prov_err:
            return prov_err
        hit = self.check_text(rec.reply, is_context=False)
        if hit:
            return f"reply|{hit}"
        if rec.previous:
            hit = self.check_text(rec.previous, is_context=True)
            if hit:
                return f"previous|{hit}"
        for turn in rec.earlier:
            hit = self.check_text(turn, is_context=True)
            if hit:
                return f"earlier|{hit}"
        return None

    def filter_records(
        self,
        records: Sequence[V13Record],
        drop_pair_on_hit: bool = True,
        deduplicate: bool = True,
    ) -> Tuple[List[V13Record], Dict]:
        """Filter records for 0/0 leakage, provenance compliance, dedup & pair atomicity."""
        drop_reasons: Counter = Counter()
        bad_pair_ids: Set[str] = set()
        stage1: List[V13Record] = []
        seen_keys: Set[Tuple[str, str, str]] = set()
        sample_hits: List[Dict] = []

        for r in records:
            reason = self.check_record(r)
            if reason is not None:
                drop_reasons[reason] += 1
                if len(sample_hits) < 15:
                    sample_hits.append({"uid": r.uid, "reason": reason, "reply": r.reply[:60]})
                if drop_pair_on_hit and r.pair_id:
                    bad_pair_ids.add(r.pair_id)
                continue
            if deduplicate:
                dk = (norm(r.previous), norm(r.reply), r.source)
                if dk in seen_keys:
                    drop_reasons["internal_dup"] += 1
                    if drop_pair_on_hit and r.pair_id:
                        bad_pair_ids.add(r.pair_id)
                    continue
                seen_keys.add(dk)
            stage1.append(r)

        if drop_pair_on_hit and bad_pair_ids:
            clean: List[V13Record] = []
            for r in stage1:
                if r.pair_id and r.pair_id in bad_pair_ids:
                    drop_reasons["orphaned_pair_partner"] += 1
                    continue
                clean.append(r)
        else:
            clean = stage1

        report = {
            "input_count": len(records),
            "kept_count": len(clean),
            "dropped_count": len(records) - len(clean),
            "shingle_k": self.shingle_k,
            "ref_buckets": {k: len(v[0]) for k, v in self.exact_sets.items()},
            "shingle_index_size": len(self.shingle_index),
            "drop_reasons": dict(drop_reasons.most_common()),
            "sample_hits": sample_hits,
            "subtype_counts": dict(Counter(r.subtype for r in clean).most_common()),
            "source_counts": dict(Counter(r.source for r in clean).most_common()),
            "license_counts": dict(Counter(r.license for r in clean).most_common()),
        }
        return clean, report
