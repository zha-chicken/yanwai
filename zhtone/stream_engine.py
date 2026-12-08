"""Yanwai Real-Time IM Multi-Scale Context Engine (Prototype v1).

Combines:
  - Layer 0: Standard Unicode CLDR zh_CN Emoji linearization (zero custom slur rules)
  - Layer 1: Pure neural Yanwai per-message scorer (7 emotions, sarcasm, implied & surface hostility)
             with compact token-budget context routing + Standalone Anchor Attribution
  - Layer 2: Short-Term channel sliding window, reply-to target resolution, behavioral events,
             and Conversations-Gone-Awry style escalation tracking
  - Layer 3: Privacy-preserving Long-Term directed pair memory (~64B float state per pair,
             zero raw chat storage) with reciprocity/asymmetry & victim-distress tracking
  - Layer 4: 4-dimensional risk fusion (Acute, Episode, Pile-On/Asymmetry, Chronic)
             mapping to child-safe 4-tier non-intrusive escalation (L0..L3).

Strictly ZERO regex hostility/slur post-processing rules: all pragmatic tone and hostility
probabilities originate from the neural encoder.
"""

from __future__ import annotations

import json
import math
import plistlib
import re
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .gemini_model import EMOJI_SPECS, GeminiPredictor


BUNDLED_CLDR_ZH_PATH = Path(__file__).resolve().parent / "cldr_emoji_zh.json"
MACOS_CLDR_ZH_PATH = Path(
    "/System/Library/PrivateFrameworks/CoreEmoji.framework/Versions/A/Resources/zh_CN.lproj/AppleName.strings"
)


def load_system_cldr_zh_map() -> Dict[str, str]:
    """Load bundled open-source Unicode CLDR zh emoji names, falling back to macOS CLDR if needed."""
    if BUNDLED_CLDR_ZH_PATH.exists():
        try:
            return json.loads(BUNDLED_CLDR_ZH_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not MACOS_CLDR_ZH_PATH.exists():
        return {}
    try:
        with open(MACOS_CLDR_ZH_PATH, "rb") as f:
            raw = plistlib.load(f)
    except Exception:
        return {}
    out: Dict[str, str] = {}
    for k, v in raw.items():
        if not v:
            continue
        out[k] = v
        k_novs = k.replace("\ufe0f", "").replace("\ufe0e", "")
        if k_novs and k_novs not in out:
            out[k_novs] = v
    return out


class EmojiLinearizer:
    """Layer 0: Standard Unicode NFKC (Enclosed CJK) + CLDR zh_CN emoji linearization.

    Preserves affective EMOJI_SPECS special tokens while detaching literal `🐶` from
    `[EMO_DOGE]` so the neural encoder distinguishes playful `[狗头]` from literal insults.
    """

    def __init__(self, cldr_map: Optional[Dict[str, str]] = None, *, detach_dog_emoji: bool = True):
        self.cldr_map = cldr_map if cldr_map is not None else load_system_cldr_zh_map()
        specs = []
        for tok, syms in EMOJI_SPECS:
            if detach_dog_emoji and tok == "[EMO_DOGE]":
                syms = tuple(s for s in syms if s != "🐶")
            specs.append((tok, syms))
        self.sym_map = {s.lower(): tok for tok, syms in specs for s in syms}
        self.spec_re = re.compile(
            "|".join(re.escape(k) for k in sorted(self.sym_map, key=len, reverse=True)),
            re.IGNORECASE,
        )
        cldr_keys = sorted([k for k in self.cldr_map.keys() if k.lower() not in self.sym_map], key=len, reverse=True)
        self.cldr_re = re.compile("|".join(re.escape(k) for k in cldr_keys)) if cldr_keys else None

    def linearize(self, text: str) -> str:
        if not text:
            return ""
        kept: List[str] = []

        def _hold(m):
            kept.append(m.group())
            return f"__YSPEC_{len(kept) - 1}__"

        t = self.spec_re.sub(_hold, text)
        # Normalize Enclosed Ideographic Supplement (e.g., 🈵 -> 満, 🈶 -> 有) before stripping
        t = "".join(unicodedata.normalize("NFKC", ch) if 0x1F200 <= ord(ch) <= 0x1F2FF else ch for ch in t)
        if self.cldr_re is not None:
            t = self.cldr_re.sub(lambda m: self.cldr_map[m.group()], t)
        for idx, orig in enumerate(kept):
            t = t.replace(f"__YSPEC_{idx}__", orig)
        return t


@dataclass
class IMMessage:
    """Incoming IM message or behavioral event."""

    msg_id: str
    channel_id: str
    sender_id: str
    text: str
    timestamp: float  # Unix epoch seconds
    channel_type: str = "group"  # "dm" | "group"
    peer_id: Optional[str] = None  # Required for "dm"
    reply_to: Optional[str] = None  # msg_id being replied to
    mentions: Tuple[str, ...] = ()  # user_ids mentioned, or ("@all",)
    event_type: Optional[str] = None  # e.g. "GROUP_KICK", "MENTION_ALL_MOCK", "EXCLUDE_SIDE_GROUP"
    event_context: Optional[str] = None  # Narrative event context if non-text behavior accompanies utterance
    event_target: Optional[str] = None  # Explicit victim user_id for non-text behavioral events


@dataclass
class ScoredTurn:
    """Internal short-term sliding-window record (never persisted long-term)."""

    msg: IMMessage
    target_id: Optional[str]
    domain_used: str
    surface_prob: float
    implied_prob: float
    sarcasm_prob: float
    any_host_prob: float
    effective_host: float
    emotions: Dict[str, float]
    top_emotion: str
    context_damped: bool = False
    is_behavioral_event: bool = False


@dataclass
class PairRelationshipState:
    """Layer 3: Privacy-preserving Long-Term state for directed pair (sender -> target).

    Occupies ~64 bytes of numeric state; zero raw message text is retained.
    """

    fast_host_ema: float = 0.0  # tau = 30 min (episode burst)
    slow_host_ema: float = 0.0  # tau = 14 days (chronic covert/overt pattern)
    slow_surf_ema: float = 0.0  # tau = 14 days (chronic overt abuse)
    warmth_ema: float = 0.35  # tau = 30 days (neutral-warm prior before evidence)
    distress_from_target_ema: float = 0.0  # tau = 7 days (target's sadness/fear replying to sender)
    hostile_days_score: float = 0.0  # decayed distinct-day hostility counter
    last_hostile_day: int = -1
    msg_count: int = 0
    last_ts: float = 0.0

    def decay_to(self, now_ts: float):
        if self.last_ts <= 0.0 or now_ts <= self.last_ts:
            return
        dt = now_ts - self.last_ts
        self.fast_host_ema *= 0.5 ** (dt / (30.0 * 60.0))
        self.slow_host_ema *= 0.5 ** (dt / (14.0 * 86400.0))
        self.slow_surf_ema *= 0.5 ** (dt / (14.0 * 86400.0))
        self.warmth_ema = 0.35 + (self.warmth_ema - 0.35) * (0.5 ** (dt / (30.0 * 86400.0)))
        self.distress_from_target_ema *= 0.5 ** (dt / (7.0 * 86400.0))
        self.hostile_days_score *= 0.5 ** (dt / (14.0 * 86400.0))


@dataclass
class StreamDecision:
    """Layer 4 output for every scored IM message / behavioral event."""

    msg_id: str
    channel_id: str
    sender_id: str
    target_id: Optional[str]
    domain_used: str
    level: str  # L0_CLEAR | L1_WATCH | L2_GENTLE_NUDGE | L3_PROTECT_ALERT
    risk_score: float
    components: Dict[str, float]
    neural: Dict[str, object]
    relationship: Dict[str, float]
    episode: Dict[str, object]
    reasons: List[str]


EVENT_SEVERITY = {
    "GROUP_KICK": 0.48,
    "EXCLUDE_SIDE_GROUP": 0.42,
    "MENTION_ALL_MOCK": 0.32,
    "REPEATED_RECALL_INSULT": 0.25,
}


def _clip_ctx(text: str, max_chars: int = 48) -> str:
    t = text.strip()
    if len(t) <= max_chars:
        return t
    head = max_chars // 2
    return t[:head] + "…" + t[-(max_chars - head - 1) :]


class YanwaiStreamEngine:
    """Stateful 4-layer Real-Time IM Multi-Scale Context & Escalation Engine."""

    def __init__(
        self,
        predictor: GeminiPredictor,
        *,
        window_size: int = 12,
        episode_window_sec: float = 15.0 * 60.0,
        enable_cldr_emoji: bool = True,
        enable_context_bleeding_guard: bool = True,
        emoji_map: Optional[Dict[str, str]] = None,
    ):
        self.pred = predictor
        self.window_size = window_size
        self.episode_window_sec = episode_window_sec
        self.enable_context_bleeding_guard = enable_context_bleeding_guard
        # Skip duplicate outer linearization when the underlying checkpoint natively applies CLDR (v6+)
        native_cldr = bool(getattr(predictor, "cldr_emoji", False))
        self.linearizer = EmojiLinearizer(emoji_map) if (enable_cldr_emoji and not native_cldr) else None

        # Short-term state per channel
        self.channels: Dict[str, deque[ScoredTurn]] = {}
        self.msg_index: Dict[str, ScoredTurn] = {}
        # Long-term directed pair memory: (sender_id, target_id) -> PairRelationshipState
        self.pairs: Dict[Tuple[str, str], PairRelationshipState] = {}

    def seed_relationship(
        self,
        user_a: str,
        user_b: str,
        *,
        warmth: float = 0.80,
        mutual_banter_host: float = 0.0,
        msg_count: int = 80,
        now_ts: float = 0.0,
    ):
        """Optional helper for simulations / bootstrapping known contact history."""
        for u, v in ((user_a, user_b), (user_b, user_a)):
            st = self._get_pair(u, v)
            st.warmth_ema = warmth
            st.slow_host_ema = mutual_banter_host
            st.fast_host_ema = mutual_banter_host * 0.5
            st.msg_count = msg_count
            st.last_ts = now_ts

    def _get_pair(self, sender_id: str, target_id: str) -> PairRelationshipState:
        key = (sender_id, target_id)
        if key not in self.pairs:
            self.pairs[key] = PairRelationshipState()
        return self.pairs[key]

    def _get_channel(self, channel_id: str) -> deque[ScoredTurn]:
        if channel_id not in self.channels:
            self.channels[channel_id] = deque(maxlen=self.window_size * 2)
        return self.channels[channel_id]

    def _resolve_target(self, msg: IMMessage, history: Sequence[ScoredTurn]) -> Optional[str]:
        if msg.event_target:
            return msg.event_target
        if msg.channel_type == "dm" and msg.peer_id:
            return msg.peer_id
        if msg.reply_to and msg.reply_to in self.msg_index:
            parent_sender = self.msg_index[msg.reply_to].msg.sender_id
            if parent_sender != msg.sender_id:
                return parent_sender
        for m in msg.mentions:
            if m != "@all" and m != msg.sender_id:
                return m
        # Fallback in DM or tight 1-on-1 back-and-forth within 60s
        for turn in reversed(history):
            if msg.timestamp - turn.msg.timestamp > 60.0:
                break
            if turn.msg.sender_id != msg.sender_id:
                if msg.channel_type == "dm" or turn.target_id == msg.sender_id:
                    return turn.msg.sender_id
        return None

    def _build_neural_context(
        self, msg: IMMessage, target_id: Optional[str], history: Sequence[ScoredTurn]
    ) -> Tuple[str, Optional[str], Tuple[str, ...], Optional[ScoredTurn]]:
        """Select optimal Yanwai domain and compact context without overflowing MAX_LEN=160."""
        # 1. Explicit behavioral event context -> dedicated `event` mode
        if msg.event_context:
            return "event", msg.event_context, (), None

        # 2. Direct reply_to -> `dialogue` mode with exact parent message
        if msg.reply_to and msg.reply_to in self.msg_index:
            parent = self.msg_index[msg.reply_to]
            prev_txt = _clip_ctx(parent.msg.text, 56)
            earlier = []
            # Optionally include at most 1 earlier turn between these two users
            for t in reversed(history):
                if t.msg.msg_id == parent.msg.msg_id:
                    continue
                if {t.msg.sender_id, t.target_id} == {msg.sender_id, parent.msg.sender_id}:
                    earlier.append(_clip_ctx(t.msg.text, 32))
                    break
            return "dialogue", prev_txt, tuple(earlier), parent

        # 3. Direct message (DM) with recent peer turn within 10 min -> `dialogue` mode
        if msg.channel_type == "dm" and target_id:
            peer_turns = [
                t
                for t in reversed(history)
                if t.msg.sender_id == target_id and (msg.timestamp - t.msg.timestamp) <= 600.0
            ]
            if peer_turns:
                parent = peer_turns[0]
                earlier = (_clip_ctx(peer_turns[1].msg.text, 32),) if len(peer_turns) > 1 else ()
                return "dialogue", _clip_ctx(parent.msg.text, 56), earlier, parent

        # 4. Group chat targeting a specific recent speaker (via @mention) within 3 min
        if target_id:
            target_turns = [
                t
                for t in reversed(history)
                if t.msg.sender_id == target_id and (msg.timestamp - t.msg.timestamp) <= 180.0
            ]
            if target_turns:
                parent = target_turns[0]
                return "dialogue", _clip_ctx(parent.msg.text, 56), (), parent

        # 5. Unanchored group broadcast -> `standalone` (prevents unrelated thread bleeding!)
        return "standalone", None, (), None

    def process(self, msg: IMMessage) -> StreamDecision:
        history = self._get_channel(msg.channel_id)
        target_id = self._resolve_target(msg, history)
        domain, prev_txt, earlier, parent_turn = self._build_neural_context(msg, target_id, history)

        # Layer 0: Standard CLDR emoji linearization
        clean_text = self.linearizer.linearize(msg.text) if self.linearizer else msg.text
        clean_prev = self.linearizer.linearize(prev_txt) if (self.linearizer and prev_txt) else prev_txt
        clean_earlier = (
            tuple(self.linearizer.linearize(x) for x in earlier) if (self.linearizer and earlier) else earlier
        )

        # Layer 1: Pure neural Yanwai scoring
        is_pure_event_without_text = bool(msg.event_type and not clean_text.strip())
        context_damped = False
        if is_pure_event_without_text:
            emotions = {"neutral": 1.0, "joy": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "disgust": 0.0, "surprise": 0.0}
            sarc_p = 0.0
            impl_p = 0.0
            surf_p = 0.0
        else:
            ctx_res = self.pred.predict(
                clean_text,
                previous=clean_prev,
                domain=domain,
                earlier=clean_earlier if clean_earlier else None,
            )
            emotions = ctx_res["emotions"]
            sarc_p = float(ctx_res.get("sarcasm_probability", ctx_res.get("irony_probability", 0.0)))
            impl_p = float(ctx_res["implied_hostility_probability"])
            surf_p = float(ctx_res.get("surface_hostile_probability", 0.0))

            # Standalone Anchor Attribution (guards v5 against social/dialogue Context Bleeding)
            if (
                self.enable_context_bleeding_guard
                and domain in ("dialogue", "social")
                and clean_prev
            ):
                stand_res = self.pred.predict(clean_text, domain="standalone")
                st_neut = float(stand_res["emotions"]["neutral"])
                st_joy = float(stand_res["emotions"]["joy"])
                st_impl = float(stand_res["implied_hostility_probability"])
                st_surf = float(stand_res.get("surface_hostile_probability", 0.0))
                st_sarc = float(stand_res.get("sarcasm_probability", 0.0))
                parent_host = parent_turn.any_host_prob if parent_turn is not None else 0.0
                # If the utterance itself is short & benign/neutral on its own, AND the preceding turn
                # is long or heated (classic Context-Bleeding regime uncovered on SCCD), smoothly damp
                # the context-induced jump in implied_hostility.
                if (
                    len(msg.text.strip()) <= 18
                    and (st_neut + st_joy) >= 0.72
                    and st_impl < 0.22
                    and st_surf < 0.18
                    and st_sarc < 0.30
                    and (parent_host >= 0.35 or len(clean_prev) >= 32)
                    and impl_p > st_impl + 0.25
                ):
                    # Smooth blend anchored toward standalone probability
                    bleed_weight = min(0.82, 0.55 + 0.30 * parent_host)
                    impl_p = (1.0 - bleed_weight) * impl_p + bleed_weight * st_impl
                    context_damped = True

        top_emotion = max(emotions, key=emotions.get)
        any_host = 1.0 - (1.0 - surf_p) * (1.0 - impl_p)
        # Sarcasm contributes softly only when paired with negative underlying emotion (not pure joy)
        neg_emo = emotions["anger"] + emotions["disgust"] + emotions["sadness"] + emotions["fear"]
        sarc_bite = sarc_p * max(0.0, min(1.0, neg_emo * 1.15))
        effective_host = max(any_host, 0.75 * sarc_bite)

        # Layer 3: Decay & inspect Long-Term pair states BEFORE updating
        asymmetry = 0.0
        warmth = 0.35
        slow_host = 0.0
        victim_distress = 0.0
        banter_damping = 1.0
        pair_fwd: Optional[PairRelationshipState] = None
        pair_rev: Optional[PairRelationshipState] = None

        if target_id and target_id != msg.sender_id:
            pair_fwd = self._get_pair(msg.sender_id, target_id)
            pair_rev = self._get_pair(target_id, msg.sender_id)
            pair_fwd.decay_to(msg.timestamp)
            pair_rev.decay_to(msg.timestamp)

            # Check if THIS message is actually a distressed reply from a recent victim (sender -> target)
            # If target_id recently sent hostile messages to msg.sender_id, update target->sender's victim distress!
            if pair_rev.fast_host_ema >= 0.18 or pair_rev.slow_host_ema >= 0.18:
                distress_now = float(emotions["sadness"] + emotions["fear"])
                if distress_now >= 0.30:
                    pair_rev.distress_from_target_ema = 0.65 * pair_rev.distress_from_target_ema + 0.35 * distress_now

            # Compute reciprocity / asymmetry between sender -> target vs target -> sender
            h_fwd_preview = max(pair_fwd.fast_host_ema, pair_fwd.slow_host_ema) + 0.35 * effective_host
            h_rev_preview = max(pair_rev.fast_host_ema, pair_rev.slow_host_ema)
            asymmetry = (h_fwd_preview - h_rev_preview) / (h_fwd_preview + h_rev_preview + 0.10)
            warmth = 0.5 * (pair_fwd.warmth_ema + pair_rev.warmth_ema)
            victim_distress = pair_fwd.distress_from_target_ema

            # Friendly mutual-banter damping: ONLY when bilateral, warm, zero distress, zero severe surface abuse
            th_surf_cons = float(
                self.pred.meta["thresholds"]["surface_hostile"].get(
                    domain, self.pred.meta["thresholds"]["surface_hostile"]["standalone"]
                )["conservative"]
            )
            if (
                surf_p < th_surf_cons
                and not msg.event_type
                and warmth >= 0.62
                and abs(asymmetry) <= 0.35
                and pair_rev.msg_count >= 5
                and victim_distress < 0.18
                and pair_fwd.slow_surf_ema < 0.25
            ):
                banter_damping = 0.58  # Smoothly attenuates ambiguous mutual teasing

            # Update Long-Term pair state (sender -> target)
            ev_boost = EVENT_SEVERITY.get(msg.event_type or "", 0.0)
            host_obs = max(effective_host * banter_damping, ev_boost)
            pair_fwd.fast_host_ema = 0.62 * pair_fwd.fast_host_ema + 0.38 * host_obs
            pair_fwd.slow_host_ema = 0.85 * pair_fwd.slow_host_ema + 0.15 * host_obs
            pair_fwd.slow_surf_ema = 0.85 * pair_fwd.slow_surf_ema + 0.15 * surf_p
            warm_obs = float(emotions["joy"] * (1.0 - sarc_p) + 0.7 * emotions["neutral"] * (1.0 - effective_host))
            pair_fwd.warmth_ema = 0.90 * pair_fwd.warmth_ema + 0.10 * max(0.0, min(1.0, warm_obs))
            day_bucket = int(msg.timestamp // 86400)
            if host_obs >= 0.45 and day_bucket != pair_fwd.last_hostile_day:
                pair_fwd.hostile_days_score += 1.0
                pair_fwd.last_hostile_day = day_bucket
            pair_fwd.msg_count += 1
            pair_fwd.last_ts = msg.timestamp
            slow_host = pair_fwd.slow_host_ema

        # Record into Layer 2 Short-Term channel buffer
        scored_turn = ScoredTurn(
            msg=msg,
            target_id=target_id,
            domain_used=domain,
            surface_prob=surf_p,
            implied_prob=impl_p,
            sarcasm_prob=sarc_p,
            any_host_prob=any_host,
            effective_host=effective_host * banter_damping,
            emotions=emotions,
            top_emotion=top_emotion,
            context_damped=context_damped,
            is_behavioral_event=bool(msg.event_type),
        )
        history.append(scored_turn)
        self.msg_index[msg.msg_id] = scored_turn

        # Layer 2 Episode metrics (active 15-min window)
        active = [t for t in history if (msg.timestamp - t.msg.timestamp) <= self.episode_window_sec]
        if target_id:
            target_turns = [t for t in active if t.target_id == target_id and t.msg.sender_id != target_id]
        else:
            target_turns = [t for t in active if t.msg.sender_id == msg.sender_id]

        host_vals = [t.effective_host for t in target_turns]
        top3 = sorted(host_vals, reverse=True)[:3]
        top3_mean = sum(top3) / len(top3) if top3 else 0.0
        count_bal = sum(1 for v in host_vals if v >= 0.50)
        distinct_attackers = len({t.msg.sender_id for t in target_turns if t.effective_host >= 0.40 or t.is_behavioral_event})
        event_score = min(
            1.0,
            sum(EVENT_SEVERITY.get(t.msg.event_type or "", 0.0) for t in target_turns),
        )
        # Conversations Gone Awry escalation slope (recent half vs earlier half)
        if len(host_vals) >= 4:
            mid = len(host_vals) // 2
            slope = (sum(host_vals[mid:]) / (len(host_vals) - mid)) - (sum(host_vals[:mid]) / mid)
        else:
            slope = 0.0

        # Burst spam harassment detector (same sender -> same target >= 3 hostile msgs in 120s)
        burst_count = sum(
            1
            for t in target_turns
            if t.msg.sender_id == msg.sender_id
            and (msg.timestamp - t.msg.timestamp) <= 120.0
            and t.effective_host >= 0.45
        )

        # Layer 4: 4-Dimensional Risk Fusion
        # 1) Acute severe single-message signal
        #    - Direct severe surface_hostile passes straight through (no banter exemption)
        #    - Standalone single covert message capped below L3 unless event/episode reinforces it
        s_acute = max(
            surf_p,
            min(0.76, effective_host * banter_damping * (1.0 if msg.event_context else 0.85)),
        )

        # 2) Episode escalation & SCCD-validated top-k / count aggregation
        density_bonus = min(0.24, 0.08 * max(0, count_bal - 1))
        slope_bonus = max(0.0, min(0.15, slope * 0.40))
        burst_bonus = 0.14 if burst_count >= 3 else 0.0
        asymm_mult = 1.0 + 0.18 * max(0.0, asymmetry)
        s_episode = min(
            1.0,
            (0.78 * top3_mean + density_bonus + slope_bonus + burst_bonus + 0.65 * event_score)
            * (banter_damping if distinct_attackers <= 1 else 1.0)
            * asymm_mult,
        )
        # Single isolated message without behavioral event shouldn't trigger Episode L2/L3 alone
        if len(target_turns) == 1 and event_score == 0.0:
            s_episode *= 0.78

        # 3) Multi-sender pile-on & unilateral victim-distress amplifier
        if distinct_attackers >= 2:
            pileon_base = 0.55 + 0.14 * min(3, distinct_attackers - 1) + 0.30 * top3_mean + 0.35 * event_score
            s_pileon = min(1.0, pileon_base + 0.20 * victim_distress)
        elif victim_distress >= 0.25 and asymmetry >= 0.30 and top3_mean >= 0.45:
            s_pileon = min(1.0, 0.55 * top3_mean + 0.55 * victim_distress + 0.25 * asymmetry)
        else:
            s_pileon = 0.0

        # 4) Chronic multi-day slow-burn unilateral hostility (catches 1 msg/day covert bullying / PUA)
        #    Only activates on turns that themselves carry hostility (never on a sincere apology).
        if (
            pair_fwd is not None
            and effective_host * banter_damping >= 0.35
            and pair_fwd.hostile_days_score >= 1.8
            and asymmetry >= 0.35
        ):
            day_factor = min(1.0, (pair_fwd.hostile_days_score - 1.0) / 2.5)
            s_chronic = min(1.0, 0.48 + 0.42 * day_factor * max(0.60, slow_host * 2.2) + 0.18 * victim_distress)
        else:
            s_chronic = 0.0

        risk = float(max(s_acute, s_episode, s_pileon, s_chronic))

        if risk >= 0.80:
            level = "L3_PROTECT_ALERT"
        elif risk >= 0.62:
            level = "L2_GENTLE_NUDGE"
        elif risk >= 0.38:
            level = "L1_WATCH"
        else:
            level = "L0_CLEAR"

        # Human-readable reasons (transparent, privacy-safe summary)
        reasons: List[str] = []
        if surf_p >= 0.60:
            reasons.append(f"显性表层攻击(surf={surf_p:.2f})")
        if impl_p >= 0.50:
            reasons.append(f"隐蔽敌意/贬低(impl={impl_p:.2f})")
        if sarc_bite >= 0.45:
            reasons.append(f"负面反讽(sarc={sarc_p:.2f}, emo={top_emotion})")
        if context_damped:
            reasons.append("上文火药味偏重，对短中性回复启用防传染阻尼")
        if banter_damping < 1.0:
            reasons.append("长期双向友善互损基线，已压低单句误报")
        if distinct_attackers >= 2:
            reasons.append(f"多人围攻同一目标({distinct_attackers}人)")
        if msg.event_type:
            reasons.append(f"排挤/羞辱行为事件({msg.event_type})")
        if slope >= 0.18:
            reasons.append(f"会话张力明显升温(slope=+{slope:.2f})")
        if victim_distress >= 0.25:
            reasons.append(f"目标已出现退缩/痛苦情绪(distress={victim_distress:.2f})")
        if s_chronic >= 0.62 and pair_fwd is not None:
            reasons.append(f"跨多天持续单向隐蔽敌意累积({pair_fwd.hostile_days_score:.1f}天)")
        if not reasons:
            reasons.append("正常互动")

        return StreamDecision(
            msg_id=msg.msg_id,
            channel_id=msg.channel_id,
            sender_id=msg.sender_id,
            target_id=target_id,
            domain_used=domain,
            level=level,
            risk_score=round(risk, 3),
            components={
                "acute": round(s_acute, 3),
                "episode": round(s_episode, 3),
                "pileon": round(s_pileon, 3),
                "chronic": round(s_chronic, 3),
            },
            neural={
                "surface_hostile": round(surf_p, 3),
                "implied_hostility": round(impl_p, 3),
                "sarcasm": round(sarc_p, 3),
                "top_emotion": top_emotion,
                "context_damped": context_damped,
            },
            relationship={
                "asymmetry": round(asymmetry, 3),
                "warmth": round(warmth, 3),
                "slow_host": round(slow_host, 3),
                "victim_distress": round(victim_distress, 3),
                "banter_damping": round(banter_damping, 2),
            },
            episode={
                "window_turns_to_target": len(target_turns),
                "top3_mean": round(top3_mean, 3),
                "count_bal": count_bal,
                "distinct_attackers": distinct_attackers,
                "slope": round(slope, 3),
                "event_score": round(event_score, 3),
            },
            reasons=reasons,
        )
