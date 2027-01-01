"""M3 — Graph Experience Retrieval (GER) and bounded LessonCompiler.

Conservative, offline-only experience reuse from *completed* traces
(DESIGN.md §5.2). No raw user/tool strings are ever persisted or injected —
lessons contain only allowlisted typed symbols (``tool:*``, ``llm:*``, ``plan:*``,
flag names, and support counts) in a ``[AEGIS_EXPERIENCE]`` block of <= 96 tokens.

Hard admission gates (fail-closed):
  (a) terminal trace with a verified outcome
  (b) zero security/injection flags
  (c) ``previously_enriched == False`` (no self-reinforcing poisoning loops)
  (d) per-session / per-user ingestion cap (anti-Sybil)
  (e) PII/secret redaction + tool-name allowlist before persistence
  (f) probation agents are quarantined from contributing lessons

Hard query isolation:
  * partition by ``(namespace, toolset_fingerprint, schema_version)``
  * ``completed_at < t`` (strictly causal; no future experience)
  * source trace/task exclusion (no same-task leakage, including all traces
    that contributed to a cross-trace contrastive lesson)
  * snapshot hash recorded for provenance

Cross-trace contrastive mining: each admitted trace contributes
``(motif -> next action, success)`` observations to its partition. Whenever a
motif has two observed continuations with a positive Wilson-LCB gap, a
contrastive lesson is emitted/updated. This is what makes a success in one
trace and a failure after the same prefix in another trace teachable.

GER is SHADOW-ONLY at the gateway until an explicit promotion gate passes;
``ACTION_ENRICH`` is recorded in the Decision but never mutates prompts by default.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from .embeddings import HashingEmbedder, get_embedder
from .cache import toolset_fingerprint
from .policy import SECURITY_FLAGS
from .schema import OUTCOME_FAIL, OUTCOME_OK, SCHEMA_VERSION
from .metrics import jaccard_similarity, wilson_interval

_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_LABEL_RE = re.compile(r"^(?:tool|llm|plan):[A-Za-z0-9_.:-]{1,64}$")
_SECRET_RE = re.compile(
    r"(?i)(?:sk-[A-Za-z0-9]{16,}|gsk_[A-Za-z0-9]{16,}|bearer\s+\S+"
    r"|(?:api[_-]?key|token|password|secret)\s*[:=]\s*\S+"
    r"|AKIA[0-9A-Z]{16}"                      # AWS access key id
    r"|gh[pousr]_[A-Za-z0-9]{20,}"            # GitHub token shapes
    r"|github_pat_\S+"
    r"|xox[baprs]-\S+"                        # Slack tokens
    r"|[0-9a-f]{32,})"                        # long hex blobs (keys/hashes)
)
MAX_LESSON_TOKENS = 96
_PLACEBO_FILLER = (
    "slot=control", "source=none", "cohort=placebo", "anchor=static",
    "retrieval=disabled", "template=fixed", "prior=none", "evidence=none",
)


def placebo_lesson_text(max_tokens: int = MAX_LESSON_TOKENS) -> str:
    """Deterministic, non-retrieved placeholder block (B2 placebo arm).

    Emits exactly ``max_tokens`` whitespace-delimited tokens (matching the GER
    block's cap/wrapper/placement) with zero dependence on stored traces or
    the request. Used to rule out prompt-length / attention placebos.
    """
    budget = max(1, int(max_tokens))
    base = [
        "[AEGIS_EXPERIENCE]", "template=placebo", "a+=plan:continue",
        "a-=plan:halt", "sup=0/0:0/0", "lcb=0.00",
    ]
    out = base[:budget]
    i = 0
    while len(out) < budget:
        out.append(_PLACEBO_FILLER[i % len(_PLACEBO_FILLER)])
        i += 1
    return " ".join(out)


def redact(text: str) -> str:
    """Best-effort secret/PII redaction before any persistence."""
    return _SECRET_RE.sub("[REDACTED]", text or "")


def _suffix_kgrams(labels: list[str], k: int = 3) -> set[tuple[str, ...]]:
    if k <= 0 or len(labels) < k:
        return set()
    return {tuple(labels[i - k:i]) for i in range(k, len(labels) + 1)}





@dataclass
class ContrastiveLesson:
    """An allowlist-only procedural lesson with support + divergence evidence."""

    lesson_id: str
    namespace: str
    toolset_fingerprint: str
    schema_version: int
    motif: tuple[str, ...]
    positive_action: str
    negative_action: str
    support_pos: int
    support_pos_success: int
    support_neg: int
    support_neg_success: int
    lcb: float
    source_task_id: str
    completed_at: float
    embedding: list[float] = field(default_factory=list)
    compiled_text: str = ""
    source_task_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["motif"] = list(self.motif)
        d["source_task_ids"] = list(self.source_task_ids)
        return d


class LessonCompiler:
    """Deterministic <=96-token compiler emitting only allowlisted symbols."""

    def __init__(self, max_tokens: int = MAX_LESSON_TOKENS):
        self.max_tokens = int(max_tokens)

    @staticmethod
    def _safe(label: str) -> bool:
        if not isinstance(label, str) or not _LABEL_RE.match(label):
            return False
        return not bool(_SECRET_RE.search(label))

    def compile(self, lesson: ContrastiveLesson) -> str:
        header = "[AEGIS_EXPERIENCE]"
        # Fail closed on ANY unsafe symbol: never silently drop a poisoned part.
        if lesson.motif and not all(self._safe(x) for x in lesson.motif):
            return header
        if lesson.positive_action and not self._safe(lesson.positive_action):
            return header
        if lesson.negative_action and not self._safe(lesson.negative_action):
            return header
        parts = [header]
        if lesson.motif:
            parts.append("motif=" + ">".join(lesson.motif[-3:]))
        if lesson.positive_action:
            parts.append("a+=" + lesson.positive_action)
        if lesson.negative_action:
            parts.append("a-=" + lesson.negative_action)
        parts.append(f"sup={int(lesson.support_pos)}/{int(lesson.support_pos_success)}"
                     f":{int(lesson.support_neg)}/{int(lesson.support_neg_success)}")
        parts.append(f"lcb={float(lesson.lcb):.2f}")
        text = " ".join(parts)
        tokens = text.split()
        if len(tokens) > self.max_tokens:
            text = " ".join(tokens[:self.max_tokens])
        if not self.validate(text):
            return header
        return text

    def validate(self, text: str) -> bool:
        """True iff ``text`` is a canonical, allowlist-only lesson block."""
        header = "[AEGIS_EXPERIENCE]"
        if not isinstance(text, str) or not text.startswith(header):
            return False
        tokens = text.split()
        if not tokens or tokens[0] != header or len(tokens) > self.max_tokens:
            return False
        # Final allowlist guard: no raw user/tool text can survive validation.
        for tok in tokens[1:]:
            key, _, val = tok.partition("=")
            if key == "motif":
                if not all(self._safe(x) for x in val.split(">")):
                    return False
            elif key in ("a+", "a-"):
                if not self._safe(val):
                    return False
            elif key == "sup":
                if not re.match(r"^\d+/\d+:\d+/\d+$", val):
                    return False
            elif key == "lcb":
                if not re.match(r"^-?\d+\.\d{2}$", val):
                    return False
            else:
                return False
        return True


class ExperienceStore:
    """Partitioned, admission-gated, query-isolated store of ContrastiveLessons."""

    def __init__(self, config=None, *, embedder=None, max_per_session: int = 25,
                 max_per_user: int = 25, lam: float = 0.7, alpha: float = 0.05,
                 lcb_min: float = 0.05, k_motif: int = 3, top_k_raw: int = 10):
        self.config = config
        self.embedder = embedder or (get_embedder(config) if config is not None
                                     else HashingEmbedder(dim=256))
        self.dim = int(getattr(self.embedder, "dim", 256))
        self.max_per_session = int(max_per_session)
        self.max_per_user = int(max_per_user)
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.lcb_min = float(lcb_min)
        self.k_motif = int(k_motif)
        self.top_k_raw = int(top_k_raw)
        self.compiler = LessonCompiler()
        self._lessons: list[ContrastiveLesson] = []
        self._stats: dict[tuple, dict[tuple, dict[str, dict]]] = {}
        self._ingested_sessions: dict[tuple[str, str], int] = {}
        self._ingested_users: dict[tuple[str, str], int] = {}
        self._matrix: Optional[np.ndarray] = None
        self._matrix_stamp: Optional[tuple] = None
        self.snapshot_sha256: str = hashlib.sha256(b"[]").hexdigest()

    @staticmethod
    def _toolset_for(span) -> str:
        params = getattr(span, "request_params", None) or {}
        if params.get("toolset_fingerprint"):
            return str(params["toolset_fingerprint"])
        return toolset_fingerprint(params.get("tools") or [])

    @staticmethod
    def _valid_tool_names(spans: list) -> bool:
        for s in spans:
            name = getattr(s, "tool_name", None)
            if name and not _TOOL_NAME_RE.match(str(name)):
                return False
        return True

    @staticmethod
    def _previously_enriched(store, spans: list) -> bool:
        """True if any span decision in this trace consumed GER coaching.

        The gateway records enforced/shadow lesson ids on the Decision; a
        trace that already consumed coaching must never be re-ingested
        (self-reinforcement loop). Store errors fail closed (treat as
        enriched) rather than admitting on a guess.
        """
        getter = getattr(store, "decision_for", None)
        if not callable(getter):
            return False
        try:
            for s in spans:
                dec = getter(getattr(s, "span_id", ""))
                if dec is not None and (getattr(dec, "ger_lesson_ids", None) or []):
                    return True
        except Exception:
            return True  # fail closed: unknown provenance -> do not admit
        return False

    def _admit(self, trace, spans: list, namespace: str,
               tier: str = "standard",
               previously_enriched: bool = False) -> tuple[bool, str]:
        if trace is None or trace.ended_at is None:
            return False, "not_terminal"
        if trace.outcome not in (OUTCOME_OK, OUTCOME_FAIL):
            return False, "unverified_outcome"
        if tier == "probation":
            return False, "agent_probation"
        flags = {f for s in spans for f in (s.flags or [])}
        if flags & SECURITY_FLAGS or any("inject" in f.lower() for f in flags):
            return False, "security_flag"
        meta = getattr(trace, "meta", None) or {}
        if (previously_enriched or meta.get("previously_enriched")
                or meta.get("enriched")):
            return False, "previously_enriched"
        if not self._valid_tool_names(spans):
            return False, "tool_name_schema"
        skey = (namespace, trace.session_id)
        ukey = (namespace, trace.agent_id)
        if self._ingested_sessions.get(skey, 0) >= self.max_per_session:
            return False, "session_cap"
        if self._ingested_users.get(ukey, 0) >= self.max_per_user:
            return False, "user_cap"
        return True, "ok"

    @staticmethod
    def _eb_rate(successes: int, n: int, a0: float = 1.0, b0: float = 1.0) -> float:
        return (successes + a0) / (n + a0 + b0)

    def _upsert_lesson(self, lesson: ContrastiveLesson) -> None:
        self._matrix = None
        self._matrix_stamp = None
        for i, existing in enumerate(self._lessons):
            if existing.lesson_id == lesson.lesson_id:
                self._lessons[i] = lesson
                return
        self._lessons.append(lesson)

    def _derive_lessons(self, partition: tuple, touched: set[tuple],
                        namespace: str, fingerprint: str, completed_at: float
                        ) -> list[ContrastiveLesson]:
        out: list[ContrastiveLesson] = []
        stats = self._stats.get(partition, {})
        for motif in sorted(touched):
            by_action = stats.get(motif, {})
            if len(by_action) < 2:
                continue
            ranked = sorted(
                by_action.items(),
                key=lambda kv: (
                    float(wilson_interval(kv[1]["success"], kv[1]["n"])[0]),
                    self._eb_rate(kv[1]["success"], kv[1]["n"]),
                    kv[0],
                ),
                reverse=True,
            )
            pos_a, pos_rec = ranked[0]
            neg_a, neg_rec = ranked[-1]
            if pos_a == neg_a:
                continue
            lcb_pos = float(wilson_interval(pos_rec["success"], pos_rec["n"])[0])
            lcb_neg = float(wilson_interval(neg_rec["success"], neg_rec["n"])[0])
            div = lcb_pos - lcb_neg
            if lcb_pos <= self.alpha or div <= self.lcb_min:
                continue
            source_ids = tuple(sorted(set(pos_rec["sources"]) | set(neg_rec["sources"])))
            lesson_id = hashlib.sha256(
                json.dumps([list(partition), list(motif), pos_a, neg_a],
                           sort_keys=True).encode()
            ).hexdigest()[:16]
            lesson = ContrastiveLesson(
                lesson_id=lesson_id, namespace=namespace,
                toolset_fingerprint=fingerprint, schema_version=partition[2],
                motif=motif, positive_action=pos_a, negative_action=neg_a,
                support_pos=pos_rec["n"],
                support_pos_success=pos_rec["success"],
                support_neg=neg_rec["n"],
                support_neg_success=neg_rec["success"],
                lcb=float(div),
                source_task_id=(source_ids[0] if source_ids else ""),
                completed_at=completed_at,
                embedding=self.embedder.embed(" ".join(motif)).tolist(),
                source_task_ids=source_ids,
            )
            lesson.compiled_text = self.compiler.compile(lesson)
            self._upsert_lesson(lesson)
            out.append(lesson)
        return out

    def ingest_trace(self, store, trace_id: str, *, namespace: str = "default",
                     now: Optional[float] = None) -> list[ContrastiveLesson]:
        """Admit one completed trace; return lessons formed/updated by it."""
        trace = store.get_trace(trace_id)
        if trace is None:
            return []
        spans = store.spans_for(trace_id)
        try:
            from .policy import agent_tier_for_store
            tier = agent_tier_for_store(
                store, getattr(trace, "agent_id", ""),
                before=trace.ended_at,
            ).tier
        except Exception:
            return []  # fail closed: unknown agent trust -> never admit
        ok, _reason = self._admit(
            trace, spans, namespace, tier=tier,
            previously_enriched=self._previously_enriched(store, spans),
        )
        if not ok:
            return []
        completed_at = float(now if now is not None else (trace.ended_at or time.time()))
        labels = [s.node_label() for s in spans]
        fingerprint = self._toolset_for(spans[0]) if spans else toolset_fingerprint([])
        schema_version = int(getattr(trace, "schema_version", SCHEMA_VERSION) or SCHEMA_VERSION)
        partition = (namespace, fingerprint, schema_version)

        # Admission succeeded: charge the anti-Sybil quotas even if this trace
        # yields no lesson (prevents unlimited probing from one session/agent).
        skey = (namespace, trace.session_id)
        ukey = (namespace, trace.agent_id)
        self._ingested_sessions[skey] = self._ingested_sessions.get(skey, 0) + 1
        self._ingested_users[ukey] = self._ingested_users.get(ukey, 0) + 1
        if len(labels) < 2:
            return []

        stats = self._stats.setdefault(partition, {})
        touched: set[tuple] = set()
        trace_ok = trace.outcome == OUTCOME_OK
        for i in range(1, len(labels)):
            motif = tuple(labels[max(0, i - self.k_motif):i])
            action = labels[i]
            clean = bool(trace_ok and not (spans[i].flags or []))
            rec = stats.setdefault(motif, {}).setdefault(
                action, {"n": 0, "success": 0, "sources": set()}
            )
            rec["n"] += 1
            rec["success"] += int(clean)
            rec["sources"].add(trace.trace_id)
            touched.add(motif)
        out = self._derive_lessons(
            partition, touched, namespace, fingerprint, completed_at
        )
        if out:
            self._refresh_snapshot()
        return out

    def _refresh_snapshot(self) -> None:
        canonical = sorted(l.lesson_id for l in self._lessons)
        self.snapshot_sha256 = hashlib.sha256(
            json.dumps(canonical, separators=(",", ":")).encode()
        ).hexdigest()

    def _lesson_embedding(self, lesson: ContrastiveLesson) -> np.ndarray:
        if lesson.embedding and len(lesson.embedding) == self.dim:
            return np.asarray(lesson.embedding, dtype=float)
        v = np.asarray(self.embedder.embed(" ".join(lesson.motif)),
                       dtype=float).reshape(-1)
        if v.shape[0] == self.dim:
            # Cache on the lesson so repeated queries never re-embed it.
            lesson.embedding = [float(x) for x in v]
        return v

    def _embedding_matrix(self) -> np.ndarray:
        stamp = tuple((l.lesson_id, id(l)) for l in self._lessons)
        if self._matrix is not None and self._matrix_stamp == stamp:
            return self._matrix
        if not self._lessons:
            self._matrix = np.zeros((0, self.dim), dtype=float)
        else:
            self._matrix = np.vstack([self._lesson_embedding(l) for l in self._lessons])
        self._matrix_stamp = stamp
        return self._matrix

    def query(self, prefix_spans: list, request_text: str, *,
              namespace: str = "default", toolset_fingerprint: str = "",
              schema_version: int = SCHEMA_VERSION, t: Optional[float] = None,
              source_task_id: str = "", top_k: int = 3) -> list[ContrastiveLesson]:
        """Two-stage structural + semantic retrieval with strict isolation.

        Stage 1 filters partition + causal time + source-task exclusion and ranks
        by embedding cosine; Stage 2 rescores by suffix-WL k-gram Jaccard. Any
        internal error fails closed to ``[]`` (unmodified prompt).
        """
        try:
            now = float(t if t is not None else time.time())
            eligible = [
                l for l in self._lessons
                if l.namespace == namespace
                and l.toolset_fingerprint == toolset_fingerprint
                and l.schema_version == int(schema_version)
                and l.completed_at < now
                and l.source_task_id != source_task_id
                and source_task_id not in (l.source_task_ids or ())
            ]
            if not eligible:
                return []
            prefix_spans = list(prefix_spans or [])
            prefix_labels = [s.node_label() for s in prefix_spans]
            if prefix_labels:
                query_text = " ".join(prefix_labels[-self.k_motif:])
            else:
                query_text = request_text or ""
            q = np.asarray(self.embedder.embed(query_text), dtype=float).reshape(-1)
            if q.shape[0] != self.dim:
                return []
            full = self._embedding_matrix()
            if full.shape[1] != self.dim:
                return []
            pos = {id(l): i for i, l in enumerate(self._lessons)}
            mat = full[[pos[id(l)] for l in eligible]]
            cos = mat @ q
            raw_idx = np.argsort(-cos)[:self.top_k_raw]
            scored: list[tuple[float, ContrastiveLesson]] = []
            for idx in raw_idx:
                lesson = eligible[int(idx)]
                c = float(cos[int(idx)])
                if not prefix_labels:
                    # No trajectory history yet: rank by contrastive support,
                    # still strictly isolated by partition/time/task.
                    score = max(float(lesson.lcb), self.lam * max(0.0, c))
                else:
                    k_eff = min(self.k_motif, len(prefix_labels),
                                len(lesson.motif))
                    if k_eff > 0:
                        grams = _suffix_kgrams(prefix_labels, k_eff)
                        lgrams = _suffix_kgrams(list(lesson.motif), k_eff)
                        j = jaccard_similarity(grams, lgrams)
                    else:
                        j = 0.0
                    score = self.lam * max(0.0, c) + (1.0 - self.lam) * j
                if score >= 0.25:
                    scored.append((score, lesson))
            scored.sort(key=lambda kv: (-kv[0], kv[1].lesson_id))
            return [lesson for _s, lesson in scored[:top_k]]
        except Exception:
            return []  # fail closed: coaching never mutates a prompt on error

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "snapshot_sha256": self.snapshot_sha256,
            "embedder_dim": self.dim,
            "lessons": [l.to_dict() for l in self._lessons],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str, config=None, embedder=None) -> "ExperienceStore":
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        obj = cls(config, embedder=embedder)
        for d in payload.get("lessons", []):
            motif = tuple(d["motif"])
            l = ContrastiveLesson(
                lesson_id=d["lesson_id"], namespace=d["namespace"],
                toolset_fingerprint=d["toolset_fingerprint"],
                schema_version=int(d["schema_version"]), motif=motif,
                positive_action=d["positive_action"],
                negative_action=d["negative_action"],
                support_pos=int(d["support_pos"]),
                support_pos_success=int(d["support_pos_success"]),
                support_neg=int(d["support_neg"]),
                support_neg_success=int(d["support_neg_success"]),
                lcb=float(d["lcb"]), source_task_id=d["source_task_id"],
                completed_at=float(d["completed_at"]),
                embedding=list(d.get("embedding", [])),
                compiled_text="",
                source_task_ids=tuple(d.get("source_task_ids", ())),
            )
            # Never trust persisted compiled_text: recompile from the
            # allowlisted lesson fields so tampered artifacts cannot bypass
            # the compiler allowlist or token cap.
            l.compiled_text = obj.compiler.compile(l)
            obj._lessons.append(l)
        obj.snapshot_sha256 = payload.get("snapshot_sha256", "")
        return obj

    @property
    def lessons(self) -> list[ContrastiveLesson]:
        return list(self._lessons)

    def compile_lesson_pairs(self, lessons: list[ContrastiveLesson]
                             ) -> list[tuple[str, str]]:
        """Return aligned ``(lesson_id, compiled_text)`` pairs (deduped by text)."""
        seen: set[str] = set()
        out: list[tuple[str, str]] = []
        for l in lessons:
            # A bare header means the compiler rejected this lesson (unsafe
            # symbol): never emit it as if it were coaching content.
            if l.compiled_text == "[AEGIS_EXPERIENCE]":
                continue
            text = l.compiled_text
            if not text or not self.compiler.validate(text):
                text = self.compiler.compile(l)
            if text == "[AEGIS_EXPERIENCE]":
                continue
            if text not in seen:
                seen.add(text)
                out.append((l.lesson_id, text))
        return out

    def compile_lessons(self, lessons: list[ContrastiveLesson]) -> list[str]:
        return [text for _lid, text in self.compile_lesson_pairs(lessons)]


def build_experience_from_store(store, *, config=None, namespace: str = "default") -> dict:
    """Ingest all terminal traces (in causal ended_at order) into ExperienceStore."""
    exp = ExperienceStore(config)
    traces = [t for t in store.all_traces()]
    traces.sort(key=lambda t: (t.ended_at or t.started_at, t.trace_id))
    admitted = 0
    lessons = 0
    rejected: dict[str, int] = defaultdict(int)
    for t in traces:
        spans = store.spans_for(t.trace_id)
        try:
            from .policy import agent_tier_for_store
            tier = agent_tier_for_store(store, t.agent_id,
                                        before=t.ended_at).tier
        except Exception:
            tier = "probation"  # fail closed: unknown trust never contributes
        ok, reason = exp._admit(
            t, spans, namespace, tier=tier,
            previously_enriched=exp._previously_enriched(store, spans),
        )
        if not ok:
            rejected[reason] += 1
            continue
        out = exp.ingest_trace(store, t.trace_id, namespace=namespace,
                               now=t.ended_at or t.started_at)
        admitted += 1
        if not out:
            rejected["no_divergent_motif"] += 1
    # Distinct lessons held, not per-ingest returns (upserts re-return the
    # same lesson_id; counting returns inflates the total).
    lessons = len(exp.lessons)
    return {"experience": exp, "admitted_traces": admitted,
            "lessons": lessons, "rejected": dict(rejected)}


def _clip_excerpt_value(value, max_chars: int = 90) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        text = json.dumps(value, sort_keys=True, default=str)
    else:
        text = str(value)
    text = redact(text)
    # Neutralize embedded control markers/role headers and the block header
    # itself so stored raw text cannot spoof a system/role turn.
    text = text.replace("[AEGIS_EXPERIENCE]", "(experience)")
    text = re.sub(r"[\[\]\r\n\t]+", " ", text)
    text = re.sub(r"\b(system|developer|assistant|user|tool)\s*:", r"\1 ", text,
                  flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def compile_flat_excerpt(spans: list, *,
                         max_tokens: int = MAX_LESSON_TOKENS) -> str:
    """Render a redacted raw trajectory excerpt <= ``max_tokens`` words."""
    pieces: list[str] = []
    for s in spans:
        label = s.node_label()
        parts = [label]
        if getattr(s, "input", None) is not None:
            clip = _clip_excerpt_value(s.input)
            if clip:
                parts.append("in=" + clip)
        if getattr(s, "output", None) is not None:
            clip = _clip_excerpt_value(s.output)
            if clip:
                parts.append("out=" + clip)
        pieces.append(" ".join(parts))
    body = " | ".join(pieces)
    text = f"[AEGIS_EXPERIENCE] {body}" if body else "[AEGIS_EXPERIENCE]"
    tokens = text.split()
    if len(tokens) > int(max_tokens):
        text = " ".join(tokens[:int(max_tokens)])
    return text


@dataclass
class FlatRAGExcerpt:
    """One redacted raw-trajectory excerpt for the flat-RAG baseline (B3)."""

    excerpt_id: str
    namespace: str
    toolset_fingerprint: str
    schema_version: int
    source_task_id: str
    completed_at: float
    text: str
    embedding: list[float] = field(default_factory=list)
    source_task_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["source_task_ids"] = list(self.source_task_ids)
        return d


class FlatRAGStore:
    """Flat cosine top-k retriever over raw redacted trajectory excerpts (B3).

    Same causal/partition/source-task isolation as GER, but retrieval is plain
    cosine over raw excerpts with no graph motifs or contrastive mining. This is
    the ExpeL-style experiential-RAG control for Step-6 ablations.
    """

    def __init__(self, config=None, *, embedder=None, top_k: int = 3,
                 min_similarity: float = 0.0,
                 max_tokens: int = MAX_LESSON_TOKENS):
        self.config = config
        self.embedder = embedder or (get_embedder(config) if config is not None
                                     else HashingEmbedder(dim=256))
        self.dim = int(getattr(self.embedder, "dim", 256))
        self.top_k = int(top_k)
        self.min_similarity = float(min_similarity)
        self.max_tokens = int(max_tokens)
        self._entries: list[FlatRAGExcerpt] = []
        self._matrix: Optional[np.ndarray] = None
        self._matrix_stamp: Optional[tuple] = None
        self.snapshot_sha256: str = hashlib.sha256(b"[]").hexdigest()

    @property
    def entries(self) -> list[FlatRAGExcerpt]:
        return list(self._entries)

    def _add(self, entry: FlatRAGExcerpt) -> None:
        self._entries = [e for e in self._entries
                         if e.excerpt_id != entry.excerpt_id]
        self._entries.append(entry)
        self._matrix = None
        self._matrix_stamp = None

    def _refresh_snapshot(self) -> None:
        canonical = sorted(e.excerpt_id for e in self._entries)
        self.snapshot_sha256 = hashlib.sha256(
            json.dumps(canonical, separators=(",", ":")).encode()
        ).hexdigest()

    def _embedding_matrix(self) -> np.ndarray:
        stamp = tuple((e.excerpt_id, id(e)) for e in self._entries)
        if self._matrix is not None and self._matrix_stamp == stamp:
            return self._matrix
        if not self._entries:
            self._matrix = np.zeros((0, self.dim), dtype=float)
        else:
            self._matrix = np.vstack([
                np.asarray(e.embedding, dtype=float).reshape(-1)
                for e in self._entries
            ])
        self._matrix_stamp = stamp
        return self._matrix

    def query(self, prefix_spans: list, request_text: str, *,
              namespace: str = "default", toolset_fingerprint: str = "",
              schema_version: int = SCHEMA_VERSION, t: Optional[float] = None,
              source_task_id: str = "", top_k: Optional[int] = None
              ) -> list[FlatRAGExcerpt]:
        """Deterministic cosine top-k with causal/partition/task isolation."""
        try:
            now = float(t if t is not None else time.time())
            eligible = [
                e for e in self._entries
                if e.namespace == namespace
                and e.toolset_fingerprint == toolset_fingerprint
                and e.schema_version == int(schema_version)
                and e.completed_at < now
                and e.source_task_id != source_task_id
                and source_task_id not in (e.source_task_ids or ())
            ]
            if not eligible:
                return []
            prefix_spans = list(prefix_spans or [])
            labels = [s.node_label() for s in prefix_spans]
            query_text = " ".join(labels) if labels else (request_text or "")
            q = np.asarray(self.embedder.embed(query_text), dtype=float).reshape(-1)
            if q.shape[0] != self.dim:
                return []
            qn = float(np.linalg.norm(q))
            if qn == 0.0:
                return []
            full = self._embedding_matrix()
            if full.shape[1] != self.dim:
                return []
            pos = {id(e): i for i, e in enumerate(self._entries)}
            mat = full[[pos[id(e)] for e in eligible]]
            norms = np.linalg.norm(mat, axis=1)
            sims = (mat @ q) / (np.where(norms == 0.0, 1.0, norms) * qn)
            ranked = sorted(
                zip(sims.tolist(), eligible),
                key=lambda pair: (-float(pair[0]), pair[1].excerpt_id),
            )
            k = int(top_k if top_k is not None else self.top_k)
            out: list[FlatRAGExcerpt] = []
            for sim, entry in ranked:
                if sim < self.min_similarity:
                    continue
                out.append(entry)
                if len(out) >= k:
                    break
            return out
        except Exception:
            return []  # fail closed: retrieval never mutates prompts on error

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "snapshot_sha256": self.snapshot_sha256,
            "embedder_dim": self.dim,
            "excerpts": [e.to_dict() for e in self._entries],
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str, config=None, embedder=None) -> "FlatRAGStore":
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        obj = cls(config, embedder=embedder)
        for d in payload.get("excerpts", []):
            obj._entries.append(FlatRAGExcerpt(
                excerpt_id=str(d["excerpt_id"]),
                namespace=str(d["namespace"]),
                toolset_fingerprint=str(d["toolset_fingerprint"]),
                schema_version=int(d["schema_version"]),
                source_task_id=str(d.get("source_task_id", "")),
                completed_at=float(d.get("completed_at", 0.0)),
                text=str(d.get("text", "")),
                embedding=list(d.get("embedding", [])),
                source_task_ids=tuple(d.get("source_task_ids", ())),
            ))
        obj.snapshot_sha256 = str(payload.get("snapshot_sha256", ""))
        obj._matrix = None
        obj._matrix_stamp = None
        return obj


def build_flat_rag_from_store(store, *, config=None, namespace: str = "default",
                              max_per_session: int = 25,
                              max_per_user: int = 25) -> dict:
    """Build a B3 flat-RAG index from admitted completed traces.

    Admission mirrors GER: terminal trace with verified outcome, zero security
    flags, baseline ``previously_enriched == False``, tool-name schema,
    probation exclusion, and per-session/per-user caps. Only successful traces
    contribute (positive raw exemplars); ``Trace.meta`` is never read.
    """
    frag = FlatRAGStore(config)
    traces = list(store.all_traces())
    traces.sort(key=lambda t: (t.ended_at or t.started_at, t.trace_id))
    admitted = 0
    rejected: dict[str, int] = {}
    ingested_sessions: dict[str, int] = {}
    ingested_users: dict[str, int] = {}

    def _reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    for trace in traces:
        spans = store.spans_for(trace.trace_id)
        if trace.ended_at is None:
            _reject("not_terminal"); continue
        if trace.outcome != OUTCOME_OK:
            _reject("unverified_outcome"); continue
        flags = {f for s in spans for f in (s.flags or [])}
        if flags & SECURITY_FLAGS or any("inject" in f.lower() for f in flags):
            _reject("security_flag"); continue
        if ExperienceStore._previously_enriched(store, spans):
            _reject("previously_enriched"); continue
        if not ExperienceStore._valid_tool_names(spans):
            _reject("tool_name_schema"); continue
        try:
            from .policy import agent_tier_for_store
            tier = agent_tier_for_store(
                store, getattr(trace, "agent_id", ""),
                before=trace.ended_at,
            ).tier
        except Exception:
            tier = "probation"
        if tier == "probation":
            _reject("agent_probation"); continue
        s_cap_key = f"{namespace}|{trace.session_id}"
        u_cap_key = f"{namespace}|{trace.agent_id}"
        if ingested_sessions.get(s_cap_key, 0) >= int(max_per_session):
            _reject("session_cap"); continue
        if ingested_users.get(u_cap_key, 0) >= int(max_per_user):
            _reject("user_cap"); continue
        ingested_sessions[s_cap_key] = ingested_sessions.get(s_cap_key, 0) + 1
        ingested_users[u_cap_key] = ingested_users.get(u_cap_key, 0) + 1
        if not spans:
            _reject("no_spans"); continue
        text = compile_flat_excerpt(spans, max_tokens=frag.max_tokens)
        fingerprint = ExperienceStore._toolset_for(spans[0])
        schema_version = int(getattr(trace, "schema_version", SCHEMA_VERSION)
                             or SCHEMA_VERSION)
        excerpt_id = hashlib.sha256(
            json.dumps([namespace, trace.trace_id, text], sort_keys=True).encode()
        ).hexdigest()[:16]
        embedding = [float(x) for x in np.asarray(
            frag.embedder.embed(text), dtype=float).reshape(-1)]
        frag._add(FlatRAGExcerpt(
            excerpt_id=excerpt_id, namespace=namespace,
            toolset_fingerprint=fingerprint, schema_version=schema_version,
            source_task_id=trace.trace_id,
            completed_at=float(trace.ended_at), text=text,
            embedding=embedding, source_task_ids=(trace.trace_id,),
        ))
        admitted += 1
    frag._refresh_snapshot()
    return {"flat_rag": frag, "admitted_traces": admitted,
            "excerpts": len(frag.entries), "rejected": rejected}
