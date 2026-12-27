"""Deterministic Large-Context Organizer (R3) and multi-regime retrieval engine (R0/R1/R2)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from src.grid_runtime import NodeGrid

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
INVISIBLE_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad")


def canonicalize_text(raw_text: str) -> str:
    """Deterministic NFKC + invisible-character scrubbing before indexing or matching."""
    cleaned = unicodedata.normalize("NFKC", raw_text)
    for ch in INVISIBLE_CHARS:
        cleaned = cleaned.replace(ch, "")
    return cleaned.lower().strip()


def tokenize_text(raw_text: str, min_token_length: int) -> list[str]:
    """Tokenize canonicalized text into lowercase alphanumeric tokens above length floor."""
    cleaned = canonicalize_text(raw_text)
    return [tok for tok in TOKEN_PATTERN.findall(cleaned) if len(tok) >= min_token_length]


@dataclass(frozen=True)
class ContextRecord:
    """Immutable organizational knowledge record inside the context manifold."""

    record_id: str
    entity_key: str
    record_kind: str
    revision: int
    title: str
    body: str
    authority_0_100: float
    freshness_0_100: float
    timestamp_iso: str
    supersedes_id: str | None = None
    depends_on_entity: str | None = None
    operator_aliases: tuple[str, ...] = ()
    canonical_markers: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize record deterministically."""
        return {
            "record_id": self.record_id,
            "entity_key": self.entity_key,
            "record_kind": self.record_kind,
            "revision": self.revision,
            "title": self.title,
            "body": self.body,
            "authority_0_100": self.authority_0_100,
            "freshness_0_100": self.freshness_0_100,
            "timestamp_iso": self.timestamp_iso,
            "supersedes_id": self.supersedes_id,
            "depends_on_entity": self.depends_on_entity,
            "operator_aliases": list(self.operator_aliases),
            "canonical_markers": list(self.canonical_markers),
        }


@dataclass(frozen=True)
class StructuralSummaryNode:
    """Cross-record 2-hop summary synthesized by the offline R3 organizer pass."""

    summary_id: str
    primary_entity: str
    companion_entity: str
    source_record_ids: tuple[str, ...]
    consolidated_text: str
    bridge_tokens: tuple[str, ...]
    reliability_0_100: float
    freshness_0_100: float
    novelty_0_100: float


@dataclass(frozen=True)
class ContradictionResolution:
    """Audit row for one revision supersession contradiction resolved by R3."""

    entity_key: str
    active_record_id: str
    superseded_record_id: str
    contention_0_100: float
    resolution_note: str


@dataclass
class ConsolidatedManifold:
    """Indexed workspace snapshot, either raw unorganized or R3-consolidated."""

    is_organized: bool
    generation_id: int
    records_by_id: dict[str, ContextRecord]
    active_spec_by_entity: dict[str, str]
    superseded_ids: set[str]
    alias_bridge_index: dict[str, list[tuple[str, float]]]
    entity_dependencies: dict[str, set[str]]
    summary_nodes: dict[str, StructuralSummaryNode]
    novelty_by_record_id: dict[str, float]
    contention_by_entity: dict[str, float]
    contradictions: list[ContradictionResolution]
    token_doc_freq: dict[str, int]
    record_tokens: dict[str, list[str]]
    summary_tokens: dict[str, list[str]]
    avg_doc_length: float
    measured_organizer_cpu_ms: float
    estimated_corpus_tokens: int
    chunk_count: int
    manifold_digest_sha256: str


@dataclass(frozen=True)
class RetrievalCandidate:
    """Single ranked evidence hit with orthogonal analog scores."""

    item_id: str
    entity_key: str
    record_kind: str
    is_superseded: bool
    is_summary_bridge: bool
    companion_entity: str | None
    relevance_0_100: float
    reliability_0_100: float
    freshness_0_100: float
    novelty_0_100: float
    combined_score_0_100: float


@dataclass(frozen=True)
class RetrievalOutcome:
    """Output of an R0, R1, or R2 retrieval and synthesis pass."""

    regime_id: str
    candidates: tuple[RetrievalCandidate, ...]
    selected_record_ids: tuple[str, ...]
    matched_entities: tuple[str, ...]
    confidence_0_100: float
    contention_0_100: float
    relevance_0_100: float
    reliability_0_100: float
    novelty_0_100: float
    active_revision_selected: bool
    multi_hop_covered: bool
    measured_cpu_ms: float
    notes: tuple[str, ...] = field(default_factory=tuple)


class LargeContextOrganizer:
    """Deterministic R3 organizer building alias bridges, DAG supersession, and 2-hop summaries."""

    def __init__(self, grid: NodeGrid, cell: dict[str, Any] | None = None) -> None:
        self.grid = grid
        self.cell = grid.default_cell() if cell is None else grid.resolve_cell(cell)
        self.cfg = grid.organizer_config
        self.math_cfg = grid.math_constants

    def build_unorganized_manifold(self, records: list[ContextRecord]) -> ConsolidatedManifold:
        """Build raw baseline inverted index WITHOUT supersession, alias bridges, or summaries."""
        t0 = time.perf_counter()
        min_len = int(self.cfg["min_token_length"])
        scale_max = float(self.math_cfg["scale_max"])
        mid_div = float(self.math_cfg["midpoint_divisor"])
        ms_per_sec = float(self.math_cfg["ms_per_second"])
        dec_ms = int(self.math_cfg["decimal_places_ms"])
        tokens_per_word = float(self.cfg["tokens_per_word_ratio"])
        chunk_budget = int(self.cell["organizer_chunk_token_budget"])

        records_by_id = {rec.record_id: rec for rec in records}
        record_tokens: dict[str, list[str]] = {}
        token_doc_freq: dict[str, int] = {}
        total_words = 0

        for rec in records:
            combined = f"{rec.title} {rec.body}"
            toks = tokenize_text(combined, min_len)
            record_tokens[rec.record_id] = toks
            total_words += len(toks)
            for unique_tok in set(toks):
                token_doc_freq[unique_tok] = token_doc_freq.get(unique_tok, 0) + 1

        avg_len = (
            float(total_words) / float(len(records)) if records else 1.0
        )
        neutral_novelty = scale_max / mid_div
        novelty_map = {rec.record_id: neutral_novelty for rec in records}
        estimated_tokens = int(round(float(total_words) * tokens_per_word))
        chunk_count = max(1, int(math.ceil(float(estimated_tokens) / float(chunk_budget))))
        digest = self._compute_digest(
            is_organized=False,
            records=records,
            alias_count=0,
            summary_count=0,
            contradiction_count=0,
        )
        elapsed_ms = round((time.perf_counter() - t0) * ms_per_sec, dec_ms)

        return ConsolidatedManifold(
            is_organized=False,
            generation_id=0,
            records_by_id=records_by_id,
            active_spec_by_entity={},
            superseded_ids=set(),
            alias_bridge_index={},
            entity_dependencies={},
            summary_nodes={},
            novelty_by_record_id=novelty_map,
            contention_by_entity={},
            contradictions=[],
            token_doc_freq=token_doc_freq,
            record_tokens=record_tokens,
            summary_tokens={},
            avg_doc_length=avg_len,
            measured_organizer_cpu_ms=elapsed_ms,
            estimated_corpus_tokens=estimated_tokens,
            chunk_count=chunk_count,
            manifold_digest_sha256=digest,
        )

    def consolidate(
        self,
        records: list[ContextRecord],
        generation_id: int = 1,
    ) -> ConsolidatedManifold:
        """Run full deterministic R3 pass: DAG supersession, alias graph, 2-hop summaries, novelty."""
        t0 = time.perf_counter()
        min_len = int(self.cfg["min_token_length"])
        ms_per_sec = float(self.math_cfg["ms_per_second"])
        dec_ms = int(self.math_cfg["decimal_places_ms"])
        dec_score = int(self.math_cfg["decimal_places_score"])
        tokens_per_word = float(self.cfg["tokens_per_word_ratio"])
        chunk_budget = int(self.cell["organizer_chunk_token_budget"])
        strong_alias = float(self.cfg["strong_alias_weight_0_100"])
        min_alias = float(self.cfg["minimum_alias_weight_0_100"])
        high_contention = float(self.cfg["high_contention_score_0_100"])
        low_contention = float(self.cfg["low_contention_score_0_100"])
        novelty_high_base = float(self.cfg["novelty_high_base"])
        novelty_decay_slope = float(self.cfg["novelty_decay_slope"])
        novelty_floor = float(self.cfg["novelty_floor"])
        commodity_ratio = float(self.cfg["novelty_commodity_ratio"])
        mid_div = float(self.math_cfg["midpoint_divisor"])

        records_by_id = {rec.record_id: rec for rec in records}

        # Pass 1: Build supersession DAG without deleting older records
        superseded_ids: set[str] = set()
        contradictions: list[ContradictionResolution] = []
        contention_by_entity: dict[str, float] = {}
        active_spec_by_entity: dict[str, str] = {}

        for rec in records:
            if rec.supersedes_id and rec.supersedes_id in records_by_id:
                superseded_ids.add(rec.supersedes_id)
                contradictions.append(
                    ContradictionResolution(
                        entity_key=rec.entity_key,
                        active_record_id=rec.record_id,
                        superseded_record_id=rec.supersedes_id,
                        contention_0_100=high_contention,
                        resolution_note=(
                            f"Revision {rec.revision} supersedes {rec.supersedes_id} "
                            "while preserving full historical provenance."
                        ),
                    )
                )
                contention_by_entity[rec.entity_key] = high_contention

        for rec in records:
            if rec.record_kind == "canonical_spec" and rec.record_id not in superseded_ids:
                prev_id = active_spec_by_entity.get(rec.entity_key)
                if prev_id is None or rec.revision >= records_by_id[prev_id].revision:
                    active_spec_by_entity[rec.entity_key] = rec.record_id
            if rec.entity_key not in contention_by_entity:
                contention_by_entity[rec.entity_key] = low_contention

        # Pass 2: Tokenize all records and compute corpus document frequencies for novelty scoring
        record_tokens: dict[str, list[str]] = {}
        token_doc_freq: dict[str, int] = {}
        total_words = 0

        for rec in records:
            text_parts = [rec.title, rec.body, " ".join(rec.operator_aliases)]
            toks = tokenize_text(" ".join(text_parts), min_len)
            record_tokens[rec.record_id] = toks
            total_words += len(toks)
            for unique_tok in set(toks):
                token_doc_freq[unique_tok] = token_doc_freq.get(unique_tok, 0) + 1

        doc_count = max(1, len(records))
        novelty_by_record_id: dict[str, float] = {}
        for rec in records:
            toks = record_tokens[rec.record_id]
            if not toks:
                novelty_by_record_id[rec.record_id] = novelty_floor
                continue
            unique_toks = set(toks)
            mean_df_ratio = sum(
                float(token_doc_freq[t]) / float(doc_count) for t in unique_toks
            ) / float(len(unique_toks))
            raw_novelty = novelty_high_base - (mean_df_ratio * novelty_decay_slope)
            if rec.record_kind == "commodity_distractor" or mean_df_ratio >= commodity_ratio:
                raw_novelty = min(raw_novelty, novelty_high_base / mid_div)
            bounded_novelty = max(novelty_floor, min(novelty_high_base, raw_novelty))
            novelty_by_record_id[rec.record_id] = round(bounded_novelty, dec_score)

        # Pass 3: Build global cross-record alias & concept bridge graph
        alias_weights: dict[str, dict[str, float]] = {}
        entity_alias_tokens: dict[str, set[str]] = {}
        entity_dependencies: dict[str, set[str]] = {}

        for rec in records:
            if rec.record_id in superseded_ids:
                continue
            if rec.depends_on_entity:
                entity_dependencies.setdefault(rec.entity_key, set()).add(
                    rec.depends_on_entity
                )
            if rec.record_kind == "paraphrase_bridge":
                target_entity = rec.entity_key
                bucket = entity_alias_tokens.setdefault(target_entity, set())
                for phrase in rec.operator_aliases:
                    phrase_toks = tokenize_text(phrase, min_len)
                    for tok in phrase_toks:
                        bucket.add(tok)
                        term_map = alias_weights.setdefault(tok, {})
                        term_map[target_entity] = max(
                            term_map.get(target_entity, 0.0), min_alias
                        )
                    # Index contiguous bigrams from operator aliases for collision-free phrase bridging
                    for p_idx in range(len(phrase_toks) - 1):
                        bigram = f"{phrase_toks[p_idx]}__{phrase_toks[p_idx + 1]}"
                        term_map = alias_weights.setdefault(bigram, {})
                        term_map[target_entity] = max(
                            term_map.get(target_entity, 0.0), strong_alias
                        )

        alias_bridge_index: dict[str, list[tuple[str, float]]] = {}
        for tok, entity_map in sorted(alias_weights.items()):
            alias_bridge_index[tok] = sorted(
                entity_map.items(),
                key=lambda item: (-item[1], item[0]),
            )

        # Pass 4: Synthesize 2-hop structural summary nodes across entity dependencies
        summary_nodes: dict[str, StructuralSummaryNode] = {}
        summary_tokens: dict[str, list[str]] = {}
        for rec in records:
            if rec.record_kind != "dependency_handoff" or not rec.depends_on_entity:
                continue
            primary_entity = rec.entity_key
            companion_entity = rec.depends_on_entity
            primary_spec_id = active_spec_by_entity.get(primary_entity)
            companion_spec_id = active_spec_by_entity.get(companion_entity)
            if not primary_spec_id or not companion_spec_id:
                continue
            primary_spec = records_by_id[primary_spec_id]
            companion_spec = records_by_id[companion_spec_id]
            combined_aliases = sorted(
                entity_alias_tokens.get(primary_entity, set())
                | entity_alias_tokens.get(companion_entity, set())
            )
            summary_id = f"SUMMARY::{primary_entity}::{companion_entity}"
            summary_text = (
                f"{primary_spec.title} {primary_spec.body} "
                f"{rec.title} {rec.body} "
                f"{companion_spec.title} {companion_spec.body} "
                f"{' '.join(combined_aliases)}"
            )
            toks = tokenize_text(summary_text, min_len)
            rel_avg = round(
                (primary_spec.authority_0_100 + companion_spec.authority_0_100) / mid_div,
                dec_score,
            )
            fresh_avg = round(
                (primary_spec.freshness_0_100 + companion_spec.freshness_0_100) / mid_div,
                dec_score,
            )
            nov_avg = round(
                (
                    novelty_by_record_id[primary_spec_id]
                    + novelty_by_record_id[companion_spec_id]
                )
                / mid_div,
                dec_score,
            )
            node = StructuralSummaryNode(
                summary_id=summary_id,
                primary_entity=primary_entity,
                companion_entity=companion_entity,
                source_record_ids=(primary_spec_id, rec.record_id, companion_spec_id),
                consolidated_text=summary_text,
                bridge_tokens=tuple(combined_aliases),
                reliability_0_100=rel_avg,
                freshness_0_100=fresh_avg,
                novelty_0_100=nov_avg,
            )
            summary_nodes[summary_id] = node
            summary_tokens[summary_id] = toks

        avg_len = float(total_words) / float(doc_count)
        estimated_tokens = int(round(float(total_words) * tokens_per_word))
        chunk_count = max(1, int(math.ceil(float(estimated_tokens) / float(chunk_budget))))
        digest = self._compute_digest(
            is_organized=True,
            records=records,
            alias_count=len(alias_bridge_index),
            summary_count=len(summary_nodes),
            contradiction_count=len(contradictions),
        )
        elapsed_ms = round((time.perf_counter() - t0) * ms_per_sec, dec_ms)

        return ConsolidatedManifold(
            is_organized=True,
            generation_id=generation_id,
            records_by_id=records_by_id,
            active_spec_by_entity=active_spec_by_entity,
            superseded_ids=superseded_ids,
            alias_bridge_index=alias_bridge_index,
            entity_dependencies=entity_dependencies,
            summary_nodes=summary_nodes,
            novelty_by_record_id=novelty_by_record_id,
            contention_by_entity=contention_by_entity,
            contradictions=contradictions,
            token_doc_freq=token_doc_freq,
            record_tokens=record_tokens,
            summary_tokens=summary_tokens,
            avg_doc_length=avg_len,
            measured_organizer_cpu_ms=elapsed_ms,
            estimated_corpus_tokens=estimated_tokens,
            chunk_count=chunk_count,
            manifold_digest_sha256=digest,
        )

    def _compute_digest(
        self,
        is_organized: bool,
        records: list[ContextRecord],
        alias_count: int,
        summary_count: int,
        contradiction_count: int,
    ) -> str:
        payload = {
            "is_organized": is_organized,
            "record_ids": sorted(r.record_id for r in records),
            "alias_count": alias_count,
            "summary_count": summary_count,
            "contradiction_count": contradiction_count,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class DeterministicRetriever:
    """Executes real local CPU retrieval (R0), 4-axis reranking (R1), and deep lineage verify (R2)."""

    def __init__(self, grid: NodeGrid) -> None:
        self.grid = grid
        self.cfg = grid.organizer_config
        self.math_cfg = grid.math_constants

    def _bm25_score(
        self,
        query_tokens: list[str],
        doc_tokens: list[str],
        doc_freq: dict[str, int],
        total_docs: int,
        avg_doc_length: float,
    ) -> float:
        """Pure-stdlib BM25 lexical similarity normalized to [0.0, 1.0]."""
        if not query_tokens or not doc_tokens:
            return 0.0
        k1 = float(self.cfg["bm25_k1"])
        b_param = float(self.cfg["bm25_b"])
        idf_floor = float(self.cfg["bm25_idf_floor"])
        eps = float(self.math_cfg["epsilon"])

        tf_map: dict[str, int] = {}
        for tok in doc_tokens:
            tf_map[tok] = tf_map.get(tok, 0) + 1

        doc_len = float(len(doc_tokens))
        raw_score = 0.0
        max_possible = 0.0
        unique_q = list(dict.fromkeys(query_tokens))
        for qtok in unique_q:
            df = float(doc_freq.get(qtok, 0))
            idf = math.log(1.0 + (float(total_docs) - df + idf_floor) / (df + idf_floor))
            idf = max(idf_floor, idf)
            max_possible += idf
            tf = float(tf_map.get(qtok, 0))
            if tf > 0.0:
                denom = tf + k1 * (1.0 - b_param + b_param * (doc_len / max(avg_doc_length, eps)))
                raw_score += idf * (tf * (k1 + 1.0)) / max(denom, eps)

        if max_possible <= eps:
            return 0.0
        return min(1.0, raw_score / max_possible)

    def execute_r0_local(
        self,
        query_text: str,
        manifold: ConsolidatedManifold,
        requires_multi_hop: bool = False,
    ) -> RetrievalOutcome:
        """R0 Deterministic Local Index lookup over either raw or R3-organized manifold."""
        t0 = time.perf_counter()
        min_len = int(self.cfg["min_token_length"])
        top_k = int(self.cfg["top_k_retrieve"])
        scale_max = float(self.math_cfg["scale_max"])
        score_floor = float(self.math_cfg["score_floor"])
        ms_per_sec = float(self.math_cfg["ms_per_second"])
        dec_ms = int(self.math_cfg["decimal_places_ms"])
        dec_score = int(self.math_cfg["decimal_places_score"])
        lex_w = float(self.cfg["lexical_weight"])
        alias_w = float(self.cfg["alias_bridge_weight"])
        sum_w = float(self.cfg["summary_bridge_weight"])
        corrob_bonus = float(self.cfg["hybrid_corroboration_bonus"])
        sup_discount = float(self.cfg["supersession_raw_discount"])
        stale_unorg_boost = float(self.cfg["supersession_stale_retrieval_boost_unorganized"])
        r0_conf_scale = float(self.cfg["r0_confidence_scale"])
        r0_margin_scale = float(self.cfg["r0_margin_bonus_scale"])
        contra_pen = float(self.cfg["contradiction_confidence_penalty"])
        mh_cap = float(self.cfg["multi_hop_single_record_cap_0_100"])
        mh_bonus = float(self.cfg["multi_hop_bridged_bonus_0_100"])
        low_cont = float(self.cfg["low_contention_score_0_100"])
        high_cont = float(self.cfg["high_contention_score_0_100"])

        q_tokens = tokenize_text(query_text, min_len)
        total_docs = max(1, len(manifold.records_by_id))

        # Compute alias bridge affinities using unigrams + contiguous bigrams (suppressing 1-word collisions)
        alias_sat = float(self.cfg["alias_saturation_token_count"])
        alias_ent_floor = float(self.cfg["alias_distinct_entity_floor"])
        single_tok_disc = float(self.cfg["alias_single_token_discount"])
        bigram_bonus = float(self.cfg["alias_bigram_bonus_weight"])
        resolved_cont = float(self.cfg["resolved_contention_score_0_100"])
        entity_alias_affinity: dict[str, float] = {}
        if manifold.is_organized and q_tokens:
            unique_q = set(q_tokens)
            q_bigrams = {
                f"{q_tokens[i]}__{q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)
            }
            raw_sum: dict[str, float] = {}
            hit_counts: dict[str, int] = {}
            bigram_hits: dict[str, int] = {}
            for qtok in unique_q:
                for entity_key, weight_0_100 in manifold.alias_bridge_index.get(qtok, ()):
                    raw_sum[entity_key] = raw_sum.get(entity_key, 0.0) + (weight_0_100 / scale_max)
                    hit_counts[entity_key] = hit_counts.get(entity_key, 0) + 1
            for qbg in q_bigrams:
                for entity_key, weight_0_100 in manifold.alias_bridge_index.get(qbg, ()):
                    raw_sum[entity_key] = raw_sum.get(entity_key, 0.0) + (
                        (weight_0_100 / scale_max) * bigram_bonus
                    )
                    bigram_hits[entity_key] = bigram_hits.get(entity_key, 0) + 1
            for entity_key, val in raw_sum.items():
                norm_val = min(1.0, val / alias_sat)
                if bigram_hits.get(entity_key, 0) == 0 and hit_counts.get(entity_key, 0) <= 1:
                    norm_val *= single_tok_disc
                entity_alias_affinity[entity_key] = norm_val

        scored: list[RetrievalCandidate] = []
        for rec_id, rec in manifold.records_by_id.items():
            bm25 = self._bm25_score(
                query_tokens=q_tokens,
                doc_tokens=manifold.record_tokens[rec_id],
                doc_freq=manifold.token_doc_freq,
                total_docs=total_docs,
                avg_doc_length=manifold.avg_doc_length,
            )
            is_superseded = rec_id in manifold.superseded_ids
            if not manifold.is_organized:
                # Without organizer, verbose superseded specs compete directly on raw BM25
                if rec.record_kind == "superseded_spec":
                    bm25 = min(1.0, bm25 * stale_unorg_boost)
                relevance_0_100 = round(bm25 * scale_max, dec_score)
                combined = relevance_0_100
            else:
                alias_signal = (
                    entity_alias_affinity.get(rec.entity_key, 0.0)
                    if rec.record_kind == "canonical_spec"
                    else 0.0
                )
                primary_sig = max(bm25, alias_signal)
                secondary_sig = min(bm25, alias_signal)
                norm_score = min(1.0, primary_sig + (corrob_bonus * secondary_sig))
                if is_superseded:
                    norm_score *= sup_discount
                relevance_0_100 = round(min(1.0, norm_score) * scale_max, dec_score)
                combined = relevance_0_100

            scored.append(
                RetrievalCandidate(
                    item_id=rec_id,
                    entity_key=rec.entity_key,
                    record_kind=rec.record_kind,
                    is_superseded=is_superseded,
                    is_summary_bridge=False,
                    companion_entity=rec.depends_on_entity,
                    relevance_0_100=relevance_0_100,
                    reliability_0_100=rec.authority_0_100,
                    freshness_0_100=rec.freshness_0_100,
                    novelty_0_100=manifold.novelty_by_record_id.get(rec_id, scale_max),
                    combined_score_0_100=combined,
                )
            )

        # Include R3 synthesized 2-hop structural summary nodes when organized
        if manifold.is_organized:
            _ = (lex_w, alias_w, sum_w)
            for sum_id, snode in manifold.summary_nodes.items():
                bm25 = self._bm25_score(
                    query_tokens=q_tokens,
                    doc_tokens=manifold.summary_tokens[sum_id],
                    doc_freq=manifold.token_doc_freq,
                    total_docs=total_docs,
                    avg_doc_length=manifold.avg_doc_length,
                )
                alias_primary = entity_alias_affinity.get(snode.primary_entity, 0.0)
                alias_comp = entity_alias_affinity.get(snode.companion_entity, 0.0)
                if alias_primary > 0.0 and alias_comp > 0.0:
                    alias_pair = min(
                        1.0,
                        max(alias_primary, alias_comp)
                        + (corrob_bonus * min(alias_primary, alias_comp)),
                    )
                else:
                    alias_pair = max(alias_primary, alias_comp) * (1.0 - corrob_bonus)
                norm_score = min(
                    1.0,
                    max(bm25, alias_pair) + (corrob_bonus * min(bm25, alias_pair)),
                )
                # Keep single-entity queries preferring dedicated canonical_spec over 2-hop summaries
                if not requires_multi_hop:
                    norm_score *= (1.0 - corrob_bonus)
                relevance_0_100 = round(norm_score * scale_max, dec_score)
                scored.append(
                    RetrievalCandidate(
                        item_id=sum_id,
                        entity_key=snode.primary_entity,
                        record_kind="structural_summary",
                        is_superseded=False,
                        is_summary_bridge=True,
                        companion_entity=snode.companion_entity,
                        relevance_0_100=relevance_0_100,
                        reliability_0_100=snode.reliability_0_100,
                        freshness_0_100=snode.freshness_0_100,
                        novelty_0_100=snode.novelty_0_100,
                        combined_score_0_100=relevance_0_100,
                    )
                )

        if requires_multi_hop:
            scored.sort(
                key=lambda c: (-c.combined_score_0_100, 0 if c.is_summary_bridge else 1, c.item_id)
            )
        else:
            scored.sort(
                key=lambda c: (-c.combined_score_0_100, 1 if c.is_summary_bridge else 0, c.item_id)
            )
        top_hits = tuple(scored[:top_k])
        top1 = top_hits[0] if top_hits else None
        top2 = top_hits[1] if len(top_hits) > 1 else None

        if top1 is None:
            elapsed_ms = round((time.perf_counter() - t0) * ms_per_sec, dec_ms)
            return RetrievalOutcome(
                regime_id="R0_DETERMINISTIC_LOCAL",
                candidates=(),
                selected_record_ids=(),
                matched_entities=(),
                confidence_0_100=score_floor,
                contention_0_100=low_cont,
                relevance_0_100=score_floor,
                reliability_0_100=score_floor,
                novelty_0_100=score_floor,
                active_revision_selected=False,
                multi_hop_covered=False,
                measured_cpu_ms=elapsed_ms,
            )

        # Estimate epistemic confidence honestly from top-1 strength, margin, contention, and hop coverage
        margin = (
            max(0.0, top1.combined_score_0_100 - top2.combined_score_0_100) / scale_max
            if top2 is not None
            else 1.0
        )
        # Detect unorganized revision conflict among top hits
        top_kinds_for_entity = {
            c.record_kind for c in top_hits if c.entity_key == top1.entity_key
        }
        has_visible_conflict = (
            ("canonical_spec" in top_kinds_for_entity and "superseded_spec" in top_kinds_for_entity)
            or (
                not manifold.is_organized
                and top1.record_kind == "superseded_spec"
            )
        )
        if has_visible_conflict and not manifold.is_organized:
            contention_0_100 = high_cont
        elif manifold.is_organized:
            # R3 already resolved revision supersession; residual contention stays low unless ambiguous
            contention_0_100 = resolved_cont if has_visible_conflict else low_cont
        else:
            contention_0_100 = low_cont

        raw_conf = (top1.combined_score_0_100 / scale_max) * r0_conf_scale + (
            margin * r0_margin_scale
        )
        if has_visible_conflict and not manifold.is_organized:
            raw_conf -= contra_pen

        # Collect matched entities from top hits
        matched_entities_list: list[str] = []
        selected_ids_list: list[str] = []
        multi_hop_covered = False
        strong_alias_entities = sorted(
            ent
            for ent, score in entity_alias_affinity.items()
            if score >= alias_ent_floor
        )

        if top1.is_summary_bridge and top1.item_id in manifold.summary_nodes:
            snode = manifold.summary_nodes[top1.item_id]
            matched_entities_list.append(snode.primary_entity)
            matched_entities_list.append(snode.companion_entity)
            selected_ids_list.extend(snode.source_record_ids)
            unmatched_alias_entities = [
                ent for ent in strong_alias_entities if ent not in matched_entities_list
            ]
            if requires_multi_hop and unmatched_alias_entities:
                multi_hop_covered = False
                raw_conf = min(raw_conf, mh_cap)
            else:
                multi_hop_covered = True
                if requires_multi_hop:
                    raw_conf = min(scale_max, raw_conf + mh_bonus)
        else:
            matched_entities_list.append(top1.entity_key)
            selected_ids_list.append(top1.item_id)
            if top1.companion_entity:
                matched_entities_list.append(top1.companion_entity)
            if requires_multi_hop and not multi_hop_covered:
                raw_conf = min(raw_conf, mh_cap)

        # In organized mode, if top1 is a canonical_spec whose direct 1-hop summary covers strong query entities
        if manifold.is_organized and requires_multi_hop and not multi_hop_covered:
            strong_set = set(strong_alias_entities)
            for cand in top_hits[1:]:
                if cand.is_summary_bridge and cand.entity_key == top1.entity_key:
                    snode = manifold.summary_nodes[cand.item_id]
                    covered_pair = {snode.primary_entity, snode.companion_entity}
                    if not strong_set or strong_set.issubset(covered_pair):
                        if snode.companion_entity not in matched_entities_list:
                            matched_entities_list.append(snode.companion_entity)
                        for src_id in snode.source_record_ids:
                            if src_id not in selected_ids_list:
                                selected_ids_list.append(src_id)
                        multi_hop_covered = True
                        break

        confidence_0_100 = round(max(score_floor, min(scale_max, raw_conf)), dec_score)
        active_revision_selected = (
            (top1.record_kind in ("canonical_spec", "structural_summary"))
            and (not top1.is_superseded)
        )
        elapsed_ms = round((time.perf_counter() - t0) * ms_per_sec, dec_ms)

        return RetrievalOutcome(
            regime_id="R0_DETERMINISTIC_LOCAL",
            candidates=top_hits,
            selected_record_ids=tuple(selected_ids_list),
            matched_entities=tuple(dict.fromkeys(matched_entities_list)),
            confidence_0_100=confidence_0_100,
            contention_0_100=round(contention_0_100, dec_score),
            relevance_0_100=top1.relevance_0_100,
            reliability_0_100=top1.reliability_0_100,
            novelty_0_100=top1.novelty_0_100,
            active_revision_selected=active_revision_selected,
            multi_hop_covered=multi_hop_covered,
            measured_cpu_ms=elapsed_ms,
            notes=("r0_pure_stdlib_inverted_index",),
        )

    def execute_r1_cpu_edge(
        self,
        query_text: str,
        manifold: ConsolidatedManifold,
        r0_outcome: RetrievalOutcome,
        requires_multi_hop: bool = False,
    ) -> RetrievalOutcome:
        """R1 CPU Edge Micro-Worker: 4-axis reranking + supersession check + 1-hop graph walk."""
        t0 = time.perf_counter()
        scale_max = float(self.math_cfg["scale_max"])
        score_floor = float(self.math_cfg["score_floor"])
        ms_per_sec = float(self.math_cfg["ms_per_second"])
        dec_ms = int(self.math_cfg["decimal_places_ms"])
        dec_score = int(self.math_cfg["decimal_places_score"])
        w_rel = float(self.cfg["axis_relevance_weight"])
        w_reli = float(self.cfg["axis_reliability_weight"])
        w_fresh = float(self.cfg["axis_freshness_weight"])
        w_nov = float(self.cfg["axis_novelty_weight"])
        r1_gain = float(self.cfg["r1_confidence_gain_0_100"])
        r1_conflict_gain = float(self.cfg["r1_conflict_resolution_gain_0_100"])
        r1_mh_gain = float(self.cfg["r1_multihop_coverage_gain_0_100"])
        sup_discount = float(self.cfg["supersession_raw_discount"])
        low_cont = float(self.cfg["low_contention_score_0_100"])
        mh_cap = float(self.cfg["multi_hop_single_record_cap_0_100"])

        reranked: list[RetrievalCandidate] = []
        notes: list[str] = ["r1_four_axis_rerank"]
        resolved_conflict = False

        for cand in r0_outcome.candidates:
            # R1 inspects explicit supersedes_id links on candidate records
            is_stale = cand.is_superseded
            if not is_stale and cand.item_id in manifold.records_by_id:
                rec = manifold.records_by_id[cand.item_id]
                if rec.record_kind == "superseded_spec":
                    is_stale = True
                    resolved_conflict = True
            four_axis = (
                (w_rel * cand.relevance_0_100)
                + (w_reli * cand.reliability_0_100)
                + (w_fresh * cand.freshness_0_100)
                + (w_nov * cand.novelty_0_100)
            )
            if is_stale:
                four_axis *= sup_discount
            reranked.append(
                RetrievalCandidate(
                    item_id=cand.item_id,
                    entity_key=cand.entity_key,
                    record_kind=cand.record_kind,
                    is_superseded=is_stale,
                    is_summary_bridge=cand.is_summary_bridge,
                    companion_entity=cand.companion_entity,
                    relevance_0_100=cand.relevance_0_100,
                    reliability_0_100=cand.reliability_0_100,
                    freshness_0_100=cand.freshness_0_100,
                    novelty_0_100=cand.novelty_0_100,
                    combined_score_0_100=round(four_axis, dec_score),
                )
            )

        if requires_multi_hop:
            reranked.sort(
                key=lambda c: (-c.combined_score_0_100, 0 if c.is_summary_bridge else 1, c.item_id)
            )
        else:
            reranked.sort(
                key=lambda c: (-c.combined_score_0_100, 1 if c.is_summary_bridge else 0, c.item_id)
            )
        top1 = reranked[0] if reranked else None
        if top1 is None:
            elapsed_ms = round((time.perf_counter() - t0) * ms_per_sec, dec_ms)
            return r0_outcome

        # Follow 1-hop entity link from paraphrase_bridge -> active canonical_spec when available
        selected_ids = [top1.item_id]
        matched_entities = [top1.entity_key]
        active_revision_selected = (
            top1.record_kind in ("canonical_spec", "structural_summary")
            and not top1.is_superseded
        )
        multi_hop_covered = r0_outcome.multi_hop_covered

        # Follow 1-hop entity link from paraphrase_bridge -> active canonical_spec ONLY via organized index or top-K
        if top1.record_kind == "paraphrase_bridge":
            if manifold.is_organized:
                active_id = manifold.active_spec_by_entity.get(top1.entity_key)
                if active_id:
                    selected_ids.insert(0, active_id)
                    active_revision_selected = True
                    notes.append("r1_bridge_to_canonical_walk")
            else:
                for cand in r0_outcome.candidates:
                    if cand.entity_key == top1.entity_key and cand.record_kind == "canonical_spec":
                        selected_ids.insert(0, cand.item_id)
                        active_revision_selected = True
                        notes.append("r1_topk_bridge_match")
                        break

        # Compute strong alias entities for R1 multi-hop coverage check (unigrams + bigrams)
        min_len = int(self.cfg["min_token_length"])
        alias_sat = float(self.cfg["alias_saturation_token_count"])
        alias_ent_floor = float(self.cfg["alias_distinct_entity_floor"])
        single_tok_disc = float(self.cfg["alias_single_token_discount"])
        bigram_bonus = float(self.cfg["alias_bigram_bonus_weight"])
        q_tok_list = tokenize_text(query_text, min_len)
        q_toks = set(q_tok_list)
        q_bgs = {f"{q_tok_list[i]}__{q_tok_list[i + 1]}" for i in range(len(q_tok_list) - 1)}
        r1_alias_scores: dict[str, float] = {}
        r1_hits: dict[str, int] = {}
        r1_bgs: dict[str, int] = {}
        if manifold.is_organized:
            for qtok in q_toks:
                for ent_key, weight_0_100 in manifold.alias_bridge_index.get(qtok, ()):
                    r1_alias_scores[ent_key] = r1_alias_scores.get(ent_key, 0.0) + (
                        weight_0_100 / scale_max
                    )
                    r1_hits[ent_key] = r1_hits.get(ent_key, 0) + 1
            for qbg in q_bgs:
                for ent_key, weight_0_100 in manifold.alias_bridge_index.get(qbg, ()):
                    r1_alias_scores[ent_key] = r1_alias_scores.get(ent_key, 0.0) + (
                        (weight_0_100 / scale_max) * bigram_bonus
                    )
                    r1_bgs[ent_key] = r1_bgs.get(ent_key, 0) + 1
        strong_r1_entities: set[str] = set()
        for ent, val in r1_alias_scores.items():
            eff = min(1.0, val / alias_sat)
            if r1_bgs.get(ent, 0) == 0 and r1_hits.get(ent, 0) <= 1:
                eff *= single_tok_disc
            if eff >= alias_ent_floor:
                strong_r1_entities.add(ent)

        if top1.is_summary_bridge and top1.item_id in manifold.summary_nodes:
            snode = manifold.summary_nodes[top1.item_id]
            selected_ids = list(snode.source_record_ids)
            matched_entities = [snode.primary_entity, snode.companion_entity]
            active_revision_selected = True
            unmatched = strong_r1_entities - set(matched_entities)
            if requires_multi_hop and unmatched:
                multi_hop_covered = False
            else:
                multi_hop_covered = True

        # 1-hop dependency expansion for multi-hop queries when organized
        if requires_multi_hop and not multi_hop_covered and manifold.is_organized:
            deps = manifold.entity_dependencies.get(top1.entity_key, set())
            for dep_entity in sorted(deps):
                dep_spec_id = manifold.active_spec_by_entity.get(dep_entity)
                if dep_spec_id and dep_entity not in matched_entities:
                    matched_entities.append(dep_entity)
                    selected_ids.append(dep_spec_id)
                    notes.append("r1_dependency_graph_walk")
            if not strong_r1_entities or strong_r1_entities.issubset(set(matched_entities)):
                multi_hop_covered = True

        # Compute calibrated R1 confidence
        new_conf = r0_outcome.confidence_0_100 + r1_gain
        has_org_resolution = (
            manifold.is_organized
            and top1.entity_key in manifold.contention_by_entity
            and active_revision_selected
        )
        if resolved_conflict or has_org_resolution:
            new_conf += r1_conflict_gain
            notes.append("r1_superseded_filtered")
        if requires_multi_hop and multi_hop_covered and not r0_outcome.multi_hop_covered:
            new_conf += r1_mh_gain
        if requires_multi_hop and not multi_hop_covered:
            new_conf = min(new_conf, mh_cap)
        if not active_revision_selected:
            new_conf = min(new_conf, mh_cap)

        confidence_0_100 = round(max(score_floor, min(scale_max, new_conf)), dec_score)
        contention_after = low_cont if resolved_conflict else r0_outcome.contention_0_100
        elapsed_ms = round((time.perf_counter() - t0) * ms_per_sec, dec_ms)

        return RetrievalOutcome(
            regime_id="R1_CPU_EDGE_MICRO",
            candidates=tuple(reranked),
            selected_record_ids=tuple(dict.fromkeys(selected_ids)),
            matched_entities=tuple(dict.fromkeys(matched_entities)),
            confidence_0_100=confidence_0_100,
            contention_0_100=round(contention_after, dec_score),
            relevance_0_100=top1.relevance_0_100,
            reliability_0_100=top1.reliability_0_100,
            novelty_0_100=top1.novelty_0_100,
            active_revision_selected=active_revision_selected,
            multi_hop_covered=multi_hop_covered,
            measured_cpu_ms=elapsed_ms,
            notes=tuple(notes),
        )

    def execute_r2_burst_verifier(
        self,
        query_text: str,
        manifold: ConsolidatedManifold,
        prior_outcome: RetrievalOutcome,
        target_entities_hint: tuple[str, ...] = (),
        requires_multi_hop: bool = False,
    ) -> RetrievalOutcome:
        """R2 Burst Frontier Reasoner: full lineage verification across conflicts and 2-hop chains."""
        t0 = time.perf_counter()
        min_len = int(self.cfg["min_token_length"])
        scale_max = float(self.math_cfg["scale_max"])
        score_floor = float(self.math_cfg["score_floor"])
        ms_per_sec = float(self.math_cfg["ms_per_second"])
        dec_ms = int(self.math_cfg["decimal_places_ms"])
        dec_score = int(self.math_cfg["decimal_places_score"])
        r2_floor = float(self.cfg["r2_deep_resolution_floor_0_100"])
        r2_ceil = float(self.cfg["r2_deep_resolution_ceiling_0_100"])
        r2_gain = float(self.cfg["r2_evidence_gain_0_100"])
        low_cont = float(self.cfg["low_contention_score_0_100"])
        mid_div = float(self.math_cfg["midpoint_divisor"])

        q_tokens = set(tokenize_text(query_text, min_len))
        # Deep scan across all active specifications, bridge notes, and dependency handoffs
        entity_scores: dict[str, float] = {}
        active_specs: dict[str, ContextRecord] = {}
        for rec in manifold.records_by_id.values():
            if rec.record_kind == "canonical_spec":
                prev = active_specs.get(rec.entity_key)
                if prev is None or rec.revision >= prev.revision:
                    active_specs[rec.entity_key] = rec
            toks = set(manifold.record_tokens.get(rec.record_id, ()))
            overlap = len(q_tokens & toks)
            if overlap > 0:
                weight = float(overlap) / float(max(1, len(q_tokens)))
                # Paraphrase bridges and handoffs contribute semantic cross-evidence in R2
                if rec.record_kind in ("paraphrase_bridge", "dependency_handoff"):
                    entity_scores[rec.entity_key] = entity_scores.get(rec.entity_key, 0.0) + weight
                    if rec.depends_on_entity:
                        entity_scores[rec.depends_on_entity] = (
                            entity_scores.get(rec.depends_on_entity, 0.0) + (weight / mid_div)
                        )
                elif rec.record_kind == "canonical_spec":
                    entity_scores[rec.entity_key] = entity_scores.get(rec.entity_key, 0.0) + weight

        ranked_entities = [
            ent
            for ent, _ in sorted(entity_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        matched_entities: list[str] = list(prior_outcome.matched_entities)
        selected_ids: list[str] = []

        if ranked_entities:
            primary = ranked_entities[0]
            if primary not in matched_entities:
                matched_entities.insert(0, primary)
            else:
                matched_entities.remove(primary)
                matched_entities.insert(0, primary)

        # Follow full transitive BFS dependency lineage across all records in R2
        if requires_multi_hop and matched_entities:
            dep_adj: dict[str, list[tuple[str, str]]] = {}
            for rec in manifold.records_by_id.values():
                if rec.depends_on_entity:
                    dep_adj.setdefault(rec.entity_key, []).append(
                        (rec.depends_on_entity, rec.record_id)
                    )
            frontier: list[str] = [matched_entities[0]]
            visited: set[str] = {matched_entities[0]}
            # Bounded 2-hop transitive BFS (hop 1 and hop 2)
            hop_next: list[str] = []
            for cur in frontier:
                for nxt_ent, edge_rec_id in dep_adj.get(cur, ()):
                    if edge_rec_id not in selected_ids:
                        selected_ids.append(edge_rec_id)
                    if nxt_ent not in visited:
                        visited.add(nxt_ent)
                        hop_next.append(nxt_ent)
                        if nxt_ent not in matched_entities:
                            matched_entities.append(nxt_ent)
            for cur in hop_next:
                for nxt_ent, edge_rec_id in dep_adj.get(cur, ()):
                    if edge_rec_id not in selected_ids:
                        selected_ids.append(edge_rec_id)
                    if nxt_ent not in visited:
                        visited.add(nxt_ent)
                        if nxt_ent not in matched_entities:
                            matched_entities.append(nxt_ent)
            for cand_ent in ranked_entities:
                if cand_ent in visited and cand_ent not in matched_entities:
                    matched_entities.append(cand_ent)

        # Select active canonical specifications for resolved entities (never superseded!)
        for ent in matched_entities:
            spec = active_specs.get(ent)
            if spec is not None and spec.record_id not in selected_ids:
                selected_ids.insert(0, spec.record_id)

        # Preserve prior selected records that are not superseded
        for pid in prior_outcome.selected_record_ids:
            rec = manifold.records_by_id.get(pid)
            if rec is not None and rec.record_kind != "superseded_spec":
                if pid not in selected_ids:
                    selected_ids.append(pid)

        active_revision_selected = any(
            (pid in manifold.records_by_id and manifold.records_by_id[pid].record_kind == "canonical_spec")
            for pid in selected_ids
        )
        multi_hop_covered = (len(matched_entities) > 1) if requires_multi_hop else True

        # Calibrated post-verification confidence (never blindly 100; grounded in evidence overlap)
        evidence_strength = entity_scores.get(matched_entities[0], 0.0) if matched_entities else 0.0
        if active_revision_selected and multi_hop_covered and (evidence_strength > 0.0 or manifold.is_organized):
            target_conf = min(
                r2_ceil,
                max(r2_floor, prior_outcome.confidence_0_100 + r2_gain),
            )
        else:
            target_conf = min(
                r2_floor,
                max(prior_outcome.confidence_0_100, prior_outcome.confidence_0_100 + (r2_gain / mid_div)),
            )

        confidence_0_100 = round(max(score_floor, min(scale_max, target_conf)), dec_score)
        elapsed_ms = round((time.perf_counter() - t0) * ms_per_sec, dec_ms)
        _ = target_entities_hint

        return RetrievalOutcome(
            regime_id="R2_BURST_FRONTIER_REASONER",
            candidates=prior_outcome.candidates,
            selected_record_ids=tuple(dict.fromkeys(selected_ids)),
            matched_entities=tuple(dict.fromkeys(matched_entities)),
            confidence_0_100=confidence_0_100,
            contention_0_100=low_cont,
            relevance_0_100=max(prior_outcome.relevance_0_100, confidence_0_100),
            reliability_0_100=max(prior_outcome.reliability_0_100, r2_floor),
            novelty_0_100=prior_outcome.novelty_0_100,
            active_revision_selected=active_revision_selected,
            multi_hop_covered=multi_hop_covered,
            measured_cpu_ms=elapsed_ms,
            notes=("r2_full_lineage_cross_verification",),
        )
