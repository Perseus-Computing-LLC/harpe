"""Regression tests for all P0, P1, and P2 fixes from the 2026-12-01 Harpe code review."""

from __future__ import annotations

import concurrent.futures
import pathlib
import threading
import pytest
from pydantic import ValidationError

import harpe
from harpe import (
    ActionOutcome,
    AgentSelfHistoryTracker,
    Claim,
    ContextBudgetEngine,
    ContextItem,
    DynamicToolCompressor,
    END,
    LRUArtifactStore,
    ProfileLedger,
    PrunePolicy,
    StateGraph,
    StateLedger,
    StatePair,
    StaleFencingTokenError,
    SuppressionController,
    SuppressionRule,
    SuppressionScope,
    TokenBudget,
    format_official_cot_prompt,
    normalize_temporal_chunk,
    resolve_relative_dates,
)
from harpe.profile import ProfileStatement, ResolvedStatement, _select


# ---------------------------------------------------------------------------
# P0 #6: bool coercion and NaN / ±inf rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"priority": False},
        {"priority": True},
        {"token_count": True},
        {"token_count": False},
        {"created_at": True},
        {"created_at": False},
    ],
)
def test_context_item_rejects_bool_numeric_fields(kwargs):
    with pytest.raises(ValidationError):
        ContextItem(id="x", content="hello", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_budget": True},
        {"total_budget": False},
        {"total_budget": 1000, "reserved_completion": True},
        {"total_budget": 1000, "reserved_tools": False},
        {"total_budget": 1000, "safety_margin": True},
        {"total_budget": 1000, "system_reserve": True},
        {"total_budget": 1000, "tool_reserve": False},
        {"total_budget": 1000, "completion_reserve": True},
    ],
)
def test_token_budget_rejects_bool_fields(kwargs):
    with pytest.raises(ValidationError):
        TokenBudget(**kwargs)


def test_token_budget_none_aliases_keep_defaults():
    b = TokenBudget(total_budget=1000, system_reserve=None, tool_reserve=None, completion_reserve=None)
    assert b.safety_margin == 0
    assert b.reserved_tools == 0
    assert b.reserved_completion == 0
    assert b.available_context == 1000


@pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
def test_context_item_rejects_non_finite_created_at(bad_float):
    with pytest.raises(ValidationError):
        ContextItem(id="x", content="hello", created_at=bad_float)


@pytest.mark.parametrize("key", ["relevance", "rrf_score", "attention_density", "suppression_discount"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), True, False, "nan", "inf", "abc"])
def test_context_item_rejects_bad_numeric_metadata(key, bad_val):
    with pytest.raises(ValidationError):
        ContextItem(id="x", content="hello", metadata={key: bad_val})


def test_synthesize_rejects_hook_injected_nan_and_bad_now():
    class PoisonHook:
        def pre_prune(self, items):
            items[0].metadata["relevance"] = float("nan")

        def post_prune(self, report):
            pass

    items = [ContextItem(id="a", content="alpha", token_count=10, created_at=100.0)]
    budget = TokenBudget(total_budget=100)

    engine = ContextBudgetEngine()
    with pytest.raises(ValueError, match="now"):
        engine.synthesize(items, budget, policy=PrunePolicy.KNAPSACK_DP, now=float("nan"))
    with pytest.raises(ValueError, match="temporal_boost"):
        engine.synthesize(items, budget, policy=PrunePolicy.KNAPSACK_DP, temporal_boost=float("inf"))

    hooked_engine = ContextBudgetEngine(hooks=[PoisonHook()])
    with pytest.raises(ValueError, match="relevance"):
        hooked_engine.synthesize(items, budget, policy=PrunePolicy.KNAPSACK_DP)
    with pytest.raises(ValueError, match="relevance"):
        hooked_engine.synthesize(items, budget, policy=PrunePolicy.LEAST_RELEVANT)


def test_to_context_str_validates_fence_nonce():
    engine = ContextBudgetEngine()
    items = [
        ContextItem(id="u1", role="user", content="hi", token_count=5),
        ContextItem(id="t1", role="tool", content="out", token_count=5),
    ]
    report = engine.synthesize(items, TokenBudget(total_budget=100))
    for bad_nonce in ["", 'abc"><evil>', "has space", "line\nbreak"]:
        with pytest.raises(ValueError, match="fence_nonce"):
            report.to_context_str(fence_nonce=bad_nonce)
    ok = report.to_context_str(fence_nonce="valid_nonce-0123")
    assert 'fence="valid_nonce-0123"' in ok


# ---------------------------------------------------------------------------
# P1 #16: Soft suppression wiring, is_expired(now=0.0), metadata detachment
# ---------------------------------------------------------------------------


def test_suppression_is_expired_at_epoch_zero():
    rule = SuppressionRule(
        scope=SuppressionScope.EXACT_ID,
        target="x",
        reason="expiry test",
        expires_at=10.0,
    )
    # now=0.0 must be evaluated as 0.0, NOT replaced by time.time()
    assert rule.is_expired(now=0.0) is False
    assert rule.is_expired(now=10.0) is False
    assert rule.is_expired(now=10.1) is True


def test_soft_suppression_discounts_knapsack_selection_end_to_end():
    ctrl = SuppressionController()
    ctrl.add_rule(
        scope=SuppressionScope.EXACT_ID,
        target="a",
        reason="stale topic",
        discount_factor=0.05,
        hard_mute=False,
    )

    # Identical items with equal token_count, priority, relevance, and created_at.
    # Only one fits in the 50-token budget.
    nested = {"tags": ["original"]}
    item_a = ContextItem(
        id="a",
        content="topic alpha details",
        token_count=50,
        priority=50,
        created_at=1000.0,
        metadata={"relevance": 0.9, "nested": nested},
    )
    item_b = ContextItem(
        id="b",
        content="topic beta details",
        token_count=50,
        priority=50,
        created_at=1000.0,
        metadata={"relevance": 0.9},
    )

    retained, hard_muted = ctrl.filter_and_damp([item_a, item_b])
    assert hard_muted == []
    assert len(retained) == 2
    assert retained[0].metadata["suppression_discount"] == 0.05

    # Nested metadata must be detached from caller's original dict
    retained[0].metadata["nested"]["tags"].append("mutated")
    assert item_a.metadata["nested"]["tags"] == ["original"]

    engine = ContextBudgetEngine()
    report = engine.synthesize(
        retained,
        TokenBudget(total_budget=50),
        policy=PrunePolicy.KNAPSACK_DP,
    )
    assert [it.id for it in report.included_items] == ["b"]
    assert [it.id for it in report.pruned_items] == ["a"]


def test_suppression_regex_caching_and_invalid_pattern():
    valid_rule = SuppressionRule(scope=SuppressionScope.REGEX, target=r"secret_\d+", reason="regex test")
    invalid_rule = SuppressionRule(scope=SuppressionScope.REGEX, target=r"[unclosed", reason="bad regex test")

    hit = ContextItem(id="1", content="contains SECRET_42 inside", token_count=5)
    miss = ContextItem(id="2", content="benign text", token_count=5)

    assert valid_rule.matches(hit) is True
    assert valid_rule.matches(miss) is False
    assert invalid_rule.matches(hit) is False


# ---------------------------------------------------------------------------
# P1 #16: Multi-threaded synthesize() trace isolation
# ---------------------------------------------------------------------------


def test_concurrent_synthesize_has_no_knapsack_trace_race():
    engine = ContextBudgetEngine()
    budget = TokenBudget(total_budget=100)
    items = [
        ContextItem(id=f"i{k}", content=f"item {k}", token_count=20, priority=20 + k, created_at=float(k))
        for k in range(10)
    ]
    barrier = threading.Barrier(8)

    def worker(idx: int) -> None:
        barrier.wait()
        for _ in range(40):
            if idx % 2 == 0:
                rep = engine.synthesize(items, budget, policy=PrunePolicy.LOWEST_PRIORITY)
                assert rep.knapsack_solver is None
            else:
                rep = engine.synthesize(items, budget, policy=PrunePolicy.KNAPSACK_DP)
                assert rep.knapsack_solver in ("native", "python")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(worker, i) for i in range(8)]
        for f in futs:
            f.result()


# ---------------------------------------------------------------------------
# P1 #16: ProfileLedger _select(limit<=1) and mixed order tuple rejection
# ---------------------------------------------------------------------------


def test_profile_select_limit_one_and_zero_do_not_overflow():
    def mk(i: int, status: str) -> ResolvedStatement:
        stmt = ProfileStatement("university", f"stmt {i}", f"t{i}", None, (i, 0), False, frozenset())
        return ResolvedStatement(stmt, status)

    resolved = [
        mk(0, "established"),
        mk(1, "conflicting"),
        mk(2, "conflicting"),
        mk(3, "conflicting"),
    ]
    assert [r.statement.unit_id for r in _select(resolved, mutable=False, limit=1)] == ["t0"]
    assert _select(resolved, mutable=False, limit=0) == []
    assert _select(resolved, mutable=False, limit=-3) == []
    assert _select(resolved, mutable=True, limit=0) == []


def test_profile_ledger_rejects_incomparable_and_mixed_length_orders():
    ledger = ProfileLedger()
    ledger.add("t0", "I live in Denver.", order=(0, 0))

    with pytest.raises(ValueError, match="not comparable"):
        ledger.add("t1", "I live in Austin.", order=("session_1", 1))

    with pytest.raises(ValueError, match="length mismatch"):
        ledger.add("t2", "I live in Seattle.", order=(1,))

    with pytest.raises(ValueError, match="NaN"):
        ledger.add("t3", "I live in Miami.", order=(float("nan"), 0))

    # Ledger remains clean and queryable without TypeError
    assert ledger.latest_order == (0, 0)
    stmts = ledger.statements("residence")
    assert len(stmts) == 1
    assert "Denver" in ledger.render(["residence"])


# ---------------------------------------------------------------------------
# P1 #17 & P2 #22: Public API hygiene, py.typed, DTOC, SelfHistory, Routing, Prompts
# ---------------------------------------------------------------------------


def test_public_api_exports_state_ledger_and_drops_dead_simulators():
    assert StateLedger is not None
    assert Claim is not None
    assert StatePair is not None
    for name in ("StateLedger", "Claim", "StatePair", "StateGraph", "END", "StaleFencingTokenError"):
        assert name in harpe.__all__

    for removed in (
        "UnifiedMemoryPrefetcher",
        "WarpCoalescingAnalyzer",
        "HyDEQueryTransformer",
        "RAGTriadEvaluator",
        "CatastrophicForgettingEstimator",
        "KnowledgeIncorporationSelector",
        "FlashAttention3Model",
        "BlackwellNVFP4Quantizer",
        "VRAMFootprintEstimator",
        "ReActAgent",
    ):
        assert removed not in harpe.__all__
        assert not hasattr(harpe, removed)

    py_typed = pathlib.Path(harpe.__file__).with_name("py.typed")
    assert py_typed.is_file()


def test_dtoc_confidentiality_is_monotonic_and_store_thread_safe():
    comp = DynamicToolCompressor(min_compress_chars=40)
    payload = "secret line\n" * 20

    _, art1 = comp.maybe_compress("vault", payload, confidential=True)
    assert art1 is not None and art1.confidential is True

    _, art2 = comp.maybe_compress("vault", payload, confidential=False)
    assert art2 is not None and art2.confidential is True
    assert art2.ref_id == art1.ref_id

    store = LRUArtifactStore(max_bytes=2000)

    def stress(tid: int) -> None:
        c = DynamicToolCompressor(min_compress_chars=20)
        c._store = store
        for i in range(30):
            _, art = c.maybe_compress(f"tool_{tid}", f"t{tid}_i{i}_" + ("x" * 100))
            if art is not None:
                c.restore(art.ref_id)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(stress, t) for t in range(4)]
        for f in futs:
            f.result()

    assert store.total_bytes == sum(a.raw_byte_size for a in store.values())


def test_self_history_tracker_bounds_records_with_deque():
    tracker = AgentSelfHistoryTracker(max_records=3)
    for i in range(5):
        tracker.record_action("edit", f"step {i}", outcome=ActionOutcome.SUCCESS)
    recent = tracker.get_recent(limit=10)
    assert [r.description for r in recent] == ["step 4", "step 3", "step 2"]


def test_routing_temporal_edge_cases():
    with pytest.raises(ValueError, match="bool"):
        normalize_temporal_chunk("hello", timestamp=True)
    with pytest.raises(ValueError, match="finite"):
        normalize_temporal_chunk("hello", timestamp=float("nan"))

    # Huge timestamp triggers OverflowError/OSError fallback cleanly instead of crashing
    out = normalize_temporal_chunk("hello", timestamp=1e20)
    assert "hello" in out

    # Extreme relative month shift does not crash with ValueError
    assert resolve_relative_dates("200000 months ago", "2024-05-01") == "200000 months ago"


def test_prompt_positional_conventions_match_docstring():
    p3 = format_official_cot_prompt("ctx", "2026-01-01", "Who?")
    assert "<question_date> 2026-01-01 </question_date>" in p3
    assert "Who?" in p3

    p2 = format_official_cot_prompt("ctx", "Who?")
    assert "<question_date>" not in p2
    assert "<question>\n  Who?\n</question>" in p2
