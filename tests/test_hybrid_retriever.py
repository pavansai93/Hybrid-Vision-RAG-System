"""
Unit tests for retrieval/hybrid_retriever.py — covers pure logic only
(Reciprocal Rank Fusion). Does NOT load embedding/reranker models or hit
any network — those are integration-level concerns covered by
tests/eval.py against the real pipeline.

Run: pytest tests/test_hybrid_retriever.py -v
"""

from retrieval.hybrid_retriever import _reciprocal_rank_fusion


def test_rrf_single_list_preserves_order():
    """With only one ranked list, fused scores should decrease monotonically
    in the same order as the input."""
    ranks = ["a", "b", "c"]
    scores = _reciprocal_rank_fusion([ranks])
    assert scores["a"] > scores["b"] > scores["c"]


def test_rrf_agreement_boosts_score():
    """A block ranked highly by BOTH methods should score higher than one
    ranked highly by only one method — this is the whole point of RRF."""
    bm25_ranks = ["x", "y", "z"]
    vector_ranks = ["x", "z", "y"]
    scores = _reciprocal_rank_fusion([bm25_ranks, vector_ranks])
    # "x" is #1 in both lists -> should have the highest fused score
    assert scores["x"] == max(scores.values())


def test_rrf_disjoint_lists_includes_all_ids():
    """Fusion should include every id seen in any input list, even ones
    that only appear in one of the ranked lists."""
    bm25_ranks = ["a", "b"]
    vector_ranks = ["c", "d"]
    scores = _reciprocal_rank_fusion([bm25_ranks, vector_ranks])
    assert set(scores.keys()) == {"a", "b", "c", "d"}


def test_rrf_empty_lists_returns_empty():
    scores = _reciprocal_rank_fusion([[], []])
    assert scores == {}


def test_rrf_k_parameter_affects_score_but_not_ranking():
    """A larger k should compress score differences (RRF's smoothing
    parameter) but must not change the RELATIVE order of results."""
    ranks = ["a", "b", "c"]
    scores_small_k = _reciprocal_rank_fusion([ranks], k=1)
    scores_large_k = _reciprocal_rank_fusion([ranks], k=1000)

    order_small = sorted(scores_small_k, key=lambda x: scores_small_k[x], reverse=True)
    order_large = sorted(scores_large_k, key=lambda x: scores_large_k[x], reverse=True)
    assert order_small == order_large == ["a", "b", "c"]

    # smoothing effect: score spread should shrink as k grows
    spread_small = scores_small_k["a"] - scores_small_k["c"]
    spread_large = scores_large_k["a"] - scores_large_k["c"]
    assert spread_small > spread_large