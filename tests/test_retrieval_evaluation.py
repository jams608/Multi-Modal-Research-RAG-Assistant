import pytest

from src.retrieval.evaluation import aggregate, percentile, score_ranking


def _row() -> dict:
    return {
        "relevant_papers": ["P01", "P02"],
        "relevant_pages": {"P01": [5, 6], "P02": [8]},
    }


def test_score_ranking_separates_any_hit_recall_and_rank():
    results = [
        {"paper_label": "P03", "page_number": 1},
        {"paper_label": "P01", "page_number": 12},
        {"paper_label": "P01", "page_number": 5},
    ]

    metrics = score_ranking(_row(), results, k=3)

    assert metrics["paper_any_hit"] == 1.0
    assert metrics["paper_all_hit"] == 0.0
    assert metrics["paper_recall"] == 0.5
    assert metrics["page_any_hit"] == 1.0
    assert metrics["page_recall"] == pytest.approx(1 / 3)
    assert metrics["paper_mrr"] == 0.5
    assert metrics["page_mrr"] == pytest.approx(1 / 3)


def test_score_ranking_returns_zero_when_candidate_pool_misses_evidence():
    results = [{"paper_label": "P03", "page_number": 1}]

    metrics = score_ranking(_row(), results, k=1)

    assert metrics["paper_any_hit"] == 0.0
    assert metrics["paper_recall"] == 0.0
    assert metrics["page_any_hit"] == 0.0
    assert metrics["page_recall"] == 0.0
    assert metrics["paper_mrr"] == 0.0
    assert metrics["page_mrr"] == 0.0


def test_aggregate_can_select_human_verified_records():
    details = [
        {
            "answerable": True,
            "annotation_status": "human_verified",
            "metrics": {"5": {"page_any_hit": 1.0}},
        },
        {
            "answerable": True,
            "annotation_status": "assistant_verified_pending_human_review",
            "metrics": {"5": {"page_any_hit": 0.0}},
        },
        {
            "answerable": False,
            "annotation_status": "human_verified",
            "metrics": {},
        },
    ]

    all_records = aggregate(details, [5])
    human_records = aggregate(details, [5], "human_verified")

    assert all_records["questions"] == 2
    assert all_records["at_k"]["5"]["page_any_hit"] == 0.5
    assert human_records["questions"] == 1
    assert human_records["at_k"]["5"]["page_any_hit"] == 1.0


def test_percentile_uses_nearest_ordered_value():
    assert percentile([0.4, 0.1, 0.2, 0.3], 0.95) == 0.4
    assert percentile([], 0.95) == 0.0
