import unittest
from unittest.mock import Mock, patch

from src.graph.nodes import build_context, retrieve_text
from src.retrieval.reranker import rerank
from src.retrieval.searcher import search


def _candidates(count: int) -> list[dict]:
    return [
        {"embedding_id": f"chunk-{index}", "content": f"passage {index}", "score": 1 - index / 100}
        for index in range(count)
    ]


class SearchRerankerIntegrationTests(unittest.TestCase):
    @patch("src.retrieval.searcher.rerank")
    @patch("src.retrieval.searcher._search_text")
    def test_over_retrieves_then_reranks_to_requested_top_k(
        self,
        search_text_mock,
        rerank_mock,
    ):
        candidates = _candidates(30)
        reranked = list(reversed(candidates))[:5]
        search_text_mock.return_value = candidates
        rerank_mock.return_value = reranked

        result = search(
            "question",
            k_text=5,
            use_reranker=True,
            reranker_candidate_k=30,
        )

        search_text_mock.assert_called_once_with("question", k=30, where=None)
        rerank_mock.assert_called_once_with("question", candidates, top_k=5)
        self.assertEqual(result["text_results"], reranked)
        self.assertTrue(result["reranker_applied"])
        self.assertEqual(result["retrieved_candidates"], 30)
        self.assertEqual(result["reranker_error"], "")

    @patch("src.retrieval.searcher.rerank")
    @patch("src.retrieval.searcher._search_text")
    def test_disabled_reranker_uses_vector_top_k(self, search_text_mock, rerank_mock):
        candidates = _candidates(5)
        search_text_mock.return_value = candidates

        result = search("question", k_text=5, use_reranker=False)

        search_text_mock.assert_called_once_with("question", k=5, where=None)
        rerank_mock.assert_not_called()
        self.assertEqual(result["text_results"], candidates)
        self.assertFalse(result["reranker_applied"])

    @patch("src.retrieval.searcher.rerank", side_effect=RuntimeError("model unavailable"))
    @patch("src.retrieval.searcher._search_text")
    def test_reranker_failure_falls_back_to_vector_order(
        self,
        search_text_mock,
        rerank_mock,
    ):
        candidates = _candidates(10)
        search_text_mock.return_value = candidates

        result = search(
            "question",
            k_text=5,
            use_reranker=True,
            reranker_candidate_k=10,
        )

        self.assertEqual(result["text_results"], candidates[:5])
        self.assertFalse(result["reranker_applied"])
        self.assertTrue(result["reranker_error"])

    @patch("src.retrieval.searcher._search_images", return_value=[{"caption": "figure"}])
    @patch("src.retrieval.searcher._search_text")
    def test_image_only_mode_does_not_repeat_text_retrieval(
        self,
        search_text_mock,
        search_images_mock,
    ):
        result = search("diagram", mode="image")

        search_text_mock.assert_not_called()
        search_images_mock.assert_called_once_with("diagram", k=3, where=None)
        self.assertEqual(result["image_results"], [{"caption": "figure"}])


class RerankerScoringTests(unittest.TestCase):
    @patch("src.retrieval.reranker._get_reranker")
    def test_cross_encoder_scores_define_final_order(self, get_reranker_mock):
        model = Mock()
        model.predict.return_value = [0.2, 3.5, -1.0]
        get_reranker_mock.return_value = model
        candidates = _candidates(3)

        results = rerank("question", candidates, top_k=2)

        self.assertEqual([result["embedding_id"] for result in results], ["chunk-1", "chunk-0"])
        self.assertEqual(results[0]["rerank_rank"], 1)
        self.assertEqual(results[1]["rerank_rank"], 2)
        model.predict.assert_called_once_with(
            [
                ("question", "passage 0"),
                ("question", "passage 1"),
                ("question", "passage 2"),
            ],
            batch_size=16,
            show_progress_bar=False,
        )


class GraphRerankerIntegrationTests(unittest.TestCase):
    @patch("src.graph.nodes.search")
    def test_graph_passes_reranker_controls_to_search(self, search_mock):
        search_mock.return_value = {
            "text_results": [],
            "image_results": [],
            "reranker_applied": True,
            "reranker_error": "",
            "retrieved_candidates": 25,
        }

        result = retrieve_text(
            {
                "query": "question",
                "library_id": "library-1",
                "use_reranker": True,
                "reranker_candidate_k": 25,
            }
        )

        search_mock.assert_called_once_with(
            "question",
            k_text=5,
            mode="text_only",
            library_id="library-1",
            use_reranker=True,
            reranker_candidate_k=25,
        )
        self.assertTrue(result["reranker_applied"])
        self.assertEqual(result["retrieved_candidates"], 25)

    def test_context_citations_include_both_retrieval_scores(self):
        result = build_context(
            {
                "retrieval_mode": "text_only",
                "text_results": [
                    {
                        "paper_title": "Paper",
                        "section_title": "Results",
                        "page_number": 4,
                        "content": "Relevant passage",
                        "score": 0.81,
                        "rerank_score": 4.2,
                    }
                ],
                "image_results": [],
            }
        )

        citation = result["citations"][0]
        self.assertEqual(citation["vector_score"], 0.81)
        self.assertEqual(citation["rerank_score"], 4.2)


if __name__ == "__main__":
    unittest.main()
