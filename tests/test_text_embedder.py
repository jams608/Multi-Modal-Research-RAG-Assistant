from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.embeddings import text_embedder


class TextEmbedderModelSourceTests(unittest.TestCase):
    def test_existing_local_model_path_is_preferred(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(text_embedder.settings, "bge_model_local_path", temp_dir),
                patch.object(text_embedder.settings, "embedding_model", "BAAI/bge-m3"),
            ):
                source = text_embedder._resolve_model_source()

        self.assertEqual(source, str(Path(temp_dir).resolve()))

    def test_missing_local_model_path_falls_back_to_model_id(self) -> None:
        missing_path = "./models/this-model-does-not-exist"
        with (
            patch.object(text_embedder.settings, "bge_model_local_path", missing_path),
            patch.object(text_embedder.settings, "embedding_model", "BAAI/bge-m3"),
        ):
            source = text_embedder._resolve_model_source()

        self.assertEqual(source, "BAAI/bge-m3")


if __name__ == "__main__":
    unittest.main()
