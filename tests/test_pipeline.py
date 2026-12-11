"""Focused tests for cleaning, semantic chunking, hybrid RRF, and refusal behavior."""

from pathlib import Path
import unittest

from src.chunk import semantic_chunk_pages
from src.clean import CleanedPage, clean_pages
from src.extract import ExtractedPage
from src.rag import RAGRetriever
from src.vector_store import MODEL_NAME, build_vector_index, load_embedding_model


class TestRAGPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_embedding_model(MODEL_NAME)

    def test_clean_removes_duplicates_headers_page_numbers(self) -> None:
        pages = [
            ExtractedPage(
                document="doc.pdf",
                page=1,
                text_layer_chars=0,
                image_count=1,
                ocr_chars=80,
                method="OCR",
                raw_text="HEADER LINE\n\nRolls-Royce\nPhantom\n\nThe Ultimate Luxury Sedan\n\nRolls-Royce Phantom\n\nPage 1",
            ),
            ExtractedPage(
                document="doc.pdf",
                page=2,
                text_layer_chars=0,
                image_count=1,
                ocr_chars=80,
                method="OCR",
                raw_text="HEADER LINE\n\nRolls-Royce\nPhantom II\n\nA Royal Masterpiece\n\nRolls-Royce Phantom Il\n\n2",
            ),
            ExtractedPage(
                document="doc.pdf",
                page=3,
                text_layer_chars=0,
                image_count=1,
                ocr_chars=60,
                method="OCR",
                raw_text="HEADER LINE\n\nRolls-Royce\nGhost\n\nEffortless Elegance\n\nRolls-Royce Ghost\n\nPage 3 of 3",
            ),
        ]
        report = clean_pages(pages)
        self.assertEqual(report.counts["Header and Footer Removal"], 3)
        self.assertEqual(report.counts["Page Number Removal"], 3)
        self.assertEqual(report.counts["Duplicate Text Removal"], 3)
        self.assertIn("Phantom II", report.pages[1].cleaned_text)
        self.assertEqual(report.pages[0].cleaned_text, "Rolls-Royce Phantom. The Ultimate Luxury Sedan.")

    def test_semantic_chunking_never_crosses_pages(self) -> None:
        pages = [
            CleanedPage("doc.pdf", 1, "", "Rolls-Royce Phantom. The Ultimate Luxury Sedan."),
            CleanedPage("doc.pdf", 2, "", "Rolls-Royce Cullinan. The Luxury SUV."),
        ]
        chunks = semantic_chunk_pages(pages, model=self.model, similarity_threshold=0.3)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].page, 1)
        self.assertEqual(chunks[1].page, 2)

    def test_hybrid_retrieval_and_refusal(self) -> None:
        pages = [
            CleanedPage("doc.pdf", 2, "", "Rolls-Royce Phantom. The Ultimate Luxury Sedan."),
            CleanedPage("doc.pdf", 5, "", "Rolls-Royce Spectre. All-Electric Super Coupé."),
            CleanedPage("doc.pdf", 11, "", "Rolls-Royce Phantom II. A Royal Masterpiece."),
        ]
        chunks = semantic_chunk_pages(pages, model=self.model)
        idx = build_vector_index(chunks, model=self.model, collection_name="test_collection")
        retriever = RAGRetriever(idx)

        in_scope = retriever.answer("Which Rolls-Royce is called A Royal Masterpiece?", mode="hybrid")
        self.assertFalse(in_scope.refused)
        self.assertIn("[page 11]", in_scope.answer)

        out_scope_entity = retriever.answer("What is the starting price of the Rolls-Royce Phantom in USD?", mode="hybrid")
        self.assertTrue(out_scope_entity.refused)

        out_scope_unrelated = retriever.answer("What is the placement record of the college?", mode="hybrid")
        self.assertTrue(out_scope_unrelated.refused)


if __name__ == "__main__":
    unittest.main()
