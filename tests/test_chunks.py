import unittest

from lawrag import chunks, config


class ChunkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {doc["id"]: chunks.split(doc) for doc in config.sources()}

    def test_every_document_has_chunks(self):
        self.assertEqual(len(self.docs), 10)
        for name, found in self.docs.items():
            self.assertGreater(len(found), 10, name)

    def test_chunks_fit_the_embedding_model(self):
        for found in self.docs.values():
            for chunk in found:
                self.assertLessEqual(len(chunk.text), chunks.MAX_CHARS + 2 * chunks.TINY)
                self.assertGreaterEqual(len(chunk.text), chunks.TINY)

    def test_pages_only_go_forward(self):
        for found in self.docs.values():
            pages = [block["page"] for chunk in found for block in chunk.blocks]
            self.assertEqual(pages, sorted(pages))

    def test_words_are_not_glued_or_split(self):
        text = " ".join(chunk.text for chunk in self.docs["johns-hopkins-virtuoso-license"])
        self.assertIn("in any part", text)
        opinion = " ".join(chunk.text for chunk in self.docs["great-lakes-v-raiders-retreat"])
        self.assertNotIn("\ufffe", opinion)
        self.assertIn("presumptively enforceable", opinion)

    def test_line_break_hyphens(self):
        self.assertEqual(chunks.join_hyphens("presump\ufffe\r\ntive"), "presumptive")
        self.assertEqual(chunks.join_hyphens("choice-of\ufffelaw"), "choice-of-law")

    def test_lines_become_paragraphs(self):
        lines = ["9.7 Notice. The parties agree that every", "notice is in writing.", "9.8 Waiver. None."]
        self.assertEqual(chunks.paragraphs(lines), [
            "9.7 Notice. The parties agree that every notice is in writing.", "9.8 Waiver. None."])
