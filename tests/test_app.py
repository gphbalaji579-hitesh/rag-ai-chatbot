"""Run with python -m unittest discover -s tests -v."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
from rag.config import Settings
from rag.documents import chunk_pages, read_document, DocumentError
from rag.generation import generate
from rag.main import create_app
from rag.retrieval import retrieve

A = {"X-Workspace-ID": "a" * 64}
B = {"X-Workspace-ID": "b" * 64}


class AppTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.settings = Settings(Path(self.temp.name) / "test.db")
        self.client = TestClient(create_app(self.settings))

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def upload(self, name="notes.txt", text=b"Project Atlas uses SQLite for its persistent knowledge base. BM25 ranks passages using term frequency."):
        return self.client.post("/api/documents", headers=A, files={"file": (name, text)})

    def test_health_and_ui(self):
        self.assertEqual(self.client.get("/api/health").json()["generation"], "extractive")
        self.assertIn("Sourcewise", self.client.get("/").text)

    def test_required_workspace_id(self):
        self.assertEqual(self.client.get("/api/documents").status_code, 400)

    def test_ingest_retrieve_cite(self):
        response = self.upload()
        self.assertEqual(response.status_code, 201)
        doc = response.json()["document"]
        result = self.client.post("/api/chat", headers=A, json={"question":"What does Project Atlas use for its knowledge base?", "document_ids":[doc["id"]]}).json()
        self.assertIn("SQLite", result["answer"])
        self.assertIn("[1]", result["answer"])
        self.assertEqual(result["sources"][0]["name"], "notes.txt")

    def test_duplicate_is_not_reindexed(self):
        a = self.upload().json()
        b = self.upload().json()
        self.assertTrue(b["duplicate"])
        self.assertEqual(a["document"]["id"], b["document"]["id"])
        self.assertEqual(len(self.client.get("/api/documents", headers=A).json()), 1)

    def test_unrelated_question_abstains(self):
        self.upload()
        r = self.client.post("/api/chat", headers=A, json={"question":"Neptune butterfly volcano"}).json()
        self.assertEqual(r["mode"], "no-evidence")
        self.assertFalse(r["sources"])

    def test_isolation_and_deletion(self):
        doc = self.upload().json()["document"]
        self.assertEqual(self.client.get("/api/documents", headers=B).json(), [])
        r = self.client.post("/api/chat", headers=B, json={"question":"SQLite", "document_ids":[doc["id"]]}).json()
        self.assertFalse(r["sources"])
        url = "/api/documents/" + doc["id"]
        self.assertEqual(self.client.delete(url, headers=B).status_code, 404)
        self.assertEqual(self.client.delete(url, headers=A).status_code, 200)
        self.assertEqual(self.client.get("/api/documents", headers=A).json(), [])
        self.assertFalse(self.client.post("/api/chat",headers=A,json={"question":"SQLite"}).json()["sources"])

    def test_markdown_and_demo(self):
        self.assertEqual(self.upload("notes.md", b"# Research\nHybrid retrieval combines two approaches.").status_code, 201)
        self.assertEqual(self.client.post("/api/demo",headers=A).status_code,201)
        self.assertEqual(len(self.client.get("/api/documents",headers=A).json()),2)

    def test_invalid_uploads(self):
        for name, body in [("bad.exe",b"data"),("bad.pdf",b"not a pdf"),("empty.txt",b""),("bad.txt",b"\xff")]:
            with self.subTest(name=name):
                self.assertEqual(self.upload(name,body).status_code,400)

    def test_empty_selection_returns_no_evidence(self):
        self.upload()
        r=self.client.post("/api/chat",headers=A,json={"question":"SQLite","document_ids":[]}).json()
        self.assertEqual(r["mode"],"no-evidence")

    def test_persistence(self):
        self.upload()
        with TestClient(create_app(self.settings)) as reopened:
            self.assertEqual(len(reopened.get("/api/documents",headers=A).json()),1)


class PipelineTests(unittest.TestCase):
    def test_page_aware_overlap(self):
        chunks = chunk_pages([(1," ".join("word"+str(i) for i in range(185))),(2,"Second page.")])
        self.assertEqual(len(chunks),3)
        self.assertEqual(chunks[0]["text"].split()[-35:],chunks[1]["text"].split()[:35])
        self.assertEqual(chunks[2]["page"],2)

    def test_pdf_text_and_page_metadata(self):
        writer = PdfWriter()
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject("/Type"):NameObject("/Font"),
                                 NameObject("/Subtype"):NameObject("/Type1"),
                                 NameObject("/BaseFont"):NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"):writer._add_object(font)})})
        content = DecodedStreamObject()
        content.set_data(b"BT /F1 12 Tf 20 200 Td (Project Atlas uses SQLite.) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(content)
        output = io.BytesIO()
        writer.write(output)
        chunks = chunk_pages(read_document("atlas.pdf", output.getvalue()))
        self.assertEqual(chunks[0]["page"], 1)
        self.assertIn("SQLite", chunks[0]["text"])

    def test_blank_pdf_rejected(self):
        writer=PdfWriter()
        writer.add_blank_page(width=100,height=100)
        pdf=io.BytesIO();writer.write(pdf)
        with self.assertRaises(DocumentError):
            read_document("blank.pdf",pdf.getvalue())

    def test_bm25_ranking(self):
        chunks=[{"id":1,"document_id":"a","page":1,"ordinal":1,"text":"Solar panels generate electricity."},
                {"id":2,"document_id":"b","page":1,"ordinal":1,"text":"SQLite stores documents in a database."}]
        self.assertEqual(retrieve("SQLite database",chunks)[0]["id"],2)

    @patch("rag.generation.httpx.Client")
    def test_llm_generation_and_invalid_citation_fallback(self,mock_client):
        settings=Settings(Path("unused"),"http://example.test/v1","test-model","fake-key")
        sources=[{"name":"notes.txt","page":None,"ordinal":1,"text":"SQLite stores documents."}]
        client=mock_client.return_value.__enter__.return_value
        response=MagicMock();client.post.return_value=response
        response.json.return_value={"choices":[{"message":{"content":"SQLite stores documents. [1]"}}]}
        answer,mode,_=generate("SQLite",sources,settings)
        self.assertEqual(mode,"llm")
        self.assertIn("[1]",answer)
        self.assertEqual(client.post.call_args.kwargs["headers"]["Authorization"],"Bearer fake-key")
        response.json.return_value={"choices":[{"message":{"content":"Invalid citation [99]"}}]}
        answer,mode,warning=generate("SQLite",sources,settings)
        self.assertEqual(mode,"extractive")
        self.assertIsNotNone(warning)
        self.assertIn("[1]",answer)


if __name__ == "__main__":
    unittest.main()
