"""Public deployment guard regressions: read-only samples, limits, no private data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from rag.config import Settings
from rag.main import create_app
from rag.store import Store


class PublicDemoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.private_path = Path(self.temp.name) / "private.db"
        private = Store(self.private_path)
        private.ingest("0"*64, "private.txt", b"Confidential Project Cedar has a secret codename.")
        self.app = create_app(Settings(self.private_path, llm_base_url="https://example.test/v1",
                                      llm_model="never-contact", embedding_model="never-contact",
                                      public_demo=True))
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self.app.state.demo_directory.cleanup()
        self.temp.cleanup()

    def test_public_health_and_sample_documents(self):
        health = self.client.get("/api/health").json()
        self.assertTrue(health["public_demo"])
        self.assertEqual(health["generation"], "extractive")
        self.assertEqual(health["retrieval"], "bm25")
        docs = self.client.get("/api/documents").json()
        self.assertEqual({d["name"] for d in docs},
                         {"rag-field-guide.md","data-privacy-guide.md","machine-learning-guide.md"})

    @patch("rag.generation.httpx.Client", side_effect=AssertionError("No public provider calls"))
    @patch("rag.embeddings.encode", side_effect=AssertionError("No public provider calls"))
    def test_public_answers_and_citations(self, *_):
        response = self.client.post("/api/chat", json={"question":"What is data privacy?"})
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["mode"],"extractive")
        self.assertIn("personal information",result["answer"])
        self.assertIn("[1]",result["answer"])
        self.assertEqual(result["sources"][0]["name"],"data-privacy-guide.md")
        for question in ("What is hybrid retrieval?", "What is supervised learning?"):
            self.assertEqual(self.client.post("/api/chat",json={"question":question}).json()["mode"],"extractive")

    def test_mixed_multifacet_question(self):
        result = self.client.post("/api/chat", json={
            "question": "Define data privacy and explain its benefits, data minimization and purpose limitation."
        }).json()
        self.assertEqual(result["mode"], "extractive")
        self.assertIsNone(result["warning"])
        for expected in ("responsible collection", "greater user trust", "collecting only", "purpose communicated"):
            self.assertIn(expected, result["answer"])
        self.assertTrue(all(s["name"] == "data-privacy-guide.md" for s in result["sources"]))

    def test_private_database_never_exposed(self):
        for headers in ({}, {"X-Workspace-ID":"0"*64}, {"X-Workspace-ID":"c"*64}):
            docs = self.client.get("/api/documents", headers=headers).json()
            self.assertNotIn("private.txt", [d["name"] for d in docs])
        result = self.client.post("/api/chat",json={"question":"Confidential Project Cedar"}).json()
        self.assertEqual(result["mode"],"no-evidence")
        self.assertFalse(result["sources"])

    def test_write_operations_blocked(self):
        self.assertEqual(self.client.post("/api/documents",files={"file":("x.txt",b"data")}).status_code,403)
        doc=self.client.get("/api/documents").json()[0]["id"]
        self.assertEqual(self.client.delete("/api/documents/"+doc).status_code,403)
        self.assertEqual(self.client.post("/api/demo").status_code,403)
        self.assertEqual(len(self.client.get("/api/documents").json()),3)

    def test_limits_content_type_and_length(self):
        self.assertEqual(self.client.post("/api/chat",content="data").status_code,415)
        self.assertEqual(self.client.post("/api/chat",json={"question":"q"*9000}).status_code,413)

    def test_rate_limit(self):
        for _ in range(12):
            self.assertEqual(self.client.post("/api/chat",json={"question":"What is data privacy?"}).status_code,200)
        result=self.client.post("/api/chat",json={"question":"What is data privacy?"},headers={"X-Forwarded-For":"192.0.2.1"})
        self.assertEqual(result.status_code,429)
        self.assertIn("Retry-After",result.headers)

    def test_headers_and_ui(self):
        r=self.client.get("/")
        self.assertEqual(r.status_code,200)
        self.assertIn("Public demo",r.text)
        self.assertIn("default-src 'self'",r.headers["content-security-policy"])
        self.assertEqual(self.client.get("/openapi.json").status_code,404)
        self.assertEqual(self.client.get("/docs").status_code,404)
        self.assertEqual(self.client.get("/api/documents").headers["cache-control"],"no-store")


if __name__ == "__main__":
    unittest.main()
