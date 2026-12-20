"""Regression tests for evidence filtering, contextual follow-ups and hybrid retrieval."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
import httpx

from fastapi.testclient import TestClient
from rag.config import Settings
from rag.conversation import resolve_question
from rag.embeddings import EmbeddingIndex, encode
from rag.generation import ABSTAIN, generate
from rag.main import create_app
from rag.retrieval import retrieve
from rag.store import Store

A = {"X-Workspace-ID": "a" * 64}
B = {"X-Workspace-ID": "b" * 64}


def chunk(i, text):
    return {"id": i, "document_id": str(i), "name":f"doc{i}.txt", "page":1, "ordinal":1, "text": text}


class RetrievalRegressions(unittest.TestCase):
    def test_data_privacy_rejects_unrelated_data_and_privacy(self):
        chunks = [chunk(1, "The data encryption standard DES encrypts messages."),
                  chunk(2, "Safety and privacy: retrieved documents are untrusted input.")]
        self.assertEqual(retrieve("What is data privacy?", chunks), [])

    def test_data_privacy_returns_definition_not_partial_matches(self):
        chunks = [chunk(1, "The data encryption standard DES encrypts messages."),
                  chunk(2, "Privacy matters to users."),
                  chunk(3, "Data privacy is the responsible collection, use, and protection of personal information.")]
        selected = retrieve("What is data privacy?", chunks)
        self.assertEqual([s["id"] for s in selected], [3])
        answer, mode, _ = generate("What is data privacy?", selected, Settings(Path("unused")))
        self.assertEqual(mode, "extractive")
        self.assertIn("personal information", answer)
        self.assertNotIn("DES", answer)

    def test_weak_definition_abstains(self):
        source = chunk(1, "Data privacy is important. Data privacy was discussed.")
        answer, mode, _ = generate("What is data privacy?", [source], Settings(Path("unused")))
        self.assertEqual(answer, ABSTAIN)
        self.assertEqual(mode, "no-evidence")

    def test_hybrid_can_find_synonymous_passage(self):
        chunks = [chunk(1, "Confidential information is kept secure."),
                  chunk(2, "A pizza is baked in an oven.")]
        result = retrieve("Data privacy", chunks, similarities=[.84,.17])
        self.assertEqual([s["id"] for s in result], [1])

    def test_hybrid_rejects_weak_dense_match(self):
        self.assertEqual(retrieve("Data privacy", [chunk(1,"A pizza is baked.")], similarities=[.29]), [])

    def test_followup_inherits_topic_but_new_question_does_not(self):
        query, model_question, topic, followed = resolve_question("What are its benefits?", "What is data privacy?")
        self.assertTrue(followed)
        self.assertIn("data privacy", query)
        self.assertIn("Current question", model_question)
        self.assertEqual(topic, "What is data privacy?")
        self.assertFalse(resolve_question("What does Project Atlas use for its knowledge base?", topic)[3])
        self.assertFalse(resolve_question("What is SQLite?", topic)[3])


class UpgradeAPI(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "notes.db"
        self.client = TestClient(create_app(Settings(self.path)))

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def upload(self, text, headers=A):
        return self.client.post("/api/documents", headers=headers, files={"file":("notes.txt", text.encode())})

    def test_screenshot_regression_via_api(self):
        self.upload("The data encryption standard DES uses encryption. Safety and privacy: documents are untrusted.")
        result = self.client.post("/api/chat",headers=A,json={"question":"what is data privacy"}).json()
        self.assertEqual(result["mode"],"no-evidence")
        self.assertEqual(result["sources"],[])

    def test_followup_via_api(self):
        self.upload("Data privacy is the responsible protection of personal information. Data privacy benefits include trust and reduced misuse.")
        result = self.client.post("/api/chat",headers=A,json={"question":"What is data privacy?"}).json()
        follow = self.client.post("/api/chat",headers=A,json={"question":"What are its benefits?","previous_topic":result["topic"]}).json()
        self.assertTrue(follow["followup"])
        self.assertIn("trust",follow["answer"])
        self.assertIn("[1]",follow["answer"])

    @patch("rag.embeddings.encode", side_effect=httpx.ConnectError("offline"))
    def test_embedding_service_failure_falls_back(self, _):
        self.upload("Data privacy is the protection of personal information.")
        settings = Settings(self.path, embedding_model="test", embedding_backend="ollama")
        with TestClient(create_app(settings)) as c:
            result = c.post("/api/chat",headers=A,json={"question":"What is data privacy?"}).json()
            self.assertEqual(result["retrieval"],"bm25")
            self.assertIn("personal information",result["answer"])
            self.assertIn("Semantic model unavailable",result["warning"])

    def test_embedding_cache_persists_and_is_deleted(self):
        self.upload("Data privacy is the protection of personal information.")
        self.upload("Private workspace B only.",headers=B)
        store=Store(self.path)
        settings=Settings(self.path,embedding_model="demo",embedding_backend="ollama")
        index=EmbeddingIndex(store,settings)
        chunks=store.chunks(A["X-Workspace-ID"])
        with patch("rag.embeddings.encode",side_effect=lambda texts, settings,query=False: [[1.0,0.0] for _ in texts]) as enc:
            self.assertEqual(index.similarities(A["X-Workspace-ID"],"data privacy",chunks),[1.0])
            self.assertEqual(enc.call_count,2)
            reopened=EmbeddingIndex(Store(self.path),settings)
            self.assertEqual(reopened.similarities(A["X-Workspace-ID"],"another question",chunks),[1.0])
            self.assertEqual(enc.call_count,3)  # only query re-encoded
        self.assertFalse(store.get_embeddings(B["X-Workspace-ID"],index.key))
        self.assertTrue(store.delete(A["X-Workspace-ID"],chunks[0]["document_id"]))
        self.assertFalse(store.get_embeddings(A["X-Workspace-ID"],index.key))

    @patch("rag.embeddings.httpx.Client")
    def test_ollama_wire_format_and_normalization(self,mock_client):
        settings=Settings(self.path,embedding_backend="ollama",embedding_model="nomic-embed-text")
        client=mock_client.return_value.__enter__.return_value
        client.post.return_value.json.return_value={"embeddings":[[3,4]]}
        self.assertEqual(encode(["privacy"],settings,query=True),[[.6,.8]])
        args=client.post.call_args
        self.assertTrue(args.args[0].endswith("/api/embed"))
        self.assertEqual(args.kwargs["json"]["input"],["search_query: privacy"])
        encode(["a paragraph"],settings)
        self.assertEqual(client.post.call_args.kwargs["json"]["input"],["search_document: a paragraph"])

    @patch("rag.embeddings.get_encoder")
    def test_sentence_transformer_backend(self, mocked):
        settings=Settings(self.path,embedding_model="test-model")
        mocked.return_value.encode.return_value.tolist.return_value=[[6,8]]
        self.assertEqual(encode(["privacy"],settings),[[.6,.8]])
        mocked.assert_called_once_with("test-model")


class GenerationRegressions(unittest.TestCase):
    @patch("rag.generation.httpx.Client")
    def test_model_can_abstain_without_forced_extractive_answer(self, mocked):
        client=mocked.return_value.__enter__.return_value
        client.post.return_value.json.return_value={"choices":[{"message":{"content":"INSUFFICIENT_EVIDENCE"}}]}
        answer,mode,_=generate("What is privacy?",[chunk(1,"Privacy is important.")],
                               Settings(Path("unused"),"http://127.0.0.1:11434/v1","test"))
        self.assertEqual(answer,ABSTAIN)
        self.assertEqual(mode,"no-evidence")

    @patch("rag.generation.httpx.Client")
    def test_uncited_paragraph_rejected(self,mocked):
        client=mocked.return_value.__enter__.return_value
        client.post.return_value.json.return_value={"choices":[{"message":{"content":"Wrong uncited claim.\n\nAnother claim. [1]"}}]}
        answer,mode,warning=generate("What is data privacy?",[chunk(1,"Data privacy is protection of personal information.")],
                               Settings(Path("unused"),"http://127.0.0.1:11434/v1","test"))
        self.assertEqual(mode,"extractive")
        self.assertNotIn("Wrong uncited claim",answer)
        self.assertTrue(warning)


if __name__ == "__main__":
    unittest.main()
