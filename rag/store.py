"""SQLite document index with workspace isolation and atomic ingestion."""
import hashlib
import struct
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from .documents import chunk_pages, read_document, DocumentError

MAX_DOCUMENTS = 25
MAX_WORKSPACE_CHUNKS = 3000


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, workspace TEXT NOT NULL, name TEXT NOT NULL,
                    digest TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(workspace, digest)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id)
                         ON DELETE CASCADE, ordinal INTEGER NOT NULL, page INTEGER, text TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    model_key TEXT NOT NULL, vector BLOB NOT NULL,
                    PRIMARY KEY(chunk_id, model_key)
                );
                CREATE INDEX IF NOT EXISTS workspace_idx ON documents(workspace);
                CREATE INDEX IF NOT EXISTS document_idx ON chunks(document_id);
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def list_documents(self, workspace):
        with self.connect() as db:
            rows = db.execute("""
                SELECT d.id,d.name,d.created_at,COUNT(c.id) AS chunk_count
                FROM documents d JOIN chunks c ON c.document_id=d.id
                WHERE d.workspace=? GROUP BY d.id ORDER BY d.created_at DESC,d.id
            """, (workspace,)).fetchall()
        return [dict(row) for row in rows]

    def ingest(self, workspace, name, data):
        name = name.replace("\\", "/").split("/")[-1][:200]
        digest = hashlib.sha256(data).hexdigest()
        with self.connect() as db:
            prior = db.execute("SELECT id FROM documents WHERE workspace=? AND digest=?",
                               (workspace, digest)).fetchone()
        if prior:
            return next(d for d in self.list_documents(workspace) if d["id"] == prior["id"]), True
        chunks = chunk_pages(read_document(name, data))
        doc_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT id FROM documents WHERE workspace=? AND digest=?",
                               (workspace, digest)).fetchone()
            if prior:
                doc_id = prior["id"]
                duplicate = True
            else:
                count = db.execute("SELECT COUNT(*) FROM documents WHERE workspace=?", (workspace,)).fetchone()[0]
                n = db.execute("""SELECT COUNT(*) FROM chunks c JOIN documents d ON d.id=c.document_id
                                   WHERE d.workspace=?""", (workspace,)).fetchone()[0]
                if count >= MAX_DOCUMENTS or n + len(chunks) > MAX_WORKSPACE_CHUNKS:
                    raise DocumentError("Workspace is full. Delete some documents before uploading more.")
                db.execute("INSERT INTO documents(id,workspace,name,digest) VALUES(?,?,?,?)",
                           (doc_id, workspace, name, digest))
                db.executemany("INSERT INTO chunks(document_id,ordinal,page,text) VALUES(?,?,?,?)",
                               [(doc_id, c["ordinal"], c["page"], c["text"]) for c in chunks])
                duplicate = False
        return next(d for d in self.list_documents(workspace) if d["id"] == doc_id), duplicate

    def delete(self, workspace, doc_id):
        with self.connect() as db:
            return db.execute("DELETE FROM documents WHERE workspace=? AND id=?", (workspace, doc_id)).rowcount > 0

    def chunks(self, workspace, document_ids=None):
        query = """SELECT c.id,c.ordinal,c.page,c.text,d.id AS document_id,d.name
                   FROM chunks c JOIN documents d ON d.id=c.document_id WHERE d.workspace=?"""
        params = [workspace]
        if document_ids is not None:
            if not document_ids:
                return []
            query += " AND d.id IN (" + ",".join("?" for _ in document_ids) + ")"
            params.extend(document_ids)
        with self.connect() as db:
            return [dict(row) for row in db.execute(query + " ORDER BY c.id", params)]

    def get_embeddings(self, workspace, model_key):
        with self.connect() as db:
            rows = db.execute("""SELECT e.chunk_id,e.vector,c.document_id FROM embeddings e
                JOIN chunks c ON c.id=e.chunk_id JOIN documents d ON d.id=c.document_id
                WHERE d.workspace=? AND e.model_key=?""", (workspace, model_key))
            vectors = {}
            for row in rows:
                data = row["vector"]
                if data and len(data) % 4 == 0 and len(data) <= 8192 * 4:
                    vectors[row["chunk_id"]] = (row["document_id"], list(struct.unpack("<" + "f" * (len(data)//4), data)))
            return vectors

    def save_embeddings(self, workspace, model_key, pairs):
        with self.connect() as db:
            for chunk, vector in pairs:
                # Guard against deletion/reuse of a chunk row while embedding was in flight.
                db.execute("""INSERT OR REPLACE INTO embeddings(chunk_id,model_key,vector)
                    SELECT c.id,?,? FROM chunks c JOIN documents d ON d.id=c.document_id
                    WHERE c.id=? AND c.document_id=? AND d.workspace=?""",
                    (model_key, struct.pack("<" + "f"*len(vector), *vector),
                     chunk["id"], chunk["document_id"], workspace))
