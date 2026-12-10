"""Document chunking, embedding, and FAISS vector store indexing/retrieval."""

from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import faiss
import numpy as np
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

torch.set_num_threads(2)

from src.config import MODELS, PATHS, RAG_CFG, ensure_directories
from src.doc_fetcher import clean_extracted_text, extract_pdf_pages


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    source_document: str
    source_section: str
    source_url: str
    similarity: float
    rerank_score: Optional[float] = None


class KnowledgeBase:
    """Manages persistent FAISS IndexFlatIP vector store and lightweight CPU embeddings."""

    def __init__(
        self,
        vector_db_dir: Path = PATHS.vector_db_dir,
        collection_name: str = RAG_CFG.collection_name,
        embedding_model_name: str = MODELS.embedding_model,
    ) -> None:
        ensure_directories()
        self.vector_db_dir = Path(vector_db_dir)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.index_path = self.vector_db_dir / f"{collection_name}.faiss"
        self.store_path = self.vector_db_dir / f"{collection_name}_records.json"
        self.embedding_model_name = embedding_model_name
        self._embedder: Optional[SentenceTransformer] = None

        self.records: list[dict] = []
        self.id_to_pos: dict[str, int] = {}
        self.index: Optional[faiss.IndexFlatIP] = None
        self._load_store()

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name, device="cpu")
        return self._embedder

    def _load_store(self) -> None:
        if self.index_path.exists() and self.store_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.records = json.loads(self.store_path.read_text(encoding="utf-8"))
            self.id_to_pos = {rec["chunk_id"]: idx for idx, rec in enumerate(self.records)}
        else:
            self.index = None
            self.records = []
            self.id_to_pos = {}

    def _save_store(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        self.store_path.write_text(json.dumps(self.records, ensure_ascii=False), encoding="utf-8")

    def embed_texts(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        embeddings = self.embedder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def count(self) -> int:
        return len(self.records)

    def reset_collection(self) -> None:
        self.index = None
        self.records = []
        self.id_to_pos = {}
        if self.index_path.exists():
            self.index_path.unlink()
        if self.store_path.exists():
            self.store_path.unlink()

    def _upsert_records(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: list[dict],
        embeddings: np.ndarray,
    ) -> None:
        """Append new chunks or rebuild cleanly if existing IDs are updated."""
        dim = int(embeddings.shape[1])
        has_updates = any(cid in self.id_to_pos for cid in ids)

        if has_updates and self.records:
            # Reconstruct existing vectors for non-overwritten IDs to keep index clean
            new_id_set = set(ids)
            kept_records: list[dict] = []
            kept_vecs: list[np.ndarray] = []
            if self.index is not None and self.index.ntotal == len(self.records):
                all_vecs = self.index.reconstruct_n(0, self.index.ntotal)
                for idx, rec in enumerate(self.records):
                    if rec["chunk_id"] not in new_id_set:
                        kept_records.append(rec)
                        kept_vecs.append(all_vecs[idx])

            self.index = faiss.IndexFlatIP(dim)
            self.records = kept_records
            if kept_vecs:
                self.index.add(np.vstack(kept_vecs).astype(np.float32))
            self.id_to_pos = {rec["chunk_id"]: idx for idx, rec in enumerate(self.records)}

        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)

        start_pos = len(self.records)
        self.index.add(embeddings)
        for offset, (cid, text, meta) in enumerate(zip(ids, texts, metadatas)):
            rec = {
                "chunk_id": cid,
                "text": text,
                "source_document": meta.get("source_document", "Unknown"),
                "source_section": meta.get("source_section", "Unknown"),
                "source_url": meta.get("source_url", ""),
                "doc_id": meta.get("doc_id", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "page_number": meta.get("page_number", 0),
            }
            self.records.append(rec)
            self.id_to_pos[cid] = start_pos + offset

    def ingest_clean_official_docs(self, reset: bool = False) -> dict:
        """Chunk and index all cleaned official doc .txt files in data/clean_docs/."""
        if reset:
            self.reset_collection()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=RAG_CFG.chunk_size,
            chunk_overlap=RAG_CFG.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        meta_files = sorted(PATHS.clean_docs_dir.glob("*.meta.json"))
        total_docs = 0
        total_chunks = 0

        for meta_file in meta_files:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("status") != "ok":
                continue

            txt_path = Path(meta["file_path"])
            if not txt_path.exists():
                continue

            text = txt_path.read_text(encoding="utf-8")
            chunks = [c.strip() for c in splitter.split_text(text) if len(c.strip()) >= RAG_CFG.min_chunk_chars]
            if not chunks:
                continue

            ids = [f"{meta['doc_id']}_chunk_{i:04d}" for i in range(len(chunks))]
            metadatas = [
                {
                    "doc_id": meta["doc_id"],
                    "source_document": meta["source_document"],
                    "source_section": meta["source_section"],
                    "source_url": meta["source_url"],
                    "chunk_index": i,
                    "page_number": 0,
                }
                for i in range(len(chunks))
            ]
            embeddings = self.embed_texts(chunks, batch_size=16)
            self._upsert_records(ids, chunks, metadatas, embeddings)
            total_docs += 1
            total_chunks += len(chunks)
            gc.collect()

        self._save_store()
        return {"documents_indexed": total_docs, "chunks_indexed": total_chunks, "collection_total": self.count()}

    def ingest_pdf_file(
        self,
        pdf_path: Path,
        source_document: Optional[str] = None,
        source_url: str = "local_pdf",
    ) -> int:
        """Extract, clean, chunk, and index a local PDF using PyMuPDF."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=RAG_CFG.chunk_size,
            chunk_overlap=RAG_CFG.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        doc_label = source_document or pdf_path.stem
        doc_id = pdf_path.stem.lower().replace(" ", "_")
        pages = extract_pdf_pages(pdf_path)

        all_chunks: list[str] = []
        all_ids: list[str] = []
        all_metas: list[dict] = []

        for page in pages:
            page_chunks = [
                c.strip()
                for c in splitter.split_text(page["text"])
                if len(c.strip()) >= RAG_CFG.min_chunk_chars
            ]
            for idx, chunk_text in enumerate(page_chunks):
                all_ids.append(f"{doc_id}_p{page['page_number']}_{idx:03d}")
                all_chunks.append(chunk_text)
                all_metas.append({
                    "doc_id": doc_id,
                    "source_document": doc_label,
                    "source_section": f"Page {page['page_number']}",
                    "source_url": source_url,
                    "chunk_index": len(all_chunks) - 1,
                    "page_number": page["page_number"],
                })

        if not all_chunks:
            return 0

        embeddings = self.embed_texts(all_chunks, batch_size=16)
        self._upsert_records(all_ids, all_chunks, all_metas, embeddings)
        self._save_store()
        return len(all_chunks)

    def ingest_text_file(
        self,
        txt_path: Path,
        source_document: Optional[str] = None,
        source_section: str = "Document",
        source_url: str = "local_txt",
    ) -> int:
        """Clean, chunk, and index a local TXT file."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=RAG_CFG.chunk_size,
            chunk_overlap=RAG_CFG.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        raw = txt_path.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_extracted_text(raw)
        chunks = [c.strip() for c in splitter.split_text(cleaned) if len(c.strip()) >= RAG_CFG.min_chunk_chars]
        if not chunks:
            return 0

        doc_label = source_document or txt_path.stem
        doc_id = txt_path.stem.lower().replace(" ", "_")
        ids = [f"{doc_id}_chunk_{i:04d}" for i in range(len(chunks))]
        metas = [
            {
                "doc_id": doc_id,
                "source_document": doc_label,
                "source_section": source_section,
                "source_url": source_url,
                "chunk_index": i,
                "page_number": 0,
            }
            for i in range(len(chunks))
        ]
        embeddings = self.embed_texts(chunks, batch_size=16)
        self._upsert_records(ids, chunks, metas, embeddings)
        self._save_store()
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Perform exact dense cosine retrieval via FAISS IndexFlatIP on normalized vectors."""
        if self.count() == 0 or self.index is None:
            return []

        k = min(top_k, self.count())
        q_emb = self.embed_texts([query], batch_size=1)
        scores, indices = self.index.search(q_emb, k)

        chunks: list[RetrievedChunk] = []
        for sim, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.records):
                continue
            rec = self.records[int(idx)]
            chunks.append(
                RetrievedChunk(
                    chunk_id=rec["chunk_id"],
                    text=rec["text"],
                    source_document=rec["source_document"],
                    source_section=rec["source_section"],
                    source_url=rec["source_url"],
                    similarity=max(0.0, min(1.0, float(sim))),
                )
            )
        return chunks
