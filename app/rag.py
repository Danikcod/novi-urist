from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from app.config import settings


@dataclass
class SourceChunk:
    content: str
    source: str
    metadata: dict


class StrictRAG:
    def __init__(self, data_dir: str | None = None, vector_db_dir: str | None = None):
        self.data_dir = data_dir or settings.data_dir
        self.vector_db_dir = vector_db_dir or settings.vector_db_dir
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
        self.vector_store = None

    def _load_documents(self) -> list:
        docs = []
        if not os.path.exists(self.data_dir):
            return docs

        for file_name in os.listdir(self.data_dir):
            if not file_name.endswith((".txt", ".md")):
                continue
            path = os.path.join(self.data_dir, file_name)
            loader = TextLoader(path, encoding="utf-8")
            docs.extend(loader.load())
        return docs

    def build_index(self) -> None:
        documents = self._load_documents()
        if not documents:
            self.vector_store = None
            return

        chunks = self.text_splitter.split_documents(documents)
        self.vector_store = Chroma.from_documents(
            chunks,
            self.embeddings,
            persist_directory=self.vector_db_dir,
        )

    def query(self, question: str) -> List[SourceChunk]:
        if self.vector_store is None:
            return []

        results = self.vector_store.similarity_search_with_score(question, k=5)
        relevant = []
        for doc, score in results:
            if score <= (1 - settings.similarity_threshold):
                relevant.append(
                    SourceChunk(
                        content=doc.page_content,
                        source=doc.metadata.get("source", "unknown"),
                        metadata=doc.metadata,
                    )
                )
        return relevant

    def answer(self, question: str) -> str:
        chunks = self.query(question)
        if not chunks:
            return (
                "Я не могу дать точный ответ на основе доступной базы НПА. "
                "Пожалуйста, предоставьте соответствующие нормативные акты или уточните вопрос.\n\n"
                "Дисклеймер: я не юрист и отвечаю только на основе загруженных источников."
            )

        sources = "\n\n".join(
            f"Источник: {chunk.source}\n{chunk.content}"
            for chunk in chunks
        )
        return (
            f"На основе доступных НПА:\n\n{sources}\n\n"
            f"Дисклеймер: я не юрист и даю ответ только на основе загруженных источников."
        )

