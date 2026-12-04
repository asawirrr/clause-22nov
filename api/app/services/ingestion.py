from pathlib import Path

import pypdf
from langchain_core.documents import Document
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.models import Distance, SparseVectorParams, VectorParams

from app.core.config import get_embeddings, get_qdrant_client, get_settings
from app.rag.cleaning import remove_internal


def load(path: Path) -> list[Document]:
    """One Document per PDF page (same metadata keys PyPDFLoader produced)."""
    reader = pypdf.PdfReader(path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": str(path), "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]


def ingest(path: str | None = None) -> int:
    settings = get_settings()

    # 1. Load
    file = Path(path or settings.data_path)
    documents = load(file)

    # Clean: drop staff-only sections before anything is indexed
    for doc in documents:
        doc.page_content = remove_internal(doc.page_content)

    # 2. Chunk
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    if not chunks:
        raise ValueError(f"No text found in {file}")

    # 3. Embed: check the model works before the old collection is deleted
    embed = get_embeddings(settings)

    actual_dim = len(embed.embed_query("dimension check"))
    if actual_dim != settings.embed_dim:
        raise ValueError(
            f"CLAUSE_EMBED_DIM is {settings.embed_dim}, "
            f"but {settings.embed_model} returns {actual_dim} dimensions"
        )

    # 4. Store
    client = get_qdrant_client(settings)

    try:
        if client.collection_exists(settings.collection_name):
            client.delete_collection(settings.collection_name)

        client.create_collection(
            collection_name=settings.collection_name,
            vectors_config={
                "dense": VectorParams(size=settings.embed_dim, distance=Distance.COSINE)
            },
            sparse_vectors_config={"sparse": SparseVectorParams()},
        )

        vector_store = QdrantVectorStore(
            client=client,
            collection_name=settings.collection_name,
            embedding=embed,
            sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name="dense",
            sparse_vector_name="sparse",
        )
        vector_store.add_documents(chunks)
    finally:
        client.close()

    return len(chunks)


if __name__ == "__main__":
    print(ingest(), "chunks indexed")

# cd api
# uv run python -m app.services.ingestion
