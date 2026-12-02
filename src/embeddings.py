
from pathlib import Path
import json

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = BASE_DIR / "vector_store" / "chunks.json"
INDEX_FILE = BASE_DIR / "vector_store" / "faiss.index"
METADATA_FILE = BASE_DIR / "vector_store" / "metadata.json"


# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings():

    # 1. Load chunks
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    texts = [chunk["text"] for chunk in chunks]

    print("Total chunks:", len(texts))

    # 2. Generate embeddings
    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    # 3. Convert into NumPy array
    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    print("Embedding shape:", embeddings.shape)

    # 4. Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # 5. Save FAISS index
    faiss.write_index(index, str(INDEX_FILE))

    # 6. Save chunk metadata
    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEmbeddings generated successfully!")
    print("Total vectors:", index.ntotal)
    print("Vector dimensions:", dimension)
    print("FAISS index saved:", INDEX_FILE)
    print("Metadata saved:", METADATA_FILE)


if __name__ == "__main__":
    generate_embeddings()
