
from pathlib import Path
import json

import faiss
from sentence_transformers import SentenceTransformer


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INDEX_FILE = BASE_DIR / "vector_store" / "faiss.index"
METADATA_FILE = BASE_DIR / "vector_store" / "metadata.json"


# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# Load FAISS index
index = faiss.read_index(str(INDEX_FILE))


# Load metadata
with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)


def search_documents(query: str, top_k: int = 3):

    # Step 1: Convert query into embedding
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    # Step 2: Convert into float32
    query_embedding = query_embedding.astype("float32")

    # Step 3: Search FAISS
    scores, indices = index.search(query_embedding, top_k)

    results = []

    # Step 4: Collect relevant chunks
    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "text": metadata[idx]["text"],
            "source": metadata[idx]["source"],
            "page": metadata[idx]["page"],
            "similarity_score": round(float(score), 4)
        })

    return results


# Test retrieval
if __name__ == "__main__":

    question = input("\nEnter your question: ")

    results = search_documents(question)

    print("\nRetrieved Documents:")

    for i, result in enumerate(results, start=1):

        print(f"\n--- Result {i} ---")
        print("Source:", result["source"])
        print("Page:", result["page"])
        print("Similarity:", result["similarity_score"])
        print("Text:", result["text"])
