
from pathlib import Path
import json

from pypdf import PdfReader


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "vector_store"

OUTPUT_DIR.mkdir(exist_ok=True)


def load_pdfs():

    documents = []

    # Find all PDF files
    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data folder.")
        return documents

    for pdf_path in pdf_files:

        print(f"\nLoading: {pdf_path.name}")

        reader = PdfReader(pdf_path)

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text()

            if text and text.strip():

                documents.append({
                    "text": text,
                    "source": pdf_path.name,
                    "page": page_number
                })

    return documents


def chunk_documents(documents, chunk_size=800, overlap=120):

    chunks = []

    for document in documents:

        text = document["text"]

        start = 0

        while start < len(text):

            end = start + chunk_size

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "source": document["source"],
                    "page": document["page"]
                })

            start += chunk_size - overlap

    return chunks


def main():

    # Step 1: Load PDFs
    documents = load_pdfs()

    print("\nTotal pages loaded:", len(documents))

    # Step 2: Create chunks
    chunks = chunk_documents(documents)

    print("Total chunks created:", len(chunks))

    # Step 3: Save chunks
    output_file = OUTPUT_DIR / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nChunks saved successfully!")
    print("Output:", output_file)


if __name__ == "__main__":
    main()
