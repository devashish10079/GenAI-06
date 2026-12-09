import os
from pathlib import Path
import sys

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from rag_app import DEFAULT_PDF_SOURCE, build_vectorstore, get_api_key


def ask(store, question: str, k: int = 3) -> str:
    """Retrieve the top-k matching chunks from the vector store."""
    results = store.similarity_search(question, k=k)
    return "\n\n".join(r.page_content for r in results)


if __name__ == "__main__":
    source_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PDF_SOURCE
    api_key = get_api_key()
    embed_model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    embeddings = GoogleGenerativeAIEmbeddings(model=embed_model, api_key=api_key)

    store = build_vectorstore(source_path, embeddings)
    print(f"Vector store ready with {store._collection.count()} chunks.")

    question = input("Ask a question: ").strip()
    if not question:
        print("No question provided.")
    else:
        context = ask(store, question)
        print("\nRetrieved context:")
        print(context)