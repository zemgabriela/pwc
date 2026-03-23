from rag import load_chroma_collection
from openai import OpenAI
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent

# -----------------------------
# Product Documentation Retriever Class
# -----------------------------
class ProductDocumentationRetriever:
    def __init__(self, collection_name: str, similarity_threshold: float = 0.6, top_k: int = 5):
        self.collection_name = collection_name
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        persist_dir = PROJECT_ROOT / "persist"
        self.collection = load_chroma_collection(name=collection_name, directory=str(persist_dir))

    def get_docs(self, query: str) -> list:
        """
        Retrieve documents using Chroma's similarity_search_with_score and filter by similarity threshold.
        """
        docs_with_scores = self.collection.similarity_search_with_score(query, k=self.top_k)
        relevant_docs = []
        for doc, distance in docs_with_scores:
            similarity = 1 - distance
            if similarity >= self.similarity_threshold:
                relevant_docs.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": similarity
                })
        return relevant_docs