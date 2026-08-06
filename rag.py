import os
from anthropic import Anthropic
from chunking import load_and_chunk_directory
from embeddings import EmbeddingModel
from vector_store import VectorStore

class RAGPipeline:
    def __init__(self, documents_dir: str = "documents", chunk_size: int = 50, overlap: int = 14):
        self.chunks = load_and_chunk_directory(documents_dir, chunk_size, overlap)

        self.embedding_model = EmbeddingModel()

        self.vectors = self.embedding_model.embed([chunk.text for chunk in self.chunks])

        self.vector_store = VectorStore(self.chunks, self.vectors)

        self.client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def retrieve(self, query: str, top_k: int = 3):
        query_vector = self.embedding_model.embed([query])[0]

        results = self.vector_store.search(query_vector, top_k=top_k)

        return results

    def build_prompt(self, query: str, retrieved_chunks: list[tuple]):
        context = "\n\n".join([f"[Source: {chunk.source}]\n{chunk.text}" for chunk, score in retrieved_chunks])
        return (
            f"Answer the question based on the context below : "
            f"If the context does not provide enough information, say 'I don't know.'\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            f"Answer:\n"
        )

    def ask(self, query: str, top_k: int = 3) -> str:
        chunks = self.retrieve(query, top_k=top_k)
        prompt = self.build_prompt(query, chunks)

        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )

        for block in response.content:
            if block.type == "text":
                return block.text


if __name__ == "__main__":
    #Example usage
    rag = RAGPipeline()
    query = "In Hindus why cow is worshiped?"
    answer = rag.ask(query)

    print(f"Answer: {answer}")