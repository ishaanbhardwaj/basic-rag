import numpy as np
from chunking import Chunk

class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        """
        Initializes the vector store with chunks and their corresponding vectors.

        Args:
            chunks (list[Chunk]): A list of Chunk objects.
            vectors (np.ndarray): A 2D numpy array where each row corresponds to the embedding of a chunk.
        """
        self.chunks = chunks
        self.vectors = vectors

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """
        Searches for the top_k most similar chunks to the given query vector.

        Args:
            query_vector (np.ndarray): The embedding vector of the query.
            top_k (int): The number of top results to return.
        """
        # Compute cosine similarity between the query vector and all chunk vectors
        similarities = np.dot(self.vectors, query_vector)
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []

        for idx in top_indices:
            chunk = self.chunks[idx]
            similarity_score = float(similarities[idx])
            results.append((chunk, similarity_score))

        return results

if __name__ == "__main__":
    # Example usage
    from chunking import load_and_chunk_directory
    from embeddings import EmbeddingModel

    # Load and chunk text files from a directory
    chunks = load_and_chunk_directory("documents", chunk_size=50, overlap=14)

    # Generate embeddings for the chunks
    model = EmbeddingModel()
    vectors = model.embed([chunk.text for chunk in chunks])

    # Create a vector store
    vector_store = VectorStore(chunks, vectors)

    # Example query
    query = "In Hindus why cow is worshiped?"
    query_vector = model.embed([query])[0]

    # Seacrh for the most similar chunks
    results = vector_store.search(query_vector, top_k=3)

    # Print the results
    print(f"Top {len(results)} results for query: '{query}'")
    for chunk, score in results:
        print(f"[Score: {score:.3f}] {chunk.text[:150]}...")