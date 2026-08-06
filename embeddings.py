import numpy as np
from sentence_transformers import SentenceTransformer

class EmbeddingModel:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initializes the embedding model.
        
        Args:
            model_name (str): The name of the pre-trained model to use for embeddings.
        """
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Generates embeddings for a list of text inputs.
        
        Args:
            texts (list[str]): A list of strings to generate embeddings for.
        """
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return np.array(embeddings)

if __name__ == "__main__":
    #Example usage
    model = EmbeddingModel()
    vectors = model.embed(["How many vacations days do I get?", "Dog standing on a beach"])
    print("Shape of results: ", vectors.shape)
    print("First 5 numbers of vector 0: ", vectors[0][:5])