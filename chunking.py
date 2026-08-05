from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    chunk_id: int
    source: str

def chunk_text(text: str, source: str, chunk_size: int = 200, overlap: int = 50) -> list[Chunk]:
    """
    Splits the input text into chunks of specified size with optional overlap.

    Args:
        text (str): The input text to be chunked.
        source (str): The source of the text.
        chunk_size (int): The maximum size of each chunk.
        overlap (int): The number of overlapping characters between chunks.

        chunk_size (int): The maximum size of each chunk.
        overlap (int): The number of overlapping characters between chunks.

    Returns:
        list[Chunk]: A list of Chunk objects containing the chunked text.
    """
    words = text.split();

    chunks = []
    chunk_id = 0
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text = ' '.join(chunk_words)

        chunks.append(Chunk(text=chunk_text, chunk_id=chunk_id, source=source))

        chunk_id += 1
        start += chunk_size - overlap  # Move start index forward with overlap

    return chunks

def load_and_chunk_directory(directory_path: str, chunk_size: int = 200, overlap: int = 50) -> list[Chunk]:
    """
    Loads all text files from a directory and chunks their content.

    Args:
        directory_path (str): The path to the directory containing text files.
        chunk_size (int): The maximum size of each chunk.
        overlap (int): The number of overlapping characters between chunks.

    Returns:
        list[Chunk]: A list of Chunk objects containing the chunked text from all files.
    """
    import os

    all_chunks = []

    for filename in sorted(os.listdir(directory_path)):
        if not filename.endswith('txt'):
            continue

        filepath = os.path.join(directory_path, filename)

        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()

        file_chunks = chunk_text(text, source=filename, chunk_size=chunk_size, overlap=overlap)
        all_chunks.extend(file_chunks)

    return all_chunks

if __name__ == "__main__":
    # Example usage
    chunks = load_and_chunk_directory("documents", chunk_size=50, overlap=14)
    print(f"Total chunks created: {len(chunks)}/\n")
    for c in chunks:  # Print first 3 chunks for demonstration
        print(f"Chunk ID: {c.chunk_id}, Source: {c.source}")
        print(f"Text: {c.text}\n")
        print("-" * 40)
