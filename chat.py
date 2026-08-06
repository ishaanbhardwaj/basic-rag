from rag import RAGPipeline

def main():
    rag = RAGPipeline()
    while True:
        query = input("Enter your question (or type 'exit' to quit): ")
        if query.lower() == 'exit':
            break
        if not query.strip():
            continue
        answer = rag.ask(query)
        print(f"Answer: {answer}\n\n")

if __name__ == "__main__":
    main()

