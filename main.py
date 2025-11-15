# A simple RAG (Retrieval-Augmented Generation) Q&A system

# Import the dependencies
from langchain.document_loaders import TextLoader
from langchain.text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA


# simple funtion
def build_rag():
    # Load the speech text
    loader = TextLoader("speech.txt")
    documents = loader.load()

    # Split into chunks
    splitter = CharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Create a Chroma vector store
    vectordb = Chroma.from_documents(chunks, embeddings)

    # Set up Ollama LLM (Mistral)
    llm = Ollama(model="mistral")

    # Build the RetrievalQA chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectordb.as_retriever(),
        return_source_documents=True
    )

    return qa


def main():
    print("\n=== Q&A System ===")
    print("Type 'exit' to stop.\n")
    
    # calling the function 
    qa = build_rag()

    while True:
        query = input("Your question: ")
        
        # checking exist command
        if query.lower() == "exit":
            print("Goodbye!")
            break
        
        # sending query to RAG
        result = qa({"query": query})

        print("\nAnswer:")
        print(result["result"])
        print("\n---\n")


if __name__ == "__main__":
    main()
