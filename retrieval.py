import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

_vectorstore = None

def init_semantic_retriever():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    # Load environment variables
    load_dotenv()
    
    hf_api_key = os.getenv("HF_API_KEY") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_api_key:
        raise ValueError("Please add HF_API_KEY to your .env file.")

    # Step 2: Initialize same embedding model used earlier
    print("Loading Semantic Embeddings Model...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Step 1: Load FAISS index from faiss_index/
    print("Loading FAISS index from 'faiss_index/' directory...")
    if not os.path.exists("faiss_index"):
        raise FileNotFoundError("Error: 'faiss_index' directory not found. Please run embed.py first.")
        
    _vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    return _vectorstore

def get_semantic_results(query, k=50):
    vs = init_semantic_retriever()
    # Step 4 & 5: Convert query -> embedding AND perform similarity search (top 10)
    # FAISS similarity_search under the hood converts the text to a query embedding automatically.
    return vs.similarity_search(query, k=k)

def main():
    try:
        init_semantic_retriever()
    except Exception as e:
        print(f"Error initializing Semantic Retriever: {e}")
        return

    print("\nFAISS Index successfully loaded!")
    print("="*50)
    
    # Step 3: Accept user query
    while True:
        query = input("\nEnter your semantic query (or type 'exit' to quit): ")
        if query.strip().lower() in ['exit', 'quit']:
            break
            
        if not query.strip():
            continue
            
        print("\n" + "-"*50)
        print("🔍 SEMANTIC FAISS RETRIEVAL (Top 10)")
        print("-"*50)
        
        try:
            results = get_semantic_results(query, k=50)
            
            if not results:
                print("No relevant documents found in the FAISS vector database.")
            else:
                for i, doc in enumerate(results, 1):
                    # For visibility, we pull out the metadata source 
                    source = doc.metadata.get("source", "Unknown Source")
                    print(f"\n[{i}] Source: {source}")
                    
                    # Display the text content retrieved from the chunk
                    content = doc.page_content.strip()
                    if len(content) > 500:
                        content = content[:500] + "...\n[Content Truncated]"
                    
                    print(f"Content:\n{content}")
        except Exception as e:
            print(f"Error during semantic retrieval: {e}")

if __name__ == "__main__":
    main()
