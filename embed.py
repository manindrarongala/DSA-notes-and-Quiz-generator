import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, JSONLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def main():
    # Load environment variables
    load_dotenv()
    
    hf_api_key = os.getenv("HF_API_KEY") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
    if not hf_api_key:
        print("Error: HuggingFace API key not found in environment variables.")
        print("Please add HF_API_KEY=your_key to your .env file.")
        return

    documents = []

    # Load text data
    data_file = "dsa_extracted_data.txt"
    if os.path.exists(data_file):
        print(f"Loading data from {data_file}...")
        try:
            loader = TextLoader(data_file, encoding='utf-8')
            documents.extend(loader.load())
        except Exception as e:
            print(f"Error loading text file: {e}")
    else:
        print(f"Warning: {data_file} not found.")

    # Load quiz data
    quiz_file = "dsa_quiz_data.json"
    if os.path.exists(quiz_file):
        print(f"Loading quiz data from {quiz_file}...")
        import json
        from langchain_core.documents import Document
        try:
            with open(quiz_file, "r", encoding="utf-8") as f:
                quizzes = json.load(f)
            for q in quizzes:
                q_text = q.get("question", "")
                options = "\n".join(q.get("options", []))
                ans = q.get("answer", "")
                expl = q.get("explanation", "")
                
                content = f"Question: {q_text}\nOptions:\n{options}\nAnswer: {ans}\nExplanation: {expl}"
                documents.append(Document(page_content=content, metadata=q.get("metadata", {})))
        except Exception as e:
            print(f"Error loading quiz file: {e}")
    else:
        print(f"Warning: {quiz_file} not found.")

    if not documents:
        print("No documents were loaded from any source. Ensure extraction is completed.")
        return

    # Chunking
    print("Chunking documents...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    # Embedding with Hugging Face Inference API
    print("Initialize Hugging Face Embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Creating Vector Store
    print("Testing single embed call to debug HuggingFace API...")
    try:
        import time
        test_content = chunks[0].page_content
        test_embed = embeddings.embed_query(test_content)
        if isinstance(test_embed, dict) and "error" in test_embed:
            print(f"HuggingFace API Error: {test_embed['error']}")
            return

        print("Single embed successful. Creating FAISS vector store with batching/delays...")
        vectorstore = FAISS.from_documents([chunks[0]], embeddings)
        
        for i, chunk in enumerate(chunks[1:]):
            time.sleep(1) # Delay to respect free tier rate limit
            vectorstore.add_documents([chunk])
            if (i+1) % 5 == 0:
                print(f"Embedded {i+2}/{len(chunks)} chunks...")
                
        # Save locally
        save_dir = "faiss_index"
        vectorstore.save_local(save_dir)
        
        # Save chunks for BM25 retriever
        import pickle
        with open("chunks.pkl", "wb") as f:
            pickle.dump(chunks, f)
            
        print(f"Success! Vector store saved to '{save_dir}' directory and chunks saved to 'chunks.pkl'.")
    except Exception as e:
        import traceback
        print(f"Error during embedding/vector store creation:")
        traceback.print_exc()

if __name__ == "__main__":
    main()
