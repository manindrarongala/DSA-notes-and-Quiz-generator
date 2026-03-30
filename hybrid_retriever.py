import os
import pickle
from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
import reranker_pipeline
import llm

# Step 3A calls retrieval.py
import retrieval

def main():
    load_dotenv()
    
    # Sparse Retrieval Setup
    print("\n[1/2] Loading Sparse (BM25) Retriever...")
    
    # Step 1: Prepare Data (Reuse same chunks)
    if not os.path.exists("chunks.pkl"):
        print("Error: 'chunks.pkl' not found. Please run embed.py first (ensure it saves chunks).")
        return
        
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
        
    # Step 2: Build BM25 Index
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 50

    # Semantic Retrieval Setup
    print("[2/2] Loading Semantic (FAISS) Retriever...")
    try:
        retrieval.init_semantic_retriever()
    except Exception as e:
        print(f"Error initializing Semantic Retriever: {e}")
        return

    print("\n" + "="*50)
    print("🚀 Phase 2 Hybrid Retrievers initialized successfully!")
    print("="*50)
    
    # Step 3: Query Processing
    while True:
        query = input("\nEnter your query (or type 'exit' to quit): ")
        if query.strip().lower() in ['exit', 'quit']:
            break
            
        if not query.strip():
            continue
            
        print("\n" + "-"*50)
        print("🔍 HYBRID RETRIEVAL RESULTS (Sparse + Semantic Candidate Pooling)")
        print("-"*50)
        
        try:
            # 3A: Call retrieval.py - Get top 50 results
            faiss_results = retrieval.get_semantic_results(query, k=50)
            
            # 3B: Run BM25 - Get top 50 results
            bm25_results = bm25_retriever.invoke(query)
            
            # 3C: Combine both lists and remove duplicates
            merged_results = []
            seen_content = set()
            
            # Merge directly (BM25 first, then Semantic)
            all_results = bm25_results + faiss_results
            
            for doc in all_results:
                content = doc.page_content.strip()
                if content not in seen_content:
                    seen_content.add(content)
                    merged_results.append(doc)

            print(f"Retrieved: {len(bm25_results)} Sparse | {len(faiss_results)} Semantic")
            print(f"Total Unique Candidates Expected: ~100 | Actual: {len(merged_results)}")
            
            if not merged_results:
                print("No relevant documents found.")
            else:
                final_results = reranker_pipeline.run_pipeline(query, merged_results)
                
                print("\n" + "*"*50)
                print("🏆 FINAL PIPELINE RESULTS (Top 3-5)")
                print("*"*50)
                
                for i, doc in enumerate(final_results, 1):
                    source = doc.metadata.get("source", "Unknown Source")
                    snippet = doc.page_content.strip()
                    if len(snippet) > 300:
                        snippet = snippet[:300] + "...\n[Truncated]"
                    print(f"\n[{i}] Source: {source}\n{snippet}")
                
                print("\n" + "="*50)
                print("🌟 RAG GENERATED ANSWER")
                print("="*50)
                
                final_answer = llm.generate_answer(query, final_results)
                print(f"\n{final_answer}\n")
                
                # Interactive Quiz Logic
                if "quiz" in query.lower():
                    print("\n" + "="*50)
                    print("🧠 RAG GENERATED QUIZ")
                    print("="*50)
                    quiz_answer = llm.generate_quiz(query, final_results)
                    print(f"\n{quiz_answer}\n")
                else:
                    user_wants_quiz = input("\nWould you like a multiple-choice quiz about these concepts? (y/n): ")
                    if user_wants_quiz.strip().lower() in ['y', 'yes']:
                        print("\n" + "="*50)
                        print("🧠 RAG GENERATED QUIZ")
                        print("="*50)
                        quiz_answer = llm.generate_quiz(query, final_results)
                        print(f"\n{quiz_answer}\n")

        except Exception as e:
            print(f"Error during retrieval: {e}")

if __name__ == "__main__":
    main()
