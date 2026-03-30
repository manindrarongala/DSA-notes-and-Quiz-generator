from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import pickle
from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
import reranker_pipeline
import llm
import retrieval

# Initialize FastAPI app
app = FastAPI(title="DSA RAG Backend API")

# Allow the React frontend to communicate with this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for retrievers
bm25_retriever = None

class QueryModel(BaseModel):
    query: str

@app.on_event("startup")
def startup_event():
    global bm25_retriever
    load_dotenv()
    
    print("[1/2] API Startup: Loading Sparse (BM25) Retriever...")
    if not os.path.exists("chunks.pkl"):
        print("Error: 'chunks.pkl' not found.")
        return
        
    with open("chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
        
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 50

    print("[2/2] API Startup: Loading Semantic (FAISS) Retriever...")
    try:
        retrieval.init_semantic_retriever()
    except Exception as e:
        print(f"Error initializing Semantic Retriever: {e}")
        
    print("🚀 FastAPI initialization complete! Listening on Port 8000.")

def fetch_top_results(query: str):
    try:
        faiss_results = retrieval.get_semantic_results(query, k=50)
        bm25_results = bm25_retriever.invoke(query)
        
        merged_results = []
        seen_content = set()
        all_results = bm25_results + faiss_results
        
        for doc in all_results:
            content = doc.page_content.strip()
            if content not in seen_content:
                seen_content.add(content)
                merged_results.append(doc)
                
        if not merged_results:
            return []
            
        final_results = reranker_pipeline.run_pipeline(query, merged_results)
        return final_results
    except Exception as e:
        print(f"Error during retrieval: {e}")
        return []

@app.post("/api/generate_notes")
def generate_notes(request: QueryModel):
    query = request.query
    print(f"\n[API Event] Received Notes Query: {query}")
    final_results = fetch_top_results(query)
    
    if not final_results:
        return {"status": "error", "message": "No relevant documents found."}
        
    final_answer = llm.generate_answer(query, final_results)
    
    # Store this context globally so generator quiz endpoint can use it without re-retrieving
    app.state.last_context = final_results
    app.state.last_query = query
    
    return {"status": "success", "markdown_content": final_answer}

@app.post("/api/generate_quiz")
def generate_quiz():
    print(f"\n[API Event] Received Quiz Request")
    # Uses the previously searched context
    query = getattr(app.state, 'last_query', "Quiz")
    final_results = getattr(app.state, 'last_context', [])
    
    if not final_results:
        return {"status": "error", "message": "You must generate notes first before asking for a quiz."}
        
    quiz_answer = llm.generate_quiz(query, final_results)
    return {"status": "success", "quiz_markdown": quiz_answer}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
