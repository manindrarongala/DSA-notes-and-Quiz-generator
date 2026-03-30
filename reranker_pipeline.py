import os
import json
import time
import numpy as np
from dotenv import load_dotenv
from langchain_core.documents import Document

# For Fast Filtering (Embeddings & Cosine Sim)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.utils.math import cosine_similarity

# For Precision Reranking
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# For Reasoning Reranking
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

# For Diversity MMR
from langchain_community.vectorstores.utils import maximal_marginal_relevance

# Global instances to prevent reloading overhead
_embeddings = None
_cross_encoder_reranker = None
_llm = None

def init_models():
    global _embeddings, _cross_encoder_reranker, _llm
    
    load_dotenv()
    
    if _embeddings is None:
        print("[Pipeline Loader] Initializing Fast Filter Embeddings...")
        _embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
    if _cross_encoder_reranker is None:
        print("[Pipeline Loader] Initializing Precision Cross-Encoder...")
        model = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
        _cross_encoder_reranker = CrossEncoderReranker(model=model, top_n=10)
        
    if _llm is None:
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not found in .env. Please add it to use Reasoning Reranker.")
        print("[Pipeline Loader] Initializing Reasoning LLM (Groq Llama-3.1)...")
        _llm = ChatGroq(
            temperature=0, 
            model_name="llama-3.1-8b-instant",
            api_key=groq_api_key
        )

# ==========================================
# STAGE 1: Fast Filtering Layer (100 -> 50)
# ==========================================
def stage_1_fast_filter(query: str, chunks: list[Document], target_k: int = 50) -> list[Document]:
    """Filters unique chunks down to target_k using embedding cosine similarity."""
    t0 = time.time()
    
    # Fast path if we already have <= target_k chunks
    if len(chunks) <= target_k:
        return chunks
        
    query_emb = _embeddings.embed_query(query)
    doc_texts = [doc.page_content for doc in chunks]
    doc_embs = _embeddings.embed_documents(doc_texts)
    
    # Calculate similarity
    sims = cosine_similarity([query_emb], doc_embs)[0]
    
    # Sort descending by similarity
    sorted_pairs = sorted(zip(chunks, sims), key=lambda x: x[1], reverse=True)
    filtered_chunks = [pair[0] for pair in sorted_pairs[:target_k]]
    
    t1 = time.time()
    print(f" [Stage 1] Fast Filter: reduced {len(chunks)} -> {len(filtered_chunks)} ({t1-t0:.2f}s)")
    return filtered_chunks

# ==========================================
# STAGE 2: Precision Reranking Layer (50 -> 10)
# ==========================================
def stage_2_precision_rerank(query: str, chunks: list[Document]) -> list[Document]:
    """Cross-encoder based precision rescoring for high semantic relevance."""
    t0 = time.time()
    
    if not chunks:
        return []
        
    resampled_docs = _cross_encoder_reranker.compress_documents(documents=chunks, query=query)
    
    t1 = time.time()
    print(f" [Stage 2] Precision Rerank: reduced {len(chunks)} -> {len(resampled_docs)} ({t1-t0:.2f}s)")
    return resampled_docs

# ==========================================
# STAGE 3: Reasoning-Based Reranking (10 -> 5)
# ==========================================
def stage_3_reasoning_rerank(query: str, chunks: list[Document], target_k: int = 5) -> list[Document]:
    """LLM Listwise Reranking evaluating Usefulness, Completeness, and Relevance."""
    t0 = time.time()
    
    if len(chunks) <= target_k:
        return chunks
        
    prompt_template = """You are an expert AI retrieval evaluator.
Your goal is to rerank the following candidates based on their relevance, completeness, and usefulness in answering the query.

Query: "{query}"

Candidates:
{candidates}

Evaluate the candidates strictly internally, and then output ONLY a valid JSON array of the top {target_k} candidate IDs in descending order of usefulness.
Do not output any markdown formatting, explanation, or code blocks. Just the raw JSON array (e.g. [3, 0, 1, 4, 9]). 

IMPORTANT: Ensure the JSON string is raw and valid.
"""
    
    candidates_text = ""
    for i, doc in enumerate(chunks):
        content = doc.page_content.replace("\n", " ")[:600] # Truncate slightly to fit context limits easily if needed
        candidates_text += f"ID: {i}\nCONTENT: {content}\n\n"
        
    prompt = PromptTemplate.from_template(prompt_template)
    chain = prompt | _llm
    
    try:
        response = chain.invoke({"query": query, "candidates": candidates_text.strip(), "target_k": target_k})
        content = response.content.strip()
        
        # Clean up potential markdown formatting
        if content.startswith("```json"):
            content = content[7:-3]
        elif content.startswith("```"):
            content = content[3:-3]
            
        top_ids = json.loads(content.strip())
        
        # Guard against LLM hallucinating indices
        valid_ids = [idx for idx in top_ids if isinstance(idx, int) and 0 <= idx < len(chunks)]
        
        reranked_chunks = []
        seen = set()
        for idx in valid_ids:
            if idx not in seen:
                seen.add(idx)
                reranked_chunks.append(chunks[idx])
                
        # Fill in missing if LLM provided too few
        if len(reranked_chunks) < target_k:
            for i, doc in enumerate(chunks):
                if i not in seen:
                    reranked_chunks.append(doc)
                if len(reranked_chunks) == target_k:
                    break
                    
        t1 = time.time()
        print(f" [Stage 3] Reasoning Rerank: LLM selected top {len(reranked_chunks)} ({t1-t0:.2f}s)")
        return reranked_chunks[:target_k]
        
    except Exception as e:
        print(f" [Stage 3 Error] LLM Parsing failed, falling back to original order: {e}")
        return chunks[:target_k]

# ==========================================
# STAGE 4: Diversity Optimization (MMR) (5 -> 3-5)
# ==========================================
def stage_4_diversity_mmr(query: str, chunks: list[Document], final_k: int = 3, lambda_mult: float = 0.5) -> list[Document]:
    """Maximal Marginal Relevance (MMR) to prevent repetitive chunk information."""
    t0 = time.time()
    
    if len(chunks) <= final_k:
        return chunks
        
    query_emb = _embeddings.embed_query(query)
    doc_texts = [doc.page_content for doc in chunks]
    doc_embs = _embeddings.embed_documents(doc_texts)
    
    # MMR requires numpy arrays
    selected_indices = maximal_marginal_relevance(
        np.array(query_emb),
        doc_embs,
        lambda_mult=lambda_mult,
        k=final_k
    )
    
    diverse_chunks = [chunks[i] for i in selected_indices]
    
    t1 = time.time()
    print(f" [Stage 4] Diversity MMR: reduced {len(chunks)} -> {len(diverse_chunks)} ({t1-t0:.2f}s)")
    return diverse_chunks

# ==========================================
# Main Pipeline Executable
# ==========================================
def run_pipeline(query: str, initial_chunks: list[Document]) -> list[Document]:
    """Runs the 4-stage compression pipeline in sequence."""
    
    # Ensure models are loaded
    init_models()
    
    print(f"\n🚀 Running Advanced 4-Stage Rerank Pipeline (Input Docs: {len(initial_chunks)})...")
    
    if not initial_chunks:
        return []
        
    s1_docs = stage_1_fast_filter(query, initial_chunks, target_k=50)
    s2_docs = stage_2_precision_rerank(query, s1_docs)
    s3_docs = stage_3_reasoning_rerank(query, s2_docs, target_k=5)
    s4_docs = stage_4_diversity_mmr(query, s3_docs, final_k=3)
    
    print(f"✅ Pipeline Complete! Final documents: {len(s4_docs)}")
    return s4_docs
