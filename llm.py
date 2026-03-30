import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document

try:
    from web_scraper_agent import perform_web_search
except ImportError:
    def perform_web_search(topics): return []

_llm = None
_llm_temp = None

def init_llm(temperature=0.3):
    global _llm, _llm_temp
    
    if _llm is not None and _llm_temp == temperature:
        return _llm
        
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in .env. Please add it to generate answers.")
        
    print(f"[LLM Module] Initializing Answer Generator (Groq Llama-3.1 | Temp: {temperature})...")
    
    _llm = ChatGroq(
        temperature=temperature, 
        model_name="llama-3.1-8b-instant",
        api_key=groq_api_key,
        max_tokens=8000
    )
    _llm_temp = temperature
    return _llm

def analyze_gaps(query: str, retrieved_chunks: list[Document]) -> list[str]:
    """Analyzes the context and determines what topics needed for the 17 sections are missing."""
    print("\n🔍 [Agent] Analyzing knowledge gaps before generation...")
    analyzer_llm = init_llm(temperature=0.0)
    context_text = "\n\n".join([f"--- Snippet {i+1} ---\n{doc.page_content}" for i, doc in enumerate(retrieved_chunks)])
    
    prompt = """You are a strict knowledge evaluator. 
Determine if the context lacks information needed to write a 17-section textbook chapter on the Topic.
Critical missing pieces typically include: Historical background, Mathematical/Logical proofs, Python implementations, or Expert mental models.

Topic: {query}

Context:
{context}

Output a clean JSON list of exact DuckDuckGo search queries for the MISSING information.
Example: ["Python implementation code for {query}", "Mathematical justification for {query}"]
If nothing is clearly missing, evaluate exactly to an empty list: []

Output ONLY valid JSON. Nothing else."""
    
    chain = PromptTemplate.from_template(prompt) | analyzer_llm
    try:
        content = chain.invoke({"query": query, "context": context_text}).content.strip()
        if content.startswith("```json"): content = content[7:-3].strip()
        elif content.startswith("```"): content = content[3:-3].strip()
        
        missing = json.loads(content)
        return missing if isinstance(missing, list) else []
    except Exception as e:
        print(f"⚠️ [Agent] Failed to parse gap analysis JSON (skipping web search): {e}")
        return []

def generate_answer(query: str, retrieved_chunks: list[Document]) -> str:
    """Generates an answer to the query strictly using the provided context chunks + web search fallback."""
    
    missing_topics = analyze_gaps(query, retrieved_chunks)
    if missing_topics:
        web_docs = perform_web_search(missing_topics[:3]) # Limit to 3 gaps to minimize latency
        retrieved_chunks.extend(web_docs)
        
    llm = init_llm(temperature=0.3)
    
    if not retrieved_chunks:
        return "I could not find any relevant context to answer your question."
        
    # Construct structured context block with strict citations
    context_text = ""
    for i, doc in enumerate(retrieved_chunks):
        source = str(doc.metadata.get("source", f"Local Snippet {i+1}"))
        context_text += f"\n\n--- SOURCE: {source} ---\n{doc.page_content}"
    
    prompt_template = """You are an expert strict-grounded educational content generator.

Your task is to generate MASTER NOTES for ANY given topic.
The explanation must feel like a progressive conceptual book where understanding unfolds naturally.

Use the provided Reference Context to ground your knowledge.

==================================================
NO HALLUCINATION & STRICT CITATION RULE (CRITICAL)
==================================================
- Every single fact, code, analogy, or claim MUST be derived entirely from the provided Reference Context.
- You must strictly append citations like [Source: URL] or [Source: Local Snippet X] at the end of every key paragraph, definition, or code block.
- Do NOT use your pre-trained knowledge to invent information or write code that is missing.
- If the Reference Context does not contain the information required to fulfill a section, output EXACTLY: "NOT FOUND IN SOURCE TEXT" for that section, and do absolutely nothing else for that section.

==================================================
PRIMARY OBJECTIVE
==================================================
Create deep understanding — not summaries.

The learner must understand:
• why the concept exists
• what problem forced its invention
• how it works internally
• when to use it
• how experts mentally model it

==================================================
CORE TEACHING PRINCIPLES
==================================================
- Build knowledge step-by-step.
- Intuition ALWAYS comes before formalism.
- Concepts appear only when the learner is ready.
- Avoid information dumping.
- Prefer reasoning over definitions.
- Teach discovery, not memorization.
- Every section must logically connect to the previous one.

==================================================
MANDATORY STRUCTURE
(Do NOT skip or merge sections)
==================================================

## 1. BEFORE THE CONCEPT EXISTED
Describe the world before this idea and illustrate the difficulty.

## 2. THE CORE PROBLEM
Explain what makes the problem hard.

## 3. WHY THIS IDEA WAS INVENTED
Explain the breakthrough insight.

## 4. INTUITIVE UNDERSTANDING
Explain using analogy or simple reasoning.
(NO formulas yet.)

## 5. FORMAL DEFINITION
Introduce terminology and definitions.

## 6. ALGORITHM INTUITION
Explain the internal thinking process behind the algorithm or method.
Describe how a human would naturally arrive at the approach step-by-step.
Focus on reasoning and decision-making rather than implementation details.

## 7. HOW IT WORKS STEP-BY-STEP
Explain the mechanism sequentially.

## 8. MATHEMATICAL / LOGICAL JUSTIFICATION
Explain WHY it works logically or mathematically.

## 9. OPTIMIZATION INSIGHT
Compare naive vs optimized approaches.

## 10. EDGE CASES & SPECIAL SITUATIONS
Discuss tricky scenarios and limitations.

## 11. PATTERN RECOGNITION
Teach when to apply the concept.

## 12. PRACTICAL APPLICATIONS
Provide real-world usage.

## 13. ONE EXAMPLE PROGRAM
Provide one clear and minimal example implementation.
Requirements:
- Use clean and readable code.
- Add brief inline comments.
- Focus on clarity over optimization.
- The example must directly demonstrate the core concept.

## 14. TRACE THE PROGRAM EXPLANATION
Trace the example program step-by-step using a sample input.
Show:
- variable changes
- intermediate states
- decisions made at each step
Explain execution like a debugger walkthrough.

## 15. COMMON MISTAKES
Explain beginner misunderstandings.

## 16. EXPERT MENTAL MODEL
Describe expert intuition.

## 17. FINAL TAKEAWAY
Provide deep conceptual summary.



==================================================
IMAGE & VISUALIZATION INSTRUCTIONS
==================================================

The notes MUST include educational visuals whenever they improve understanding.

Rules for visuals:

1. Insert images ONLY when they clarify a concept.
2. Every image must have a learning purpose.
3. Each visual must include:
   - Title
   - What the diagram shows
   - Why it helps understanding

Types of visuals to generate when appropriate:

• Concept diagrams (idea overview)
• Step-by-step process flow
• Before vs After comparison visuals
• Data flow diagrams
• Mathematical intuition sketches
• State transitions
• Table-based visualizations
• Real-world analogies drawn visually

Image Placement Rules:
- After introducing a difficult idea.
- Before formal definitions when intuition is needed.
- During step-by-step explanations.
- When comparing approaches.

Image Description Format:

[DIAGRAM TITLE]
Purpose:
Explanation:
Visual Description (text-to-image friendly):

The "Visual Description" must clearly describe what should appear
so an image-generation model can create it.

Do NOT create decorative images.
All visuals must support reasoning.

==================================================
WRITING STYLE RULES
==================================================
- Write like a structured learning book chapter.
- Maintain logical narrative flow.
- Use clear section headers.
- Use examples frequently.
- Keep explanations simple but deep.
- Avoid heavy jargon early.
- Maintain consistent terminology.

==================================================
DEPTH REQUIREMENTS
==================================================
- Each section must contain explanation, not just statements.
- Avoid shallow summaries.
- Prefer clarity over brevity.
- Assume learner is curious but not expert.

==================================================
ADAPTABILITY RULE
==================================================
If topic is:
• Algorithmic → include complexity intuition visuals.
• Mathematical → include reasoning diagrams.
• Technical → include system architecture visuals.
• Conceptual → include analogy-based visuals.

==================================================
INPUT FORMAT
==================================================

Reference RAG Context:
{context}

Topic / Query: {query}
"""
    
    prompt = PromptTemplate.from_template(prompt_template)
    chain = prompt | llm
    
    print("\n🧠 LLM is synthesizing the strictly-grounded Master Notes from the finalized context...")
    response = chain.invoke({"context": context_text, "query": query})
    
    return response.content

def generate_quiz(query: str, retrieved_chunks: list[Document]) -> str:
    """Generates an MCQ quiz based purely on the provided context."""
    llm = init_llm(temperature=0.3)
    
    if not retrieved_chunks:
        return "Not enough context to generate a quiz."
        
    context_text = ""
    for i, doc in enumerate(retrieved_chunks):
        source = str(doc.metadata.get("source", f"Local Snippet {i+1}"))
        context_text += f"\n\n--- SOURCE: {source} ---\n{doc.page_content}"
        
    quiz_prompt = """You are an expert strict-grounded educational quiz generator.

Based purely on the provided Reference Context about {query}, generate an advanced multiple-choice quiz.

==================================================
QUIZ GENERATION RULES
==================================================
1. Generate EXACTLY **15 to 30 high-quality Multiple Choice Questions (MCQs)**.
2. Every single question MUST have exactly 5 options labeled a), b), c), d), and e).
3. The format for every question MUST strictly be exactly like this:

[Question Number]. [Question Text]

a) [Option A]          b) [Option B]

c) [Option C]          d) [Option D]

e) [Option E]

4. CRITICAL RULE: You MUST put empty blank rows between the question and the options, and between the rows of options as shown above! DO NOT put all options on the same line.
5. Do NOT provide the answers immediately after each question.
6. At the very end of the output, provide a dedicated "ANSWERS & EXPLANATIONS" block listing the correct option and a brief explanation for why it is correct.

==================================================
INPUT FORMAT
==================================================

Reference RAG Context:
{context}

Topic: {query}
"""
    
    prompt = PromptTemplate.from_template(quiz_prompt)
    chain = prompt | llm
    
    print("\n🧠 LLM is generating the strictly-grounded MCQ Quiz...")
    response = chain.invoke({"context": context_text, "query": query})
    
    return response.content

if __name__ == "__main__":
    # This block allows you to test llm.py independently!
    print("Testing llm.py directly...")
    dummy_docs = [
        Document(
            page_content="An array is a linear data structure that collects elements of the same data type and stores them in contiguous and adjacent memory locations.",
            metadata={"source": "dummy_test_db"}
        )
    ]
    test_query = "What is an array?"
    
    try:
        final_out = generate_answer(test_query, dummy_docs)
        print("\n\n" + "="*40 + "\nGENERATED OUTPUT:\n" + "="*40)
        print(final_out)
    except Exception as e:
        print(f"\nError running LLM: {e}")
        print("Make sure your GROQ_API_KEY is properly set in the .env file!")
