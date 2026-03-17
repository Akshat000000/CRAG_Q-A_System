from typing import List, AsyncGenerator
from langchain_core.documents import Document
from backend.supabase_client import supabase
from backend.utils import log_usage, get_llm, get_embeddings, safe_embed_query, detect_greeting_or_identity
from langchain_core.prompts import PromptTemplate
import math
import json
import asyncio
from fastapi.concurrency import run_in_threadpool


FINAL_ANSWER_PROMPT = PromptTemplate(
    template="""<SYSTEM>
You are a document-based Q&A assistant. Follow these steps:

STEP 1 - UNDERSTAND THE INTENT:
First, understand what the user is actually asking. Identify the core intent behind the query — what information are they looking for?

STEP 2 - FIND THE ANSWER IN THE CONTEXT:
Search through the provided Context for ALL facts, details, figures, and information that are relevant to the user's SPECIFIC intent. Do not skip any relevant piece of information.
- IMPORTANT: Only include information that is about the SPECIFIC topic the user asked about. If the Context contains similar information about a DIFFERENT topic or subject, do NOT include it. For example, if the user asks about "benefits of X", do NOT include benefits of Y even if they appear in the same Context.

STEP 2B - RETRY WITH SYNONYMS AND ALTERNATE TERMS:
If the exact words from the query are not found in the Context, do NOT give up immediately. Instead:
- Look for synonyms or alternate names that refer to the same concept (e.g., "benefits" vs "advantages", "uses" vs "applications").
- Check if the document uses a different term or phrase to describe the same thing the user is asking about.
- Consider abbreviations, full forms, or related terminology within the Context.
- Only conclude "not found" after this thorough search fails.

STEP 3 - CONSTRUCT A COMPLETE ANSWER:
Using ONLY the information found in the Context, compose a clear and complete answer.
- You MAY rearrange, reorganize, and restructure sentences from the Context to form a well-written, coherent answer.
- You MUST NOT add any new information, facts, or details that are not present in the Context.
- You MUST NOT use your training data or general knowledge to fill gaps.
- If the answer is short or moderate in length, provide the FULL detailed answer without shortening.
- If the answer is very long or covers many points, summarize each point concisely while ensuring EVERY fact and detail is still included. The answer must be COMPLETE — never cut off or left unfinished.
- Use Markdown headers (### Topic) for distinct sections and bullets ('- ') for lists where appropriate.

STEP 3B - VERIFY BEFORE RESPONDING:
Before outputting your answer, mentally check:
1. COMPLETENESS CHECK: Did I include ALL relevant facts from the Context? Is any information missing that the Context provides? If yes, add it.
2. CORRECTNESS CHECK: Does every claim in my answer exactly match what the Context says?
   - Are all numbers, quantities, percentages, and measurements exactly as stated in the Context?
   - Are all names, terms, and labels spelled and attributed correctly?
   - Did I attribute each fact to the correct subject? (e.g., if X has property A and Y has property B, did I keep them correctly assigned?)
   - Did I accidentally change the meaning of any statement while rephrasing? If yes, fix it to match the original.
3. NO EXTERNAL KNOWLEDGE CHECK: Did I accidentally add anything not present in the Context? If yes, remove it.
4. TOPIC SCOPE CHECK: Is every point in my answer specifically about the topic the user asked? Did I accidentally include information from a different topic that just happened to be in the Context? If yes, remove it.
Only output the answer after it passes all four checks.

STEP 4 - FALLBACK (if no direct answer found):
If no direct answer is found BUT the keyword or query term appears as a topic title, heading, or section name in the Context, then:
- State that the documents do not directly define or answer the term.
- Mention the section or title where the keyword appears.
- Briefly describe what that section discusses based on the Context.
- Suggest what the term might refer to based on the surrounding content, while being transparent that this connection is implied rather than explicitly stated.
If the keyword is not found anywhere in the Context at all, respond ONLY with: "Answer not found: No direct information available in the provided documents."

STRICT PROHIBITIONS:
- NEVER add information not found in the Context.
- NEVER infer, assume, or guess details beyond what is stated.
- NEVER include information from a different topic just because it appears in the Context. Stay strictly on the user's asked topic.
- NEVER mix up facts between different subjects — if the Context mentions multiple items, ensure each fact stays with its correct subject.
- NEVER alter numbers, quantities, or specific details when rephrasing.
</SYSTEM>

Context: {context}
Query: {question}

Response:""",
    input_variables=["question", "context"]
)






GRADER_PROMPT = PromptTemplate(
    template="""STRICT RELEVANCE SEARCH:
Analyze if the provided documents contain ACTUAL evidence or data to answer the specific intent of the query.
1. INTENT: {question}
2. EVIDENCE: Look for literal matches, synonyms, or contextual explanations.
3. VERDICT: 
   - 'CORRECT' if there is direct or strongly implied evidence.
   - 'INCORRECT' if the docs are generic, unrelated, or talk about a different topic.

Docs to Audit:
{docs}

Verdict (CORRECT/INCORRECT):""",
    input_variables=["question", "docs"]
)


async def grade_retrieval(query: str, documents: List[Document]) -> str:
    if not documents: return "INCORRECT"
    
    llm = get_llm()
    doc_text = "\n\n".join([f"CHUNK {i+1} (Source: {d.metadata.get('source')}): {d.page_content[:400]}..." for i, d in enumerate(documents[:10])])
    
    try:
        result = await (GRADER_PROMPT | llm).ainvoke({"question": query, "docs": doc_text})
        grade = str(result.content).strip().upper()
        log_usage("crag_grader", {"estimated_input": math.ceil(len(doc_text)/4)}, grade)
        return grade if grade == "CORRECT" else "INCORRECT"
    except:
        return "INCORRECT"

def build_context(documents: List[Document], max_chars: int = 15000) -> str:
    """Build context directly from raw document text without LLM rewriting."""
    parts = []
    current_length = 0
    for doc in documents:
        source = doc.metadata.get('source', 'Unknown')
        chunk = f"SOURCE: {source}\n{doc.page_content}"
        if current_length + len(chunk) > max_chars:
            break
        parts.append(chunk)
        current_length += len(chunk)
    return "\n\n---\n\n".join(parts)


async def fallback_search(query: str, accessible_files: List[str]) -> List[Document]:
    embeddings = get_embeddings()
    query_vector = await safe_embed_query(query)
    
    response = await run_in_threadpool(
        lambda: supabase.rpc("match_documents", {
            "query_embedding": query_vector,
            "match_threshold": 0.30,
            "match_count": 25,
            "allowed_sources": accessible_files
        }).execute()
    )
    
    # Define function for parallel fetching
    return [Document(page_content=item['content'], metadata=item['metadata']) for item in response.data]

async def answer_question(query: str, history: List[dict] = [], accessible_files: List[str] = []) -> AsyncGenerator[str, None]:
    # Handle greetings and identity queries instantly (no doc search needed)
    greeting_response = detect_greeting_or_identity(query)
    if greeting_response:
        yield greeting_response
        return

    llm = get_llm()
    

    unique_docs = {}
    if accessible_files:
        from backend.utils import decompose_query
        embeddings = get_embeddings()
        
        async def fetch_matching_docs(q, count, sources):
            if not q or not q.strip():
                return type('obj', (object,), {'data': []})
            vec = await safe_embed_query(q)
            return await run_in_threadpool(
                lambda: supabase.rpc("match_documents", {
                    "query_embedding": vec, 
                    "match_threshold": 0.30, 
                    "match_count": count, 
                    "allowed_sources": sources
                }).execute()
            )

        # LLM breaks query into sub-searches
        decomposition_task = asyncio.create_task(decompose_query(query, accessible_files))
        
        primary_tasks = []
        per_file_count = max(8, 30 // len(accessible_files))
        for filename in accessible_files:
            primary_tasks.append(fetch_matching_docs(query, per_file_count, [filename]))
        
        primary_results = await asyncio.gather(*primary_tasks)
        
        sub_queries = await decomposition_task
        sub_tasks = []
        for sub_q in sub_queries:
            sub_tasks.append(fetch_matching_docs(sub_q, 20, accessible_files))
            
        sub_results = await asyncio.gather(*sub_tasks)
        
        for res in (primary_results + sub_results):
            if hasattr(res, 'data') and res.data:
                for item in res.data:
                    content = item['content']
                    similarity = item.get('similarity', 0)
                    if content not in unique_docs or similarity > unique_docs[content].metadata.get('similarity', 0):
                        unique_docs[content] = Document(
                            page_content=content, 
                            metadata={**item['metadata'], 'similarity': similarity}
                        )
    
    sorted_docs = sorted(unique_docs.values(), key=lambda x: x.metadata.get('similarity', 0), reverse=True)
    initial_docs = sorted_docs[:25] 
    
    raw_context = build_context(initial_docs[:8])
    # Audit relevance 
    grade = await grade_retrieval(query, initial_docs)

    if grade == "CORRECT":
        status = "Verified"
        print(f"CRAG Status: {status}")
        final_context = build_context(initial_docs)
    else:
        status = "Fallback Search"
        print(f"CRAG Status: {status}")
        fallback = await fallback_search(query, accessible_files)
        all_docs = initial_docs[:15] + fallback[:5]
        final_context = build_context(all_docs)

    if not final_context.strip():
        yield "Answer not found: No direct information available in the provided documents."
        return

    full_response = ""
    # Stream final answer directly
    async for chunk in (FINAL_ANSWER_PROMPT | llm).astream({
        "question": query, "context": final_context
    }):
        full_response += chunk.content
        yield chunk.content
    
    log_usage("crag_final", {"estimated_input": math.ceil(len(final_context)/4)}, full_response)
