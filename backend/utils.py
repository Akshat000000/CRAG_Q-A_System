import os
import re
import math
import asyncio
from typing import Any, List, Optional
from langchain_core.prompts import PromptTemplate
from fastapi.concurrency import run_in_threadpool


# --- Greeting & Identity Detection for DocRAG ---

# Words that signal a greeting (matched as whole words)
_GREETING_WORDS = {
    "hi", "hello", "hey", "hii", "hiii", "helo", "heya", "yo",
    "sup", "howdy", "hola", "namaste", "greetings",
    "good morning", "good afternoon", "good evening", "good night",
    "gm", "morning", "evening",
}

# Patterns that ask about the bot's identity
_IDENTITY_PATTERNS = [
    r"\bwho\s+are\s+you\b",
    r"\bwhat\s+are\s+you\b",
    r"\bwhat\'?s?\s+your\s+name\b",
    r"\btell\s+me\s+about\s+(yourself|you)\b",
    r"\bintroduce\s+yourself\b",
    r"\byour\s+name\b",
    r"\bwhat\s+can\s+you\s+do\b",
    r"\bwhat\s+do\s+you\s+do\b",
    r"\bhow\s+do\s+you\s+work\b",
    r"\bwhat\s+is\s+docrag\b",
    r"\bwho\s+is\s+docrag\b",
    r"\bwho\s+made\s+you\b",
    r"\bwho\s+created\s+you\b",
    r"\bwho\s+built\s+you\b",
]

_GREETING_RESPONSE = (
    "Hey there! 👋 I'm **DocRAG** — your AI-powered document Q&A assistant.\n\n"
    "Upload your PDF documents and ask me anything about them. "
    "I'll search through the content and give you accurate, grounded answers "
    "based solely on what's in your files.\n\n"
    "How can I help you today?"
)

_IDENTITY_RESPONSE = (
    "I'm **DocRAG** 🤖 — an intelligent document-based Q&A assistant.\n\n"
    "Here's what I can do:\n"
    "- 📄 **Analyze uploaded PDFs** and extract relevant information\n"
    "- 🔍 **Answer your questions** using only the content from your documents\n"
    "- ✅ **Verify accuracy** by cross-checking answers against the source text\n"
    "- 🔄 **Fallback search** to dig deeper when initial results aren't strong enough\n\n"
    "Just upload a PDF and ask away!"
)


def detect_greeting_or_identity(query: str) -> Optional[str]:
    """Return a canned response if the query is a greeting or identity question, else None."""
    cleaned = query.strip().lower()
    # Remove trailing punctuation for matching
    cleaned_bare = re.sub(r"[!?.,:;]+$", "", cleaned).strip()

    # Check greetings (exact match on the cleaned query)
    if cleaned_bare in _GREETING_WORDS:
        return _GREETING_RESPONSE

    # Check identity patterns
    for pattern in _IDENTITY_PATTERNS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            return _IDENTITY_RESPONSE

    return None


def log_usage(step: str, metadata: Any, content: str = ""):
    print(f"\n>>> log_usage called for: {step}")
    
    if not isinstance(metadata, dict):
        metadata = {}
    
    usage = metadata.get("usage_metadata", metadata)
    if not isinstance(usage, dict):
        usage = metadata if isinstance(metadata, dict) else {}
    
    input_tokens = usage.get("input_tokens") or usage.get("prompt_tokens") or usage.get("prompt_token_count") or 0
    output_tokens = usage.get("output_tokens") or usage.get("completion_tokens") or usage.get("candidates_token_count") or 0

    if input_tokens == 0:
        input_tokens = usage.get("estimated_input", 0)

    if output_tokens == 0 and content:
        output_tokens = math.ceil(len(str(content)) / 4)
    
    total_tokens = int(input_tokens) + int(output_tokens)

    if total_tokens > 0:
        label = step.replace("_", " ").upper()
        print(f" TOKEN USAGE - {label}")
        print(f"  Input:  {input_tokens}")
        print(f"  Output: {output_tokens}")
        print(f"  Total:  {total_tokens}")
    else:
        print(f"(!) Could not determine tokens for {step}. Usage keys found: {list(usage.keys()) if isinstance(usage, dict) else 'none'}", flush=True)

_llm = None
_embeddings = None

def _get_api_key():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set")
    return api_key

def get_llm():
    global _llm
    if _llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        print(f"DEBUG: Initializing LLM (models/gemma-3-4b-it)...")
        _llm = ChatGoogleGenerativeAI(
            model="models/gemma-3-4b-it", 
            google_api_key=_get_api_key(), 
            temperature=0.1, 
            top_p=0.9,
            top_k=40,
            max_output_tokens=4096,
            streaming=True
        )
    return _llm

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        print(f"DEBUG: Initializing Embeddings (models/gemini-embedding-001)...")
        _embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001", 
            google_api_key=_get_api_key(), 
            task_type="retrieval_document"
        )
    return _embeddings

async def safe_embed_query(query: str) -> List[float]:
    embeddings = get_embeddings()
    max_retries = 5
    wait_time = 5
    for attempt in range(max_retries):
        try:
            # Call embedding model via threadpool
            return await run_in_threadpool(embeddings.embed_query, query)
        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "resource_exhausted" in err_msg:
                if attempt < max_retries - 1:
                    print(f"Embedding Quota hit. Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
                    wait_time *= 2
                    continue
            raise e

async def safe_embed_documents(texts: List[str]) -> List[List[float]]:
    embeddings = get_embeddings()
    max_retries = 5
    wait_time = 15
    for attempt in range(max_retries):
        try:
            return await run_in_threadpool(embeddings.embed_documents, texts)
        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "resource_exhausted" in err_msg:
                if attempt < max_retries - 1:
                    print(f"Batch Embedding Quota hit. Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
                    wait_time *= 2
                    continue
            raise e

async def generate_chat_title(message: str) -> str:
    llm = get_llm()
    prompt = PromptTemplate(
        template="Generate a 3-word title for this: {message}. Return ONLY the title.",
        input_variables=["message"]
    )
    try:
        result = await (prompt | llm).ainvoke({"message": message[:100]})
        title = str(result.content).strip().strip('"').title()
        log_usage("generate_title", {"estimated_input": math.ceil(len(message)/4)}, title)
        return title
    except:
        return message[:30] + "..."


DECOMPOSITION_PROMPT = PromptTemplate(
    template="""DEEP QUERY ANALYSIS & DECOMPOSITION:
    Analyze the user query. It may be a full question or just a keyword/topic.
    
    1. IDENTIFY ENTITIES: Who/What are the participants?
    2. IDENTIFY INTENT: Is it asking for a definition, a comparison, a process, or just general information? 
       (If it's just a keyword like 'Haritaki Powder', the intent is to define it and find its properties/uses).
    3. SCOPE: What domain does this belong to?
    
    Generate 2-3 distinct search queries focusing on:
    - The literal match and formal definition.
    - Defining characteristics, literal meanings, and primary functions.
    - Synonyms or related technical terms that might appear in the documentation.
    
    Doc list: {doc_list}
    User Query: {question}
    
    Output Format:
    Analysis: [Brief breakdown]
    Queries:
    - [Query 1]
    - [Query 2]
    ...""",
    input_variables=["question", "doc_list"]
)

async def decompose_query(query: str, accessible_files: list = []) -> list:
    llm = get_llm()
    doc_list = ", ".join(accessible_files) if accessible_files else "None"
    
    try:
        result = await (DECOMPOSITION_PROMPT | llm).ainvoke({"question": query, "doc_list": doc_list})
        content = str(result.content)
        
        # Parse queries from LLM output
        queries = []
        lines = content.split("\n")
        in_queries_section = False
        for line in lines:
            if "Queries:" in line:
                in_queries_section = True
                continue
            if in_queries_section and line.strip().startswith("-"):
                q_text = line.strip("- ").strip()
                if q_text:
                    queries.append(q_text)
        
        log_usage("query_analysis", {"estimated_input": math.ceil(len(query)/4)}, content)
        return queries if queries else [query]
    except Exception as e:
        print(f"Query decomposition failed: {e}")
        return [query]

