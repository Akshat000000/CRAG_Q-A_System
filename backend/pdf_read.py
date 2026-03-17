import io
import math
import pypdf
import asyncio
from fastapi import UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.supabase_client import supabase
from backend.utils import get_embeddings, safe_embed_documents

async def process_and_store_pdf(file: UploadFile, content: bytes = None) -> int:
    if content is None:
        content = await file.read()
    
    text = ""
    pdf_reader = pypdf.PdfReader(io.BytesIO(content))
    import re
    for page in pdf_reader.pages:
        page_text = page.extract_text() or ""
        page_text = page_text.replace('\x00', '*')
        page_text = re.sub(r'\n\s*\n', '\n\n', page_text)
        page_text = re.sub(r' +', ' ', page_text)
        text += page_text + "\n"
        
    if not text.strip():
        raise ValueError("No text found in PDF")

    # Divide content into overlaps
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)

    vectors = []
    
                                                              
    embed_batch_size = 16
    total_embed_batches = math.ceil(len(chunks) / embed_batch_size)
    
    for i in range(0, len(chunks), embed_batch_size):
        batch_chunks = chunks[i : i + embed_batch_size]
        
        try:
            batch_vectors = await safe_embed_documents(batch_chunks)
            vectors.extend(batch_vectors)
            print(f"Generated embeddings for batch {i//embed_batch_size + 1}/{total_embed_batches}")
        except Exception as e:
            print(f"Failed to embed batch: {e}")
            raise e
            
        await asyncio.sleep(0.5)

    data_to_insert = []
    # Prepare for vector database
    for chunk, vector in zip(chunks, vectors):
        data = {
            "content": chunk,
            "metadata": {"source": file.filename},
            "embedding": vector
        }
        data_to_insert.append(data)

    batch_size = 50
    total_inserted = 0
    total_batches = math.ceil(len(data_to_insert) / batch_size)
    
    client = supabase 
    for i in range(0, len(data_to_insert), batch_size):
        batch = data_to_insert[i : i + batch_size]
        try:
            response = await run_in_threadpool(lambda: client.table("documents").insert(batch).execute())
            if response.data:
                total_inserted += len(response.data)
            else:
                print(f"Batch {i//batch_size + 1}/{total_batches}: No data returned.")
        except Exception as e:
            print(f"Error inserting batch {i//batch_size + 1}: {e}")
            raise e
            
    return total_inserted
