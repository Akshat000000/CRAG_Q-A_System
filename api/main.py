from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import traceback
from fastapi.responses import StreamingResponse
from backend.utils import generate_chat_title
from backend.pdf_read import process_and_store_pdf
from backend.supabase_client import supabase

class SessionCreate(BaseModel):
    title: str

class MessageCreate(BaseModel):
    role: str
    content: str

class ProcessResponse(BaseModel):
    filename: str
    chunks: int
    message: str

class TitleRequest(BaseModel):
    message: str

class ChatRequest(BaseModel):
    query: str
    history: List[dict]
    accessible_files: List[str]

app = FastAPI(title="AI Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "AI Agent Backend is running"}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/upload", response_model=ProcessResponse)
async def upload_pdf(
    session_id: Optional[str] = None, 
    files: List[UploadFile] = File(...)
):
    client = supabase
    errors = []
    
    async def ensure_in_bucket(file: UploadFile, content: bytes):
        try:
            supabase.storage.from_("pdfs").upload(
                path=file.filename,
                file=content,
                file_options={"content-type": "application/pdf"}
            )
            print(f"File uploaded to bucket: {file.filename}")
        except Exception as e:
            if "already exists" not in str(e).lower():
                print(f"Storage upload error: {e}")

    async def process_single_file(file: UploadFile, content: bytes = None):
        if not file.filename.endswith(".pdf"):
            return 0
        try:
            return await process_and_store_pdf(file, content)
        except Exception as e:
            errors.append(str(e))
            return 0

    total_chunks = 0
    processed_count = 0
    
    for file in files:
        content = await file.read()
        await ensure_in_bucket(file, content)

        existing = client.table("documents").select("id", count="exact").filter("metadata->>source", "eq", file.filename).limit(1).execute()
        
        if existing.count and existing.count > 0:
            chunks = existing.count
            print(f"Skipping indexing for {file.filename}: Already exists in database.")
        else:
            chunks = await process_single_file(file, content)
            
        if chunks > 0:
            total_chunks += chunks
            processed_count += 1
            if session_id:
                try:
                    client.table("session_documents").upsert({
                        "session_id": session_id,
                        "filename": file.filename
                    }).execute()
                except Exception as e:
                    print(f"Error mapping {file.filename}: {e}")
            
    if processed_count == 0:
         raise HTTPException(status_code=400, detail=f"No valid PDFs. Errors: {'; '.join(errors)}")
    
    return {
        "filename": f"{processed_count} files",
        "chunks": total_chunks,
        "message": "Files indexed successfully"
    }

@app.get("/sessions")
def get_sessions():
    response = supabase.table("chat_sessions").select("*").order("created_at", desc=True).execute()
    return response.data

@app.post("/sessions")
def create_session(session: SessionCreate):
    try:
        response = supabase.table("chat_sessions").insert({"title": session.title}).execute()
        return response.data[0] if response.data else None
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str):
    try:
        response = supabase.table("chat_messages").select("*").eq("session_id", session_id).order("created_at", desc=False).execute()
        return response.data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/sessions/{session_id}/messages")
def add_message(session_id: str, message: MessageCreate):
    response = supabase.table("chat_messages").insert({
        "session_id": session_id,
        "role": message.role,
        "content": message.content
    }).execute()
    return response.data[0] if response.data else None

@app.patch("/sessions/{session_id}")
def update_session(session_id: str, session: SessionCreate):
    response = supabase.table("chat_sessions").update({"title": session.title}).eq("id", session_id).execute()
    return response.data[0] if response.data else None

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    try:
        supabase.table("chat_sessions").delete().eq("id", session_id).execute()
        return {"message": "Success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}/files")
def get_session_files(session_id: str):
    try:
        response = supabase.table("session_documents").select("filename").eq("session_id", session_id).execute()
        return [f["filename"] for f in response.data] if response.data else []
    except:
        return []

@app.post("/generate-title")
async def generate_title(request: TitleRequest):
    try:
        title = await generate_chat_title(request.message)
        return {"title": title}
    except:
        return {"title": request.message[:30] + "..."}


@app.post("/chat/crag")
async def chat_crag(request: ChatRequest):
    async def stream_generator():
        try:
            from backend.crag.pipeline import answer_question as crag_answer
            async for chunk in crag_answer(request.query, request.history, request.accessible_files):
                yield chunk
        except Exception as e:
            error_msg = f"\n[System Error: {str(e)}]"
            print(f"Error in CRAG stream: {traceback.format_exc()}")
            yield error_msg

    return StreamingResponse(stream_generator(), media_type="text/plain")

