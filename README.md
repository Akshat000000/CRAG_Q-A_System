# AI Agent for Q&A (CRAG)

A powerful document-based Q&A system that utilizes Corrective Retrieval-Augmented Generation (CRAG) to provide accurate answers based on uploaded PDF documents.

## Features

- **Document Processing**: Upload and process PDF documents with automatic chunking and indexing.
- **CRAG Pipeline**: Implements Corrective RAG which includes:
  - **Query Decomposition**: Breaks down complex queries into smaller sub-queries for better retrieval.
  - **Retrieval Grading**: Evaluates the relevance of retrieved documents.
  - **Fallback Search**: Performs additional searches if the initial retrieval is deemed insufficient.
- **FastAPI Backend**: Robust API for handling document uploads, chat sessions, and AI processing.
- **Streamlit Frontend**: Sleek, responsive user interface for chatting and managing documents.
- **Supabase Integration**: Uses Supabase for vector storage, document metadata, and chat history.

## Project Structure

```text
├── api/                # FastAPI backend implementation
│   └── main.py         # Main API routes
├── backend/            # Core logic and utilities
│   ├── crag/           # Corrective RAG pipeline
│   ├── supabase_client.py # Database configuration
│   └── utils.py        # Helper functions and LLM setup
├── frontend/           # Streamlit application
│   └── app.py          # UI and client-side logic
├── requirements.txt    # Python dependencies
└── setup_supabase.sql  # SQL script for database initialization
```

## Setup Instructions

### 1. Prerequisites
- Python 3.10+
- Supabase account and project
- LLM API keys (configured in `.env`)

### 2. Environment Variables
Create a `.env` file in the root directory with the following:
```env
SUPABASE_URL=your_supabase_url
SUPABASE_KEY=your_supabase_service_role_key
SUPABASE_STORAGE_URL=your_storage_bucket_url
BACKEND_URL=http://localhost:8000
OPENAI_API_KEY=your_openai_api_key (or other LLM provider keys)
```

### 3. Database Setup
Run the provided `setup_supabase.sql` in your Supabase SQL Editor to create necessary tables, functions, and indexes.

### 4. Installation
```bash
# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 5. Running the Application
```bash
# Start the Backend (from project root)
uvicorn api.main:app --reload

# Start the Frontend (in a new terminal)
streamlit run frontend/app.py
```

## How It Works

1. **Upload**: User uploads a PDF via the Streamlit interface.
2. **Indexing**: The backend extracts text, chunks it, and generates embeddings which are stored in Supabase.
3. **Query**: When a user asks a question, the CRAG pipeline:
   - Identifies the intent and decomposes the query.
   - Retrieves relevant document chunks.
   - Grades the retrieval; if it's inadequate, it attempts a fallback search.
   - Generates a final answer using the filtered context and streams it back to the user.
