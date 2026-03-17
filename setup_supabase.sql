-- Enable the pgvector extension to work with embeddings
create extension if not exists vector;

-- DOCUMENTS Table: Stores vectorized PDF chunks
create table if not exists documents (
  id bigserial primary key,
  content text,
  metadata jsonb,
  embedding vector(768)
);

-- CHAT_SESSIONS Table: Organizes chat conversations
create table if not exists chat_sessions (
  id uuid primary key default gen_random_uuid(),
  title text not null,
  created_at timestamp with time zone default now()
);

-- CHAT_MESSAGES Table: Stores individual messages within a session
create table if not exists chat_messages (
  id bigserial primary key,
  session_id uuid references chat_sessions(id) on delete cascade,
  role text not null, 
  content text not null,
  created_at timestamp with time zone default now()
);

-- SESSION_DOCUMENTS Table: Maps uploaded files to specific chat sessions
create table if not exists session_documents (
  session_id uuid references chat_sessions(id) on delete cascade,
  filename text,
  primary key (session_id, filename)
);

-- MATCH_DOCUMENTS Function: Performs vector similarity search with source filtering
create or replace function match_documents (
  query_embedding vector(768),
  match_threshold float,
  match_count int,
  allowed_sources text[] default null
)
returns table (
  id bigint,
  content text,
  metadata jsonb,
  similarity float
)
language plpgsql
as $$
begin
  return query
  select
    documents.id,
    documents.content,
    documents.metadata,
    1 - (documents.embedding <=> query_embedding) as similarity
  from documents
  where 1 - (documents.embedding <=> query_embedding) > match_threshold
    and (allowed_sources is null or (documents.metadata->>'source') = any(allowed_sources))
  order by documents.embedding <=> query_embedding
  limit match_count;
end;
$$;
