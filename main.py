"""
================================================================================
Intelligent Legal Document Answering - Terminal Execution Mode (CLI)
BTech Capstone / College AI Project
--------------------------------------------------------------------------------
Execute directly in your terminal / VS Code console - No localhost URL needed!
Pipeline: Legal PDF -> PyPDF -> Text Cleaning -> Chunking ->
          SentenceTransformers (all-MiniLM-L6-v2) -> ChromaDB ->
          Query Retrieval -> LLM (via requests) -> Answer & Page-Numbered Sources
================================================================================
"""

import os
import sys
import re
import types
import importlib.machinery
from typing import List, Dict, Any, Optional, MutableSequence
from unittest.mock import MagicMock

# -----------------------------------------------------------------------------
# Windows AppLocker / WDAC Environment Compatibility Shim
# -----------------------------------------------------------------------------
class AutoMockModule(types.ModuleType):
    __version__: str = "1.5.0"
    __path__: MutableSequence[str] = []
    __spec__: Any = None

    def __getattr__(self, name: str) -> Any:
        m = MagicMock()
        setattr(self, name, m)
        return m

if 'sklearn' not in sys.modules:
    mock_sklearn = AutoMockModule('sklearn')
    mock_sklearn.__spec__ = importlib.machinery.ModuleSpec('sklearn', None)
    mock_sklearn.__version__ = '1.5.0'
    mock_sklearn.__path__ = []
    sys.modules['sklearn'] = mock_sklearn

    for sub in ['metrics', 'metrics.pairwise', 'utils', 'utils._openmp_helpers', 'base', 'preprocessing', 'feature_extraction', 'linear_model', 'cluster', 'neighbors']:
        m = AutoMockModule('sklearn.' + sub)
        m.__spec__ = importlib.machinery.ModuleSpec('sklearn.' + sub, None)
        m.__path__ = []
        sys.modules['sklearn.' + sub] = m
        setattr(mock_sklearn, sub.split('.')[-1], m)

from dotenv import load_dotenv
import requests
from pypdf import PdfReader
# ChromaDB 0.5.23 predates stricter override checks added by newer overrides releases.
try:
    import overrides.enforce as _overrides_enforce
    _overrides_enforce.EnforceOverridesMeta._check_if_overrides_without_overrides_decorator = staticmethod(lambda name, value, bases: None)
except ImportError:
    pass

import chromadb
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel, Field

# -----------------------------------------------------------------------------
# 1. Environment & Setup
# -----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)

CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "legal_documents"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ANSI Terminal Colors
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"
DIM = "\033[2m"

# -----------------------------------------------------------------------------
# 2. Pydantic Models for Structured Data
# -----------------------------------------------------------------------------
class DocumentChunk(BaseModel):
    id: str = Field(description="Unique identifier for the chunk")
    text: str = Field(description="Extracted and cleaned chunk text content")
    page: int = Field(description="1-indexed source document page number")
    chunk_number: int = Field(description="Sequential chunk number within document")
    source: str = Field(description="Filename of the source document")

class RetrievedSource(BaseModel):
    id: str
    text: str
    page: int
    chunk: int
    source: str
    distance: float

# -----------------------------------------------------------------------------
# 3. PDF Processing & Text Cleaning
# -----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def extract_text_from_pdf_file(pdf_path: str) -> Dict[str, Any]:
    if not os.path.exists(pdf_path):
        return {"success": False, "error": f"File not found: '{pdf_path}'", "pages": []}
    
    file_size = os.path.getsize(pdf_path)
    if file_size == 0:
        return {"success": False, "error": "The PDF file is empty (0 bytes).", "pages": []}

    try:
        reader = PdfReader(pdf_path)
        num_pages = len(reader.pages)
        if num_pages == 0:
            return {"success": False, "error": "The PDF contains 0 pages.", "pages": []}

        pages_data = []
        total_text_length = 0
        for idx, page in enumerate(reader.pages):
            page_number = idx + 1
            raw_text = page.extract_text() or ""
            cleaned = clean_text(raw_text)
            pages_data.append({"page": page_number, "text": cleaned})
            total_text_length += len(cleaned)

        if total_text_length == 0:
            return {
                "success": False,
                "error": "No selectable text could be extracted. The document may be a scanned image.",
                "pages": []
            }

        return {"success": True, "error": None, "total_pages": num_pages, "pages": pages_data}
    except Exception as e:
        return {"success": False, "error": f"Failed to read PDF: {str(e)}", "pages": []}

def chunk_document(
    pages_data: List[Dict[str, Any]],
    source_name: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> List[DocumentChunk]:
    chunks: List[DocumentChunk] = []
    total_chunk_counter = 0

    for page_item in pages_data:
        page_num = page_item["page"]
        text = page_item["text"]
        if not text:
            continue

        text_len = len(text)
        if text_len <= chunk_size:
            total_chunk_counter += 1
            chunk_id = f"{source_name}_p{page_num}_c{total_chunk_counter}"
            chunks.append(DocumentChunk(
                id=chunk_id,
                text=text,
                page=page_num,
                chunk_number=total_chunk_counter,
                source=source_name
            ))
        else:
            start = 0
            stride = chunk_size - overlap
            while start < text_len:
                end = min(start + chunk_size, text_len)
                chunk_str = text[start:end].strip()
                if len(chunk_str) >= 30:
                    total_chunk_counter += 1
                    chunk_id = f"{source_name}_p{page_num}_c{total_chunk_counter}"
                    chunks.append(DocumentChunk(
                        id=chunk_id,
                        text=chunk_str,
                        page=page_num,
                        chunk_number=total_chunk_counter,
                        source=source_name
                    ))
                if end == text_len:
                    break
                start += stride

    return chunks

# -----------------------------------------------------------------------------
# 4. Embeddings & ChromaDB
# -----------------------------------------------------------------------------
def load_model() -> SentenceTransformer:
    print(f"{DIM}Loading SentenceTransformer ('{EMBEDDING_MODEL_NAME}')...{RESET}", end="", flush=True)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print(f" {GREEN}Done!{RESET}")
    return model

def get_chroma_collection():
    os.makedirs(CHROMA_PATH, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Intelligent Legal Document RAG Collection"}
    )

def index_chunks(collection, chunks: List[DocumentChunk], model: SentenceTransformer):
    texts = [c.text for c in chunks]
    ids = [c.id for c in chunks]
    metadatas = [{"source": c.source, "page": int(c.page), "chunk": int(c.chunk_number)} for c in chunks]
    
    print(f"{DIM}Generating embeddings for {len(chunks)} chunks...{RESET}", end="", flush=True)
    embeddings = model.encode(texts, show_progress_bar=False).tolist()
    print(f" {GREEN}Done!{RESET}")
    
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

def retrieve_chunks(collection, question: str, model: SentenceTransformer, top_k: int = 5, source_name: Optional[str] = None) -> List[RetrievedSource]:
    q_embedding = model.encode(question).tolist()
    where_filter = {"source": source_name} if source_name else None

    query_results = collection.query(
        query_embeddings=[q_embedding],
        n_results=top_k,
        where=where_filter
    )

    retrieved: List[RetrievedSource] = []
    if query_results and "documents" in query_results and query_results["documents"]:
        docs = query_results["documents"][0]
        metas = query_results["metadatas"][0] if "metadatas" in query_results else [{}] * len(docs)
        distances = query_results["distances"][0] if "distances" in query_results else [0.0] * len(docs)
        ids = query_results["ids"][0] if "ids" in query_results else [""] * len(docs)

        for doc_text, meta, dist, cid in zip(docs, metas, distances, ids):
            retrieved.append(RetrievedSource(
                id=cid,
                text=doc_text,
                page=meta.get("page", 1),
                chunk=meta.get("chunk", 1),
                source=meta.get("source", "Document"),
                distance=dist
            ))
    return retrieved

# -----------------------------------------------------------------------------
# 5. LLM Answer Generation via Requests
# -----------------------------------------------------------------------------
def generate_answer(
    question: str,
    context_chunks: List[RetrievedSource],
    api_key: str,
    api_url: str = "https://api.groq.com/openai/v1/chat/completions",
    model_name: str = "llama-3.1-8b-instant"
) -> Dict[str, Any]:
    if not api_key or api_key.strip() in ("", "your_api_key_here"):
        return {
            "success": False,
            "error_type": "MISSING_API_KEY",
            "error": "No LLM API key provided in .env or input."
        }

    formatted_context = ""
    for idx, c in enumerate(context_chunks, 1):
        formatted_context += (
            f"--- [EXCERPT {idx}] (Document: '{c.source}', Page: {c.page}, Chunk: #{c.chunk}) ---\n"
            f"{c.text}\n\n"
        )

    system_instruction = (
        "You are an expert AI Legal Document Assistant built for educational document analysis. "
        "Your task is to answer user questions based STRICTLY and ONLY on the provided legal excerpts.\n\n"
        "STRICT COMPLIANCE RULES:\n"
        "1. Answer ONLY using information directly stated in the provided excerpts.\n"
        "2. Do NOT invent, assume, extrapolate, or introduce outside knowledge or facts.\n"
        "3. If the answer cannot be determined from the provided excerpts, reply EXACTLY with:\n"
        "   'The answer was not found in the uploaded document.'\n"
        "4. Explain any legal terminology or jargon in simple, beginner-friendly terms.\n"
        "5. Always reference specific page numbers when citing clauses or facts (e.g., 'According to Page 2...').\n"
        "6. Do NOT provide personalized legal advice, and do NOT state or imply that you are acting as an attorney.\n"
        "7. Format your answer with clear, structured bullet points or paragraphs for maximum readability."
    )

    user_prompt = (
        f"RETRIEVED LEGAL CONTEXT:\n"
        f"{formatted_context}\n"
        f"USER QUESTION:\n"
        f"{question}\n\n"
        f"Please provide an accurate, clear answer adhering strictly to the compliance rules."
    )

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.1,
        "max_tokens": 1200
    }

    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=45)
        if response.status_code == 200:
            data = response.json()
            if "choices" in data and len(data["choices"]) > 0:
                return {"success": True, "answer": data["choices"][0]["message"]["content"].strip()}
            return {"success": False, "error": "Empty choices list from LLM API."}
        elif response.status_code == 401:
            return {"success": False, "error": "401 Unauthorized: Invalid API Key."}
        elif response.status_code == 429:
            return {"success": False, "error": "429 Rate Limit Exceeded."}
        else:
            return {"success": False, "error": f"API HTTP Error {response.status_code}: {response.text[:200]}"}
    except requests.exceptions.Timeout:
        return {"success": False, "error": "Request timed out (45s)."}
    except requests.exceptions.ConnectionError:
        return {"success": False, "error": "Connection error to LLM API endpoint."}
    except Exception as e:
        return {"success": False, "error": str(e)}

# -----------------------------------------------------------------------------
# 6. Interactive Terminal Main Loop
# -----------------------------------------------------------------------------
EXAMPLE_QUESTIONS = [
    "What is this agreement about?",
    "What are the responsibilities of the parties?",
    "What are the termination conditions?",
    "What happens if the agreement is breached?",
    "What is the duration of this agreement?",
    "What are the important obligations?",
    "Are there any penalties mentioned in the document?"
]

def print_banner():
    print(f"\n{CYAN}{BOLD}================================================================================{RESET}")
    print(f"{CYAN}{BOLD}   ⚖️  INTELLIGENT LEGAL DOCUMENT ANSWERING - TERMINAL EXECUTION (CLI)         {RESET}")
    print(f"{CYAN}{BOLD}================================================================================{RESET}")
    print(f"{YELLOW}⚠️  Educational document analysis tool only. Does not provide legal advice.{RESET}\n")

def main():
    print_banner()

    # Model & Vector DB
    model = load_model()
    collection = get_chroma_collection()

    # Document Selection
    default_pdf = os.path.join(BASE_DIR, "documents", "Sample_Service_and_NDA_Agreement.pdf")
    print(f"\n{BOLD}Select Legal PDF Document:{RESET}")
    print(f"Press {GREEN}[Enter]{RESET} to use default sample contract:")
    print(f"  {DIM}{default_pdf}{RESET}")
    user_pdf_input = input(f"{CYAN}PDF path (or press Enter): {RESET}").strip()

    if not user_pdf_input:
        chosen_pdf = default_pdf
    else:
        chosen_pdf = user_pdf_input.strip('"\'')

    doc_filename = os.path.basename(chosen_pdf)
    print(f"\n{CYAN}Processing '{doc_filename}'...{RESET}")

    # Extract
    ext_result = extract_text_from_pdf_file(chosen_pdf)
    if not ext_result["success"]:
        print(f"{RED}❌ Error: {ext_result['error']}{RESET}")
        return

    pages = ext_result["pages"]
    print(f"  {GREEN}✔{RESET} Extracted text from {ext_result['total_pages']} pages.")

    # Chunk
    chunks = chunk_document(pages, doc_filename, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"  {GREEN}✔{RESET} Created {len(chunks)} chunks with preserved page numbers.")

    # Index
    index_chunks(collection, chunks, model)
    print(f"  {GREEN}✔{RESET} Stored in ChromaDB vector database. Ready for queries!\n")

    # API Key from .env
    api_key = os.getenv("LLM_API_KEY", "")
    api_url = os.getenv("LLM_API_URL", "https://api.groq.com/openai/v1/chat/completions")
    model_name = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")

    if api_key and api_key != "your_api_key_here":
        print(f"{GREEN}✔ LLM API Key detected in .env ({model_name}){RESET}")
    else:
        print(f"{YELLOW}ℹ Note: No active LLM API key in .env. RAG semantic retrieval will display relevant sections directly!{RESET}")

    # Interactive Loop
    while True:
        print(f"\n{CYAN}{BOLD}--------------------------------------------------------------------------------{RESET}")
        print(f"{BOLD}💡 Example Questions (Type 1-7 or enter your own question):{RESET}")
        for idx, eq in enumerate(EXAMPLE_QUESTIONS, 1):
            print(f"  {YELLOW}[{idx}]{RESET} {eq}")
        print(f"  {DIM}[exit] Type 'exit' or 'q' to quit{RESET}")
        print(f"{CYAN}--------------------------------------------------------------------------------{RESET}")

        user_input = input(f"\n{BOLD}Enter your question: {RESET}").strip()

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print(f"\n{GREEN}Goodbye! ⚖️{RESET}")
            break

        # Check if user picked an example number
        if user_input.isdigit() and 1 <= int(user_input) <= len(EXAMPLE_QUESTIONS):
            question = EXAMPLE_QUESTIONS[int(user_input) - 1]
            print(f"\n{CYAN}Selected question:{RESET} {BOLD}{question}{RESET}")
        else:
            question = user_input

        # Retrieve
        print(f"\n{DIM}🔍 Searching ChromaDB for top 5 relevant sections...{RESET}")
        retrieved = retrieve_chunks(collection, question, model, top_k=5, source_name=doc_filename)

        if not retrieved:
            print(f"{RED}No relevant sections found in document.{RESET}")
            continue

        # Generate or synthesize answer
        if api_key and api_key != "your_api_key_here":
            print(f"{DIM}🤖 Querying LLM via HTTP requests...{RESET}")
            res = generate_answer(question, retrieved, api_key, api_url, model_name)
            if res["success"]:
                print(f"\n{GREEN}{BOLD}📝 ANSWER:{RESET}")
                print(f"{res['answer']}")
            else:
                print(f"\n{RED}LLM Error: {res['error']}{RESET}")
        else:
            print(f"\n{GREEN}{BOLD}📝 RETRIEVED LEGAL SECTIONS (Semantic Search Result):{RESET}")
            print(f"{YELLOW}Top match found on Page {retrieved[0].page}:{RESET}\n")
            print(f"\"{retrieved[0].text[:400]}...\"")
            print(f"\n{DIM}(Configure LLM_API_KEY in .env to get full natural language synthesis){RESET}")

        # Display Sources
        print(f"\n{BOLD}📚 SOURCES ({len(retrieved)} relevant chunks retrieved):{RESET}")
        for i, src in enumerate(retrieved, 1):
            print(f"  {CYAN}Source #{i}{RESET} -> {BOLD}Page {src.page}{RESET} | Chunk #{src.chunk} | Distance: {src.distance:.4f}")
            preview = src.text.replace('\n', ' ')
            if len(preview) > 130:
                preview = preview[:130] + "..."
            print(f"    {DIM}\"{preview}\"{RESET}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Execution interrupted. Exiting.{RESET}")
