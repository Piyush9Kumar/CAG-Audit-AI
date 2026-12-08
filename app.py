import os
import io
import json
import logging
import groq#type: ignore
import time
import groq
import sqlite3
import logging
import threading
from typing import List, Dict, Any
from urllib.parse import unquote

from flask import Flask, render_template, request, jsonify, send_file#type: ignore
from werkzeug.utils import secure_filename#type: ignore
import pdfplumber#type: ignore
import torch#type: ignore
from sentence_transformers import SentenceTransformer#type: ignore
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct#type: ignore
from dotenv import load_dotenv#type: ignore
from groq import Groq#type: ignore
import logging
# ============================================================
# 1. ENVIRONMENT & LOGGING
# ============================================================
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ============================================================
# 2. CONFIGURATION
# ============================================================
UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "uploaded_files")
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_db")
REGISTRY_DB = os.getenv("REGISTRY_DB", "document_registry.db")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
OVERLAP = int(os.getenv("OVERLAP", "200"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", "50_000_000"))
ALLOWED_EXTENSIONS = set(os.getenv("ALLOWED_EXTENSIONS", "pdf docx doc xlsx xls csv txt").split())

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
if not GROQ_API_KEY:
    logger.error("❌ GROQ_API_KEY not set!")
    raise ValueError("GROQ_API_KEY is required.")

# Guaranteed active Groq Model
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama-3.3-70b-versatile")
LLM_MODEL_NAME = "llama-3.1-8b-instant"
# ============================================================
# 3. FLASK APP & FOLDERS
# ============================================================
app = Flask(__name__)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(QDRANT_PATH, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

# ============================================================
# 4. GROQ CLIENT INITIALIZATION
# ============================================================
try:
    groq_client = Groq(api_key=GROQ_API_KEY)
    logger.info("✅ Groq client initialized successfully.")
except Exception as e:
    logger.error(f"❌ Failed to initialize Groq client: {e}")
    raise

# ============================================================
# 5. DEVICE & EMBEDDING MODEL
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device.upper()}")

MODEL_NAME = "BAAI/bge-small-en-v1.5"
logger.info(f"Loading embedding model: {MODEL_NAME} ...")
embedding_model = SentenceTransformer(MODEL_NAME, device=device)
EMBEDDING_DIM = 384
logger.info("✅ Embedding model loaded.")

# ============================================================
# 6. QDRANT CLIENT (Thread-Safe)
# ============================================================
COLLECTION_NAME = "audit_documents_qdrant"
_qdrant_client = None
_qdrant_lock = threading.Lock()

def get_qdrant_client():
    global _qdrant_client
    if _qdrant_client is None:
        with _qdrant_lock:
            if _qdrant_client is None:
                _qdrant_client = QdrantClient(path=QDRANT_PATH)
                if not _qdrant_client.collection_exists(COLLECTION_NAME):
                    _qdrant_client.create_collection(
                        collection_name=COLLECTION_NAME,
                        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
                    )
                    logger.info("Qdrant collection created.")
                logger.info("Qdrant client initialised.")
    return _qdrant_client

@app.teardown_appcontext
def close_qdrant(exception=None):
    global _qdrant_client
    if _qdrant_client is not None:
        try:
            if hasattr(_qdrant_client, "close"):
                _qdrant_client.close()
        except Exception as e:
            logger.warning(f"Error closing Qdrant client: {e}")
        _qdrant_client = None

# ============================================================
# 7. SQLITE REGISTRY (Thread-Safe)
# ============================================================
registry_lock = threading.Lock()

def init_sqlite_db():
    conn = sqlite3.connect(REGISTRY_DB)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS indexed_files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE,
            chunk_count INTEGER,
            upload_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

init_sqlite_db()

def get_indexed_files_from_db():
    conn = sqlite3.connect(REGISTRY_DB)
    cursor = conn.cursor()
    cursor.execute("SELECT filename FROM indexed_files")
    files = {row[0] for row in cursor.fetchall()}
    conn.close()
    return files

def register_indexed_file(filename, chunk_count):
    with registry_lock:
        conn = sqlite3.connect(REGISTRY_DB)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO indexed_files (filename, chunk_count) VALUES (?, ?)",
            (filename, chunk_count)
        )
        conn.commit()
        conn.close()

indexed_files_registry = get_indexed_files_from_db()
logger.info(f"Loaded {len(indexed_files_registry)} already indexed files from registry.")

def sync_indexed_files_registry():
    qdrant = get_qdrant_client()
    file_chunk_counts = {}
    offset = None

    while True:
        points, offset = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=["file"],
            with_vectors=False
        )
        for point in points:
            filename = (point.payload or {}).get("file")
            if filename:
                file_chunk_counts[filename] = file_chunk_counts.get(filename, 0) + 1
        if offset is None:
            break

    with registry_lock:
        conn = sqlite3.connect(REGISTRY_DB)
        cursor = conn.cursor()
        cursor.execute("SELECT filename FROM indexed_files")
        existing_filenames = {row[0] for row in cursor.fetchall()}

        for filename in existing_filenames - file_chunk_counts.keys():
            cursor.execute("DELETE FROM indexed_files WHERE filename = ?", (filename,))

        for filename, chunk_count in file_chunk_counts.items():
            cursor.execute(
                "UPDATE indexed_files SET chunk_count = ? WHERE filename = ?",
                (chunk_count, filename)
            )
            if cursor.rowcount == 0:
                cursor.execute(
                    "INSERT INTO indexed_files (filename, chunk_count) VALUES (?, ?)",
                    (filename, chunk_count)
                )

        conn.commit()
        conn.close()

    indexed_files_registry.clear()
    indexed_files_registry.update(file_chunk_counts)
    logger.info(
        "Reconciled indexed-file registry with Qdrant: %d file(s), %d chunk(s).",
        len(file_chunk_counts),
        sum(file_chunk_counts.values())
    )

sync_indexed_files_registry()

# ============================================================
# 8. LLM CALLER (Fixed Function Signature)
# ============================================================





# def call_llm(sys_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 1500) -> str:
#     sys_prompt = sys_prompt[:4000]
#     user_prompt = user_prompt[:12000]

#     try:
#         # Step 1: Groq ke live active models ki list layen
#         all_models = [m.id for m in groq_client.models.list().data]
        
#         # Step 2: Incompatible/Audio models ko exclude karke sirf valid text LLMs chunen
#         valid_chat_models = [
#             m for m in all_models 
#             if not any(x in m.lower() for x in ["whisper", "orpheus", "safetensors", "guard", "vision", "embed"])
#         ]
        
#         if not valid_chat_models:
#             raise Exception("No valid text chat model found in account.")

#     except Exception as e:
#         logging.error(f"Failed to fetch dynamic models: {e}")
#         return "Error: Unable to fetch active models."

#     # Step 3: Available models me bar-bar try karein jab tak response na mil jaye
#     for model_name in valid_chat_models:
#         try:
#             completion = groq_client.chat.completions.create(
#                 model=model_name,
#                 messages=[
#                     {"role": "system", "content": sys_prompt},
#                     {"role": "user", "content": user_prompt}
#                 ],
#                 temperature=temperature,
#                 max_tokens=max_tokens
#             )
#             logging.info(f"Successfully answered using model: {model_name}")
#             return completion.choices[0].message.content.strip()
#         except Exception as err:
#             logging.warning(f"Model '{model_name}' skipped: {err}")
#             continue

#     return "Error: All available LLM models failed to process request."

























def call_llm(sys_prompt: str, user_prompt: str, temperature: float = 0.3, max_tokens: int = 3500) -> str:
    formatting_instructions = """
   CRITICAL AUDIT RESPONSE FORMATTING INSTRUCTIONS:
    Structure every audit answer strictly using the following sections:

    **Executive Summary**
    Provide a 2-3 sentence overview highlighting the audit observation, total financial impact (in Rs. Crore), and primary cause.

    **Venture & Consortium Structure**
    * Use bullet points to detail Project Name, awarded year, and scheme (e.g., NELP-V).
    * List Consortium Partners with their exact share percentage (e.g., NTPC Ltd., Operator details).
    * State the exact operational or technical failure reasons.

    **Financial Breakdown of Infructuous Expenditure**
    Present all financial figures, component names, and total amounts strictly in a Markdown Table:
    | Expenditure Component | Amount (Rs. in Crore) |
    |---|---|
    | Component Name | Amount |
    | **Total Infructuous Expenditure** | **Total Amount** |

    **Management Reply & Audit Resolution Status**
    * List key management justifications (e.g., Fuel security intent, No partner default contribution).
    * Detail accounting treatment (e.g., Contingent liability, MoPNG waiver status).
    * State the final resolution status (e.g., ACM minutes date, BoD annual reporting mandate).
    """
    enhanced_sys_prompt = (
        sys_prompt[:6000] + 
        formatting_instructions
    )
    
    # Context window safe ceiling (~25,000 characters)
    user_prompt = user_prompt[:25000]

    try:
        all_models = [m.id for m in groq_client.models.list().data]
        
        # Exclude non-text/audio/guard models
        valid_chat_models = [
            m for m in all_models 
            if not any(x in m.lower() for x in ["whisper", "orpheus", "safetensors", "guard", "vision", "embed", "allam"])
        ]
        
        if not valid_chat_models:
            raise Exception("No valid text chat model found.")

    except Exception as e:
        logging.error(f"Failed to fetch dynamic models: {e}")
        return "Error: Unable to fetch active models."

    for model_name in valid_chat_models:
        try:
            completion = groq_client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": enhanced_sys_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens  # Token limit 3500 tak raise kar di hai
            )
            logging.info(f"Successfully answered using model: {model_name}")
            return completion.choices[0].message.content.strip()#type: ignore
        except Exception as err:
            logging.warning(f"Model '{model_name}' skipped: {err}")
            continue

    return "Error: All available LLM models failed to process request."












# ============================================================
# 9. TEXT CHUNKING
# ============================================================
def chunk_text_overlapping(text, filename, page_num, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    text_length = len(text)
    if text_length == 0:
        return chunks

    start = 0
    chunk_idx = 1
    while start < text_length:
        end = start + chunk_size
        chunk_str = text[start:end].strip()
        if len(chunk_str) > 20:
            clean_text = " ".join(chunk_str.split())
            chunks.append({
                "id": f"{filename}_p{page_num}_c{chunk_idx}",
                "text": clean_text,
                "metadata": {
                    "file": filename,
                    "page": page_num,
                    "chunk_id": chunk_idx
                }
            })
            chunk_idx += 1
        start += (chunk_size - overlap)
    return chunks

# ============================================================
# 10. DOCUMENT EXTRACTORS
# ============================================================
try:
    import docx#type: ignore
except ImportError:
    docx = None

try:
    import pandas as pd#type: ignore
except ImportError:
    pd = None

def extract_chunks_from_file(file_path, filename):
    ext = filename.split('.')[-1].lower()
    chunks = []

    if ext == 'pdf':
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text(layout=False) or ""
                    if text.strip():
                        chunks.extend(chunk_text_overlapping(text, filename, page_num))
        except Exception as e:
            logger.error(f"Error reading PDF {filename}: {e}")

    elif ext in ['docx', 'doc'] and docx:
        try:
            doc = docx.Document(file_path)
            full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            if full_text.strip():
                chunks.extend(chunk_text_overlapping(full_text, filename, 1))
        except Exception as e:
            logger.error(f"Error reading Word file {filename}: {e}")

    elif ext in ['xlsx', 'xls', 'csv'] and pd:
        try:
            if ext == 'csv':
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path)
            full_text = df.astype(str).to_string()
            if full_text.strip():
                chunks.extend(chunk_text_overlapping(full_text, filename, 1))
        except Exception as e:
            logger.error(f"Error reading Excel/CSV {filename}: {e}")

    elif ext == 'txt':
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                full_text = f.read()
                if full_text.strip():
                    chunks.extend(chunk_text_overlapping(full_text, filename, 1))
        except Exception as e:
            logger.error(f"Error reading Text file {filename}: {e}")

    return chunks

# ============================================================
# 11. ROUTES
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

@app.route("/api/files", methods=["GET"])
def list_indexed_files():
    return jsonify({"indexed_files": sorted(indexed_files_registry)}), 200

@app.route("/extract-page/<path:filename>/<int:page_num>")
def extract_single_page(filename, page_num):
    clean_filename = unquote(filename)
    safe_filename = os.path.basename(clean_filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)

    if not os.path.exists(file_path):
        return f"File '{clean_filename}' not found.", 404

    if clean_filename.lower().endswith('.pdf'):
        try:
            import PyPDF2 #type: ignore
            reader = PyPDF2.PdfReader(file_path)
            writer = PyPDF2.PdfWriter()

            if 1 <= page_num <= len(reader.pages):
                writer.add_page(reader.pages[page_num - 1])
                output_stream = io.BytesIO()
                writer.write(output_stream)
                output_stream.seek(0)

                return send_file(
                    output_stream,
                    mimetype='application/pdf',
                    as_attachment=False,
                    download_name=f"{clean_filename}_Page_{page_num}.pdf"
                )
            return f"Page {page_num} out of range", 400
        except Exception as e:
            logger.error(f"Page extraction error: {e}")
            return f"Error extracting page: {str(e)}", 500
    else:
        return send_file(file_path)

@app.route("/api/upload", methods=["POST"])
def upload_files():
    if "files" not in request.files:
        return jsonify({"error": "No files uploaded"}), 400

    files = request.files.getlist("files")
    qdrant = get_qdrant_client()
    processed_count = 0
    errors = []

    for file in files:
        if not file or not file.filename.strip():#type: ignore
            continue

        filename = secure_filename(file.filename)#type: ignore
        if not filename:
            errors.append(f"Invalid filename: {file.filename}")
            continue

        ext = filename.split('.')[-1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            errors.append(f"File type not allowed: {filename}")
            continue

        if filename in indexed_files_registry:
            logger.info(f"Skipping already indexed file: {filename}")
            continue

        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        chunks = extract_chunks_from_file(file_path, filename)
        if not chunks:
            errors.append(f"No text extracted from {filename}")
            os.remove(file_path)
            continue

        try:
            documents = [c["text"] for c in chunks]
            metadatas = [c["metadata"] for c in chunks]
            embeddings = embedding_model.encode(documents, batch_size=32, show_progress_bar=False).tolist()

            points = []
            for idx, (doc, meta, emb) in enumerate(zip(documents, metadatas, embeddings)):
                point_id = hash(f"{filename}_{meta['page']}_{idx}") & 0x7FFFFFFF
                points.append(PointStruct(
                    id=point_id,
                    vector=emb,
                    payload={"text": doc, **meta}
                ))

            qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
            register_indexed_file(filename, len(chunks))
            indexed_files_registry.add(filename)
            processed_count += 1
            logger.info(f"Indexed {filename} with {len(chunks)} chunks.")
        except Exception as e:
            logger.error(f"Error indexing {filename}: {e}")
            errors.append(f"Indexing failed for {filename}: {str(e)}")

    return jsonify({
        "message": f"Successfully indexed {processed_count} file(s).",
        "indexed_files": list(indexed_files_registry),
        "total_files": len(indexed_files_registry),
        "errors": errors
    })

@app.route("/api/query", methods=["POST"])
def query_documents():
    data = request.get_json() or {}
    raw_question = data.get("question", "").strip()
    if not raw_question:
        return jsonify({"error": "Question parameter is required."}), 400

    # Simple Greetings Handle
    clean_q = raw_question.lower().strip()
    greetings = {"hi", "hii", "hello", "hey", "namaste", "good morning", "good evening", "hello!", "hi!", "hey!"}
    if clean_q in greetings:
        return jsonify({
            "found": True,
            "answer": "Hello! I am your AI Assistant. Ask me anything from your uploaded document.",
            "sources": []
        })

    if not indexed_files_registry:
        return jsonify({
            "found": False,
            "answer": "No documents have been indexed yet. Please upload a document first.",
            "sources": []
        })

    # Query Vectorization
    try:
        query_embedding = embedding_model.encode([raw_question])[0].tolist()
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        return jsonify({"error": "Failed to process query."}), 500

    qdrant = get_qdrant_client()

    # Search Vector DB
    try:
        if hasattr(qdrant, "query_points"):
            search_results = qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=query_embedding,
                limit=15
            ).points
        else:
            search_results = qdrant.search(#type: ignore
                collection_name=COLLECTION_NAME,
                query_vector=query_embedding,
                limit=15
            )















        
    except Exception as e:
        logger.error(f"Qdrant search error: {e}")
        return jsonify({"error": "Search failed."}), 500

    # Strict Score Threshold Filter
    valid_hits = [hit for hit in search_results if getattr(hit, "score", 0.0) >= SIMILARITY_THRESHOLD]

    if not valid_hits:
        return jsonify({
            "found": False,
            "answer": "Answer is not of your pdf",
            "sources": []
        })

    # Prepare Context & Sources
    context_blocks = []
    sources_payload = []
    seen = set()
    for hit in valid_hits:
        payload = hit.payload
        context_blocks.append(f"[File: {payload['file']} | Page: {payload['page']}]\n{payload['text']}")#type: ignore
        s_key = f"{payload['file']}_{payload['page']}"#type: ignore
        if s_key not in seen:
            seen.add(s_key)
            sources_payload.append({"file": payload['file'], "page": payload['page']})#type: ignore

    context_text = "\n\n---\n\n".join(context_blocks)

    # ChatGPT Style High-Precision Prompt
    system_prompt = """You are an extremely accurate, helpful, and intelligent AI Assistant, similar to ChatGPT. 
Your core directive is to answer the user's question with 100% factual accuracy using ONLY the provided DOCUMENT CONTEXT.

CRITICAL RULES FOR ACCURACY AND TRUTH:
1. STRICT ZERO-HALLUCINATION: Base your entire answer strictly on the facts, details, numbers, and data given in the DOCUMENT CONTEXT. Do not extrapolate, infer beyond reasonable facts, or bring in outside knowledge.
2. MISSING DATA / UNRELATED QUESTIONS: If the exact answer is not contained in the provided context, or if the question is unrelated to the context, you MUST respond EXACTLY with:
Answer is not of your pdf
3. NO assumptions or guesses. If part of the answer is available and part is missing, answer ONLY what is available and clearly state the rest is not mentioned.

FORMATTING & RESPONSE STYLE:
- Write in a natural, clear, professional tone like ChatGPT.
- Start with a direct and clear answer to the user's question.
- Use bold text for key figures, names, and important concepts.
- Use bullet points, clear subheadings, or tables where appropriate for scannability.
- Provide relevant page citations like [Page X] at the end of key facts when applicable.
"""

    user_prompt = f"DOCUMENT CONTEXT:\n{context_text}\n\nUSER QUESTION:\n{raw_question}\n\nRESPONSE:"

    # Call LLM
    doc_ans = call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=2500)

    if not doc_ans or "Answer is not of your pdf" in doc_ans:
        return jsonify({
            "found": False,
            "answer": "Answer is not of your pdf",
            "sources": []
        })

    return jsonify({
        "found": True,
        "answer": doc_ans,
        "sources": sources_payload
    })
@app.route('/api/suggest-questions', methods=['GET', 'POST'])
def suggest_questions():
    return jsonify({"questions": []}), 200

# ============================================================
# 12. MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    app.run(
        debug=debug_mode,
        use_reloader=False,
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000))
    )





































