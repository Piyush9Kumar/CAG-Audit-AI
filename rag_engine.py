
import os
import json
import time
import uuid
import sqlite3
import logging
import threading
from pathlib import Path

import requests
import torch
import pandas as pd
import docx

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct
)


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

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = Path(
    os.getenv("UPLOAD_FOLDER", str(BASE_DIR / "uploaded_files"))
)

QDRANT_PATH = Path(
    os.getenv("QDRANT_PATH", str(BASE_DIR / "qdrant_db"))
)

REGISTRY_DB = Path(
    os.getenv("REGISTRY_DB", str(BASE_DIR / "document_registry.db"))
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
OVERLAP = int(os.getenv("OVERLAP", "150"))

SIMILARITY_THRESHOLD = float(
    os.getenv("SIMILARITY_THRESHOLD", "0.48")
)

MAX_FILE_SIZE = int(
    os.getenv("MAX_FILE_SIZE", "50000000")
)

ALLOWED_EXTENSIONS = {
    "docx",
    "xlsx",
    "xls",
    "csv",
    "txt"
}

LLM_API_BASE = os.getenv(
    "LLM_API_BASE",
    "https://api.groq.com/openai/v1"
).rstrip("/")

LLM_MODEL_NAME = os.getenv(
    "LLM_MODEL_NAME",
    "llama-3.3-70b-versatile"
)

GROQ_API_KEYS = [
    key.strip()
    for key in os.getenv("GROQ_API_KEYS", "").split(",")
    if key.strip()
]

if not GROQ_API_KEYS:
    single_key = os.getenv("GROQ_API_KEY", "").strip()

    if single_key:
        GROQ_API_KEYS = [single_key]


# Create required directories
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
QDRANT_PATH.mkdir(parents=True, exist_ok=True)
REGISTRY_DB.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. FLASK APPLICATION
# ============================================================

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "File size exceeds the maximum allowed limit."
    }), 413


# ============================================================
# 4. THREAD LOCKS
# ============================================================

registry_lock = threading.Lock()
qdrant_lock = threading.Lock()
llm_key_lock = threading.Lock()

current_key_index = 0


# ============================================================
# 5. EMBEDDING MODEL
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

logger.info("Using device: %s", DEVICE.upper())
logger.info("Loading embedding model: %s", MODEL_NAME)

embedding_model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE
)

logger.info("Embedding model loaded successfully.")


# ============================================================
# 6. QDRANT DATABASE
# ============================================================

COLLECTION_NAME = "audit_documents_qdrant"

qdrant_client = QdrantClient(
    path=str(QDRANT_PATH)
)

if not qdrant_client.collection_exists(COLLECTION_NAME):

    qdrant_client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )

    logger.info("Qdrant collection created.")

else:
    logger.info("Existing Qdrant collection loaded.")


# ============================================================
# 7. SQLITE DOCUMENT REGISTRY
# ============================================================

def get_db_connection():
    return sqlite3.connect(
        str(REGISTRY_DB),
        timeout=30
    )


def init_sqlite_db():

    with registry_lock:

        conn = get_db_connection()

        try:
            cursor = conn.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS indexed_files (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    upload_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.commit()

        finally:
            conn.close()


def get_indexed_files_from_db():

    conn = get_db_connection()

    try:
        cursor = conn.cursor()

        cursor.execute(
            "SELECT filename FROM indexed_files"
        )

        return {
            row[0]
            for row in cursor.fetchall()
        }

    finally:
        conn.close()


def register_indexed_file(filename, chunk_count):

    with registry_lock:

        conn = get_db_connection()

        try:
            cursor = conn.cursor()

            cursor.execute("""
                INSERT OR REPLACE INTO indexed_files
                (filename, chunk_count)
                VALUES (?, ?)
            """, (filename, chunk_count))

            conn.commit()

        finally:
            conn.close()


def remove_indexed_file(filename):

    with registry_lock:

        conn = get_db_connection()

        try:
            cursor = conn.cursor()

            cursor.execute(
                "DELETE FROM indexed_files WHERE filename = ?",
                (filename,)
            )

            conn.commit()

        finally:
            conn.close()


init_sqlite_db()

indexed_files_registry = get_indexed_files_from_db()

logger.info(
    "Loaded %s indexed files.",
    len(indexed_files_registry)
)


# ============================================================
# 8. GROQ API KEY ROTATION
# ============================================================

def get_groq_key():

    if not GROQ_API_KEYS:
        return None

    with llm_key_lock:

        return GROQ_API_KEYS[
            current_key_index % len(GROQ_API_KEYS)
        ]


def rotate_groq_key():

    global current_key_index

    if len(GROQ_API_KEYS) <= 1:
        return

    with llm_key_lock:

        current_key_index = (
            current_key_index + 1
        ) % len(GROQ_API_KEYS)

        logger.info(
            "Switched to Groq API key index %s",
            current_key_index
        )


# ============================================================
# 9. GROQ LLM FUNCTION
# ============================================================

def call_llm(system_prompt, user_prompt, temperature=0.0):

    if not GROQ_API_KEYS:
        logger.error("Groq API key is missing.")
        return None

    max_retries = len(GROQ_API_KEYS)

    for attempt in range(max_retries):

        api_key = get_groq_key()

        payload = {
            "model": LLM_MODEL_NAME,
            "temperature": temperature,
            "max_tokens": 2500,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ]
        }

        try:

            response = requests.post(
                f"{LLM_API_BASE}/chat/completions",

                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}"
                },

                json=payload,
                timeout=45
            )

            if response.status_code == 429:

                logger.warning(
                    "Groq rate limit reached."
                )

                rotate_groq_key()
                time.sleep(1)
                continue

            response.raise_for_status()

            result = response.json()

            answer = (
                result["choices"][0]["message"]["content"]
            )

            return answer.strip()

        except requests.exceptions.RequestException as error:

            logger.error(
                "Groq API request failed: %s",
                error
            )

            rotate_groq_key()

            if attempt < max_retries - 1:
                time.sleep(1)

        except (KeyError, IndexError, ValueError) as error:

            logger.error(
                "Invalid Groq API response: %s",
                error
            )

            return None

    return None


# ============================================================
# 10. TEXT CHUNKING
# ============================================================

def chunk_text(text, filename):

    chunks = []

    if not text or not text.strip():
        return chunks

    text = " ".join(text.split())

    start = 0
    chunk_number = 1

    step = CHUNK_SIZE - OVERLAP

    if step <= 0:
        raise ValueError(
            "CHUNK_SIZE must be greater than OVERLAP."
        )

    while start < len(text):

        end = start + CHUNK_SIZE

        chunk_content = text[start:end].strip()

        if len(chunk_content) > 20:

            chunks.append({
                "text": chunk_content,

                "metadata": {
                    "file": filename,
                    "page": 1,
                    "chunk_id": chunk_number
                }
            })

            chunk_number += 1

        start += step

    return chunks


# ============================================================
# 11. DOCUMENT TEXT EXTRACTION
# ============================================================

def extract_chunks_from_file(file_path, filename):

    extension = Path(filename).suffix.lower()

    extracted_text = ""

    try:

        # -------------------------------
        # WORD DOCUMENT
        # -------------------------------

        if extension == ".docx":

            document = docx.Document(str(file_path))

            paragraphs = [
                paragraph.text
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            ]

            extracted_text = "\n".join(paragraphs)

            # Extract Word tables
            table_text = []

            for table in document.tables:

                for row in table.rows:

                    cells = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    table_text.append(
                        " | ".join(cells)
                    )

            if table_text:
                extracted_text += "\n" + "\n".join(table_text)

        # -------------------------------
        # EXCEL AND CSV
        # -------------------------------

        elif extension in {".xlsx", ".xls", ".csv"}:

            if extension == ".csv":

                dataframe = pd.read_csv(
                    file_path,
                    encoding="utf-8",
                    encoding_errors="replace"
                )

            else:

                dataframe = pd.read_excel(
                    file_path
                )

            extracted_text = dataframe.to_string(
                index=False
            )

        # -------------------------------
        # TEXT FILE
        # -------------------------------

        elif extension == ".txt":

            with open(
                file_path,
                "r",
                encoding="utf-8",
                errors="replace"
            ) as file:

                extracted_text = file.read()

        else:

            logger.warning(
                "Unsupported file extension: %s",
                extension
            )

            return []

        if not extracted_text.strip():
            return []

        return chunk_text(
            extracted_text,
            filename
        )

    except Exception as error:

        logger.exception(
            "Document extraction failed for %s: %s",
            filename,
            error
        )

        return []


# ============================================================
# 12. DEFAULT SUGGESTED QUESTIONS
# ============================================================

DEFAULT_SUGGESTIONS = [
    "What are the major financial findings in the report?",
    "Summarize the key compliance non-conformances.",
    "List the primary recommendations provided in the document.",
    "Identify the high-risk observations in the document."
]


# ============================================================
# 13. INDEX DOCUMENT INTO QDRANT
# ============================================================

def index_document(filename, chunks):

    if not chunks:
        return False

    try:

        documents = [
            chunk["text"]
            for chunk in chunks
        ]

        metadatas = [
            chunk["metadata"]
            for chunk in chunks
        ]

        embeddings = embedding_model.encode(
            documents,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True
        ).tolist()

        points = []

        for index, (text, metadata, vector) in enumerate(
            zip(documents, metadatas, embeddings)
        ):

            # Stable unique ID for each file chunk
            unique_string = (
                f"{filename}_{metadata['chunk_id']}"
            )

            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    unique_string
                )
            )

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "text": text,
                        **metadata
                    }
                )
            )

        with qdrant_lock:

            qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=True
            )

        register_indexed_file(
            filename,
            len(chunks)
        )

        indexed_files_registry.add(filename)

        logger.info(
            "Indexed %s with %s chunks.",
            filename,
            len(chunks)
        )

        return True

    except Exception as error:

        logger.exception(
            "Document indexing failed: %s",
            error
        )

        return False


# ============================================================
# 14. HOME PAGE
# ============================================================

@app.route("/", methods=["GET"])
def index():

    return render_template("index.html")


# ============================================================
# 15. HEALTH CHECK
# ============================================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok",
        "embedding_model": MODEL_NAME,
        "device": DEVICE,
        "indexed_files": len(indexed_files_registry),
        "groq_configured": bool(GROQ_API_KEYS)
    }), 200


# ============================================================
# 16. UPLOAD API
# ============================================================

@app.route("/api/upload", methods=["POST"])
def upload_files():

    if "files" not in request.files:

        return jsonify({
            "error": "No files uploaded."
        }), 400

    files = request.files.getlist("files")

    processed_count = 0
    total_new_chunks = 0
    errors = []

    for uploaded_file in files:

        if not uploaded_file or not uploaded_file.filename:
            continue

        original_filename = uploaded_file.filename.strip()

        filename = secure_filename(
            original_filename
        )

        if not filename:

            errors.append(
                f"Invalid filename: {original_filename}"
            )

            continue

        extension = Path(filename).suffix.lower().lstrip(".")

        if extension not in ALLOWED_EXTENSIONS:

            errors.append(
                f"Unsupported file type: {filename}"
            )

            continue

        if filename in indexed_files_registry:

            errors.append(
                f"File already indexed: {filename}"
            )

            continue

        file_path = UPLOAD_FOLDER / filename

        try:

            uploaded_file.save(str(file_path))

            chunks = extract_chunks_from_file(
                file_path,
                filename
            )

            if not chunks:

                errors.append(
                    f"No readable text found in {filename}"
                )

                file_path.unlink(missing_ok=True)
                continue

            success = index_document(
                filename,
                chunks
            )

            if success:

                processed_count += 1
                total_new_chunks += len(chunks)

            else:

                errors.append(
                    f"Indexing failed for {filename}"
                )

                file_path.unlink(missing_ok=True)

        except Exception as error:

            logger.exception(
                "Upload error for %s: %s",
                filename,
                error
            )

            errors.append(
                f"Upload failed for {filename}: {str(error)}"
            )

            if file_path.exists():
                file_path.unlink(missing_ok=True)

    return jsonify({

        "message": (
            f"Successfully indexed {processed_count} file(s)."
        ),

        "indexed_files": sorted(
            indexed_files_registry
        ),

        "total_files": len(indexed_files_registry),

        "processed_count": processed_count,

        "total_chunks": total_new_chunks,

        "errors": errors

    }), 200


# ============================================================
# 17. SUGGESTED QUESTIONS API
# ============================================================

@app.route(
    "/api/suggest-questions",
    methods=["GET", "POST"]
)
def suggest_questions():

    if not indexed_files_registry:

        return jsonify({
            "questions": [
                "Please upload a document first."
            ]
        }), 200

    data = request.get_json(silent=True) or {}

    last_question = (
        data.get("last_question")
        or data.get("query")
        or ""
    ).strip()

    if not last_question:

        return jsonify({
            "questions": DEFAULT_SUGGESTIONS
        }), 200

    system_prompt = """
You are an AI Audit Assistant.

Generate exactly four relevant follow-up questions
based on the user's question about an uploaded audit document.

Rules:
- Output one question per line.
- Do not use numbering.
- Do not use bullet points.
- Do not add introductory text.
- Keep questions concise and relevant.
"""

    result = call_llm(
        system_prompt,
        f"User question: {last_question}",
        temperature=0.3
    )

    if result:

        questions = [
            line.strip().lstrip("0123456789.-* ")
            for line in result.splitlines()
            if line.strip()
        ]

        questions = [
            question
            for question in questions
            if "?" in question
        ]

        if questions:

            return jsonify({
                "questions": questions[:4]
            }), 200

    return jsonify({
        "questions": DEFAULT_SUGGESTIONS
    }), 200


# ============================================================
# 18. DOCUMENT SEARCH
# ============================================================

def search_documents(question, limit=12):

    query_vector = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0].tolist()

    with qdrant_lock:

        results = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=limit,
            with_payload=True
        ).points

    valid_results = [
        result
        for result in results
        if result.score >= SIMILARITY_THRESHOLD
    ]

    return valid_results


# ============================================================
# 19. QUERY API
# ============================================================

@app.route("/api/query", methods=["POST"])
def query_documents():

    data = request.get_json(silent=True) or {}

    raw_question = str(
        data.get("question", "")
    ).strip()

    if not raw_question:

        return jsonify({
            "error": "Question parameter is required."
        }), 400

    # -------------------------------
    # GREETING RESPONSE
    # -------------------------------

    greetings = {
        "hi",
        "hii",
        "hello",
        "hey",
        "namaste",
        "good morning",
        "good evening"
    }

    if raw_question.lower() in greetings:

        return jsonify({
            "found": True,

            "answer": (
                "Hello! I am your Smart Audit Assistant. "
                "Upload your documents and ask me questions "
                "about their contents."
            ),

            "sources": [],

            "suggested_questions": DEFAULT_SUGGESTIONS

        }), 200

    # -------------------------------
    # CHECK DOCUMENTS
    # -------------------------------

    if not indexed_files_registry:

        return jsonify({

            "found": False,

            "answer": (
                "No documents have been indexed yet. "
                "Please upload a document first."
            ),

            "sources": [],

            "suggested_questions": []

        }), 200

    # -------------------------------
    # SEARCH QDRANT
    # -------------------------------

    try:

        valid_hits = search_documents(
            raw_question,
            limit=12
        )

    except Exception as error:

        logger.exception(
            "Document search failed: %s",
            error
        )

        return jsonify({
            "error": "Document search failed."
        }), 500

    # -------------------------------
    # NO RELEVANT RESULTS
    # -------------------------------

    if not valid_hits:

        return jsonify({

            "found": False,

            "answer": (
                "Answer is not available in the uploaded documents."
            ),

            "sources": [],

            "suggested_questions": DEFAULT_SUGGESTIONS

        }), 200

    # -------------------------------
    # BUILD DOCUMENT CONTEXT
    # -------------------------------

    context_blocks = []
    sources = []
    seen_sources = set()

    for hit in valid_hits:

        payload = hit.payload or {}

        filename = payload.get(
            "file",
            "Unknown document"
        )

        document_text = payload.get(
            "text",
            ""
        )

        if not document_text:
            continue

        context_blocks.append(
            f"[Document: {filename}]\n{document_text}"
        )

        if filename not in seen_sources:

            seen_sources.add(filename)

            sources.append({
                "file": filename
            })

    if not context_blocks:

        return jsonify({

            "found": False,

            "answer": (
                "Answer is not available in the uploaded documents."
            ),

            "sources": [],

            "suggested_questions": []

        }), 200

    context_text = "\n\n---\n\n".join(
        context_blocks
    )

    # -------------------------------
    # LLM SYSTEM PROMPT
    # -------------------------------

    system_prompt = """
You are a Senior Financial and Audit Intelligence Specialist.

Your task is to answer questions strictly using the
provided uploaded document context.

STRICT RULES:

1. Use only facts, figures, dates and statements
   directly supported by the supplied context.

2. Do not invent information or assume missing facts.

3. If the context does not contain the answer,
   reply exactly:

   Answer is not available in the uploaded documents.

4. Start with a clear Executive Overview.

5. Use headings and bullet points where useful.

6. Use Markdown tables for numerical comparisons
   when the context supports them.

7. Explain findings clearly and professionally.

8. Mention the source filename when relevant.

9. Do not invent page numbers, section numbers,
   financial figures or citations.

10. If only part of the question is supported,
    answer the supported part and clearly state
    what information is missing.
"""

    user_prompt = f"""
UPLOADED DOCUMENT CONTEXT:

{context_text}

USER QUESTION:

{raw_question}

Provide a clear, detailed and structured answer
using only the uploaded document context.
"""

    # -------------------------------
    # CALL GROQ
    # -------------------------------

    answer = call_llm(
        system_prompt,
        user_prompt,
        temperature=0.0
    )

    if not answer:

        return jsonify({

            "found": False,

            "answer": (
                "The AI service could not generate an answer. "
                "Please check your Groq API key and try again."
            ),

            "sources": sources,

            "suggested_questions": DEFAULT_SUGGESTIONS

        }), 503

    # -------------------------------
    # RESPONSE
    # -------------------------------

    return jsonify({

        "found": True,

        "answer": answer,

        "sources": sources,

        "suggested_questions": DEFAULT_SUGGESTIONS

    }), 200


# ============================================================
# 20. APPLICATION START
# ============================================================

if __name__ == "__main__":

    debug_mode = (
        os.getenv("FLASK_DEBUG", "False").lower() == "true"
    )

    port = int(
        os.getenv("PORT", "5000")
    )

    logger.info(
        "Starting Smart Audit Assistant on port %s",
        port
    )

    app.run(
        host="127.0.0.1",
        port=port,
        debug=debug_mode,
        use_reloader=False,
        threaded=True
    )
