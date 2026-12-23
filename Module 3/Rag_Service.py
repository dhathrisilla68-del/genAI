
import os
import io
from pathlib import Path
from collections import defaultdict

import chromadb
from pypdf import PdfReader
from google import genai
from google.genai import types
from dotenv import load_dotenv

from schemas import AnswerContent


# ---------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_FILE, override=True)

API_KEY = os.getenv("GEMINI_API_KEY")
EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-2"
)
CHAT_MODEL = os.getenv(
    "GEMINI_CHAT_MODEL",
    "gemini-3-flash-preview"
)

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Check your Module 3 .env file."
    )

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)


# ---------------------------------
# 2. INITIALIZE CHROMADB
# ---------------------------------

chroma_client = chromadb.PersistentClient(
    path=str(BASE_DIR / "vector_db")
)

collection = chroma_client.get_or_create_collection(
    name="university_course_materials",
    metadata={"hnsw:space": "cosine"}
)


# ---------------------------------
# 3. SPLIT TEXT INTO CHUNKS
# ---------------------------------

def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[str]:

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ---------------------------------
# 4. GENERATE EMBEDDINGS
# ---------------------------------

def generate_embedding(text: str) -> list[float]:

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )

    if not response.embeddings:
        raise ValueError("Gemini did not return an embedding.")

    return response.embeddings[0].values


# ---------------------------------
# 5. UPLOAD AND PROCESS PDF
# ---------------------------------

def ingest_pdf_bytes(
    course_code: str,
    co_number: str,
    file_name: str,
    pdf_bytes: bytes
) -> int:

    pdf_reader = PdfReader(io.BytesIO(pdf_bytes))

    extracted_text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text()

        if page_text:
            extracted_text += page_text + "\n"

    if not extracted_text.strip():
        raise ValueError(
            f"Could not extract readable text from {file_name}."
        )

    chunks = chunk_text(extracted_text)

    if not chunks:
        raise ValueError("No text chunks were generated.")

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for idx, chunk in enumerate(chunks):

        vector = generate_embedding(chunk)

        doc_id = (
            f"{course_code}_{co_number}_{file_name}_chunk_{idx}"
        )

        ids.append(doc_id)
        embeddings.append(vector)
        documents.append(chunk)

        metadatas.append({
            "courseCode": course_code,
            "coNumber": co_number,
            "fileName": file_name,
            "chunkIndex": idx
        })

    # Insert all chunks into ChromaDB
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )

    return len(chunks)


# ---------------------------------
# 6. QUERY RAG ENGINE
# ---------------------------------

def query_rag_engine(
    question: str,
    course_code: str = None,
    co_number: str = None
) -> dict:

    query_vector = generate_embedding(question)

    conditions = []

    if course_code and course_code.strip():
        conditions.append({
            "courseCode": course_code.strip()
        })

    if co_number and co_number.strip():
        conditions.append({
            "coNumber": co_number.strip()
        })

    where_clause = None

    if len(conditions) == 1:
        where_clause = conditions[0]

    elif len(conditions) > 1:
        where_clause = {"$and": conditions}

    query_params = {
        "query_embeddings": [query_vector],
        "n_results": min(5, collection.count())
    }

    if where_clause:
        query_params["where"] = where_clause

    if collection.count() == 0:
        return {
            "answer": AnswerContent(
                response="No course materials have been uploaded yet.",
                keyPoints=[],
                citations=[]
            ).model_dump(),
            "matchedCourses": [],
            "retrievedChunksCount": 0
        }

    results = collection.query(**query_params)

    retrieved_docs = (
        results["documents"][0]
        if results["documents"] else []
    )

    retrieved_meta = (
        results["metadatas"][0]
        if results["metadatas"] else []
    )

    if not retrieved_docs:
        return {
            "answer": AnswerContent(
                response="No relevant course material found.",
                keyPoints=[],
                citations=[]
            ).model_dump(),
            "matchedCourses": [],
            "retrievedChunksCount": 0
        }

    course_data = defaultdict(
        lambda: {"cos": set(), "files": set()}
    )

    context_builder = ""

    for doc, meta in zip(retrieved_docs, retrieved_meta):

        c_code = meta["courseCode"]
        co_num = meta["coNumber"]
        f_name = meta["fileName"]

        course_data[c_code]["cos"].add(co_num)
        course_data[c_code]["files"].add(f_name)

        context_builder += (
            f"[Course: {c_code} | CO: {co_num} | File: {f_name}]\n"
            f"{doc}\n\n"
        )

    matched_courses = [
        {
            "courseCode": code,
            "coNumbers": list(data["cos"]),
            "sourceFiles": list(data["files"])
        }
        for code, data in course_data.items()
    ]

    system_prompt = f"""
You are an AI University Assistant.

Answer the student's question strictly using the
retrieved university course material below.

If the material does not contain enough information,
clearly mention that.

Return a JSON object with exactly these fields:
- response: a clear answer as a string
- keyPoints: an array of concise strings
- citations: an array of objects containing
  courseCode, coNumber, and sourceFile

Use citations only from the retrieved context.

Retrieved Material:
{context_builder}

Student Question:
{question}
"""

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=system_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AnswerContent
        )
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    answer = AnswerContent.model_validate_json(
        response.text
    ).model_dump()

    return {
        "answer": answer,
        "matchedCourses": matched_courses,
        "retrievedChunksCount": len(retrieved_docs)
    }
