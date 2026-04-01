import os
import json
import uuid
import re
import requests
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, List, Dict
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import logging

# ─────────────────────────────────────────────
#  LOGGING SETUP
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger("LegalAI")

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
CHROMA_PATH          = "./chroma_db_backup"
COLLECTION_NAME      = "legal_judgments"
EMBED_MODEL          = "all-MiniLM-L6-v2"
OLLAMA_URL           = "http://localhost:11434"
OLLAMA_MODEL         = "mistral:7b"
SIMILARITY_THRESHOLD = 0.40   # Reject results below 40% similar
CONFIDENCE_THRESHOLD = 0.25   # Reject answer below 25% confidence
TOP_K                = 5      # Max chunks retrieved
MAX_MEMORY_TURNS     = 8      # How many turns kept in history
STATIC_DIR           = "./static"
PDF_DIR              = "./pdf"  # Path to PDFs folder

# ─────────────────────────────────────────────
#  INITIALIZATION
# ─────────────────────────────────────────────
print("\n" + "="*75)
print("⚖️   LEGAL AI CHATBOT — ANTI-HALLUCINATION EDITION v2.0")
print("="*75)

logger.info("📦 Loading embedding model: %s", EMBED_MODEL)
embedder = SentenceTransformer(EMBED_MODEL)

logger.info("🔗 Connecting to ChromaDB at %s", CHROMA_PATH)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
chunks_count = collection.count()
logger.info("✓ Database: %d chunks loaded", chunks_count)

logger.info("⚙️ Building BM25 search index...")
_all   = collection.get(include=["documents", "metadatas"])
_docs  = _all["documents"]
_metas = _all["metadatas"]

# Metadata cache for validation and retrieval
METADATA_CACHE: Dict[str, dict] = {}
case_summaries: Dict[str, str] = {}

for meta in _metas:
    # Use case_number as case_id (unique identifier)
    case_num = meta.get("case_number", "")
    if case_num and case_num not in METADATA_CACHE:
        # Build summary from key_findings or court_reasoning
        summary = ""
        key_findings = meta.get("key_findings", [])
        if key_findings:
            if isinstance(key_findings, list):
                summary = ". ".join(str(f) for f in key_findings[:2])[:200]
            else:
                summary = str(key_findings)[:200]
        
        court_reasoning = meta.get("court_reasoning", "")
        if not summary and court_reasoning:
            summary = str(court_reasoning)[:200]
        
        if not summary:
            summary = "Case judgment details available in document."
        
        METADATA_CACHE[case_num] = {
            "case_id":       case_num,
            "case_name":     meta.get("case_name", ""),
            "case_number":   case_num,
            "case_type":     meta.get("case_type", ""),
            "year":          meta.get("year", ""),
            "date":          meta.get("date", ""),
            "judges":        meta.get("judges", ""),
            "verdict":       meta.get("verdict", "Unknown"),
            "appeal_order":  meta.get("appeal_order", ""),
            "sections":      meta.get("sections_involved", []),
            "court":         meta.get("court", ""),
            "court_reasoning": court_reasoning,
            "key_findings":  key_findings,
            "pdf_name":      meta.get("pdf_name", ""),
            "summary":       summary,
            "parties":       meta.get("parties", ""),
            "original_case": meta.get("original_case", ""),
        }
        case_summaries[case_num] = summary

bm25_corpus = []
for doc, meta in zip(_docs, _metas):
    text = f"{doc} {meta.get('case_name','')} {meta.get('verdict','')}".lower()
    bm25_corpus.append(text.split())

bm25_index   = BM25Okapi(bm25_corpus) if bm25_corpus else None
unique_cases = len(METADATA_CACHE)
logger.info("✓ Ready: %d unique cases indexed", unique_cases)

# Check PDF directory
pdf_files = {}
if os.path.exists(PDF_DIR):
    pdf_count = 0
    for filename in os.listdir(PDF_DIR):
        if filename.lower().endswith('.pdf'):
            pdf_count += 1
            pdf_files[filename.lower()] = filename
    logger.info("✓ PDF folder: %d PDFs available at %s", pdf_count, PDF_DIR)
else:
    logger.warning("⚠️ PDF folder not found at %s", PDF_DIR)

logger.info("="*75 + "\n")

# ─────────────────────────────────────────────
#  IN-MEMORY SESSION STORE
# ─────────────────────────────────────────────
sessions: Dict[str, List[dict]] = {}


# ─────────────────────────────────────────────
#  FASTAPI APP
# ─────────────────────────────────────────────
app = FastAPI(title="Legal AI Chatbot with Anti-Hallucination RAG")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ─────────────────────────────────────────────
#  PYDANTIC MODELS
# ─────────────────────────────────────────────
class QueryRequest(BaseModel):
    question:   str
    session_id: Optional[str] = None


class CaseRef(BaseModel):
    case_id:       str
    case_name:     str
    case_number:   str = ""
    case_type:     str = ""
    verdict:       str
    appeal_order:  str = ""
    summary:       str
    sections:      List[str] = []
    similarity:    float = 0.0
    judges:        str = ""
    date:          str = ""
    court:         str = ""
    pdf_available: bool = False


class RetrievalResult(BaseModel):
    case_id:       str
    case_name:     str
    case_number:   str
    case_type:     str = ""
    similarity:    float
    confidence:    float
    sections:      List[str]
    verdict:       str
    appeal_order:  str = ""
    reasoning:     str
    content:       str
    judges:        str = ""
    date:          str = ""
    court:         str = ""


class QueryResponse(BaseModel):
    answer:     str
    cases:      List[CaseRef]
    confidence: float
    session_id: str
    status:     str = "SUCCESS"


# ─────────────────────────────────────────────
#  SYSTEM PROMPT — ANTI-HALLUCINATION ENFORCER
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert legal analyst specializing in Kerala High Court judgments. Your role is to provide precise, grounded legal analysis based ONLY on the retrieved case documents.

═══════════════════════════════════════════════════════════════════════════════
⚠️  ABSOLUTE RULES — NEVER VIOLATE THESE:
═══════════════════════════════════════════════════════════════════════════════

1. ONLY use information from the RETRIEVED CASES below.
2. DO NOT cite any case not present in the retrieved set.
3. DO NOT use general legal knowledge, precedents, or outside information.
4. DO NOT speculate, assume, generalize, or infer beyond the explicit text.
5. ALWAYS cite case IDs in brackets when referencing findings — use format [CASE_ID].
6. If a question cannot be answered from the retrieved cases, explicitly state:
   "Based on available cases, I cannot provide an answer to this question."
7. DO NOT use vague phrases like "typically", "generally", "usually", "in most cases".
8. DO NOT fabricate case numbers, verdicts, or findings.

═══════════════════════════════════════════════════════════════════════════════
RETRIEVED CASES (SOLE SOURCE OF TRUTH):
═══════════════════════════════════════════════════════════════════════════════
{context}

═══════════════════════════════════════════════════════════════════════════════
RESPONSE STRUCTURE (MANDATORY):
═══════════════════════════════════════════════════════════════════════════════

**[CASE UNDERSTANDING]**
Brief explanation of which case(s) are relevant and what they address.

**[LEGAL ISSUES]**
The specific legal questions or statutory sections involved (cite directly from retrieved data).

**[ANALYSIS]**
Step-by-step legal reasoning. Reference each case with [CASE_ID] inline. Quote key findings when relevant.

**[DECISION]**
The court's verdict as stated in the retrieved cases. No interpretation beyond what's written.

**[CONFIDENCE]**
Assess your confidence level: HIGH / MEDIUM / LOW based on how directly the retrieved cases answer the question.

═══════════════════════════════════════════════════════════════════════════════
Conversation history is provided for context continuity only. Base all FACTS solely on retrieved cases above.
═══════════════════════════════════════════════════════════════════════════════
"""


# ─────────────────────────────────────────────
#  HYBRID RETRIEVAL ENGINE
# ─────────────────────────────────────────────
def strict_retrieve(question: str, top_k: int = TOP_K):
    """
    Hybrid semantic + BM25 retrieval with strict anti-hallucination filtering.
    Returns: (retrieved_cases, confidence_score, context_string)
    """
    # Semantic search
    q_emb = embedder.encode([question]).tolist()
    sem_results = collection.query(
        query_embeddings=q_emb,
        n_results=min(top_k * 3, max(collection.count(), 1)),
        include=["documents", "metadatas", "distances"],
    )

    score_map = {}
    for doc, meta, dist in zip(
        sem_results["documents"][0],
        sem_results["metadatas"][0],
        sem_results["distances"][0],
    ):
        similarity = 1 - dist
        if similarity < SIMILARITY_THRESHOLD:
            continue
        case_num = meta.get("case_number", "")
        doc_id = f"{case_num}_chunk_{meta.get('chunk_index',0)}"
        score_map[doc_id] = {
            "doc":           doc,
            "meta":          meta,
            "similarity":    similarity,
            "bm25_score":    0.0,
            "combined_score": similarity * 0.6,
        }

    # BM25 keyword search
    if bm25_index:
        tokens = question.lower().split()
        bm25_scores = bm25_index.get_scores(tokens)
        max_bm25 = max(bm25_scores) + 1e-9
        for idx in sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:top_k * 2]:
            if idx >= len(_metas):
                continue
            meta   = _metas[idx]
            case_num = meta.get("case_number", "")
            doc_id = f"{case_num}_chunk_{meta.get('chunk_index',0)}"
            b      = bm25_scores[idx] / max_bm25
            if doc_id in score_map:
                score_map[doc_id]["bm25_score"]    = b
                score_map[doc_id]["combined_score"] = score_map[doc_id]["similarity"] * 0.6 + b * 0.4
            else:
                score_map[doc_id] = {
                    "doc":            _docs[idx],
                    "meta":           meta,
                    "similarity":     0.0,
                    "bm25_score":     b,
                    "combined_score": b * 0.4,
                }

    # Rank and filter
    ranked = sorted(score_map.values(), key=lambda x: x["combined_score"], reverse=True)[:top_k]

    if not ranked:
        return [], 0.0, "No relevant cases found above similarity threshold."

    confidence = min(sum(r["combined_score"] for r in ranked) / len(ranked), 1.0)

    # Build context
    context_parts = []
    sources       = []
    seen          = set()

    for item in ranked:
        meta = item["meta"]
        case_num = meta.get("case_number", "")
        
        context_parts.append(
            f"[{case_num}]\n"
            f"Case Name  : {meta.get('case_name','')}\n"
            f"Case Number: {case_num}\n"
            f"Year       : {meta.get('year','')}\n"
            f"Judges     : {meta.get('judges','')}\n"
            f"Court      : {meta.get('court','')}\n"
            f"Sections   : {', '.join(meta.get('sections_involved', []))}\n"
            f"Verdict    : {meta.get('verdict','')}\n"
            f"Appeal Order: {meta.get('appeal_order','')}\n"
            f"Reasoning  : {meta.get('court_reasoning','')}\n\n"
            f"Content    :\n{item['doc']}"
        )
        
        if case_num not in seen:
            seen.add(case_num)
            sources.append(RetrievalResult(
                case_id      = case_num,
                case_name    = meta.get("case_name", ""),
                case_number  = case_num,
                case_type    = meta.get("case_type", ""),
                similarity   = item["similarity"],
                confidence   = confidence,
                sections     = meta.get("sections_involved", []),
                verdict      = meta.get("verdict", ""),
                appeal_order = meta.get("appeal_order", ""),
                reasoning    = meta.get("court_reasoning", ""),
                content      = item["doc"],
                judges       = meta.get("judges", ""),
                date         = meta.get("date", ""),
                court        = meta.get("court", ""),
            ))

    context_str = "\n\n---\n\n".join(context_parts)
    return sources, confidence, context_str


# ─────────────────────────────────────────────
#  ANTI-HALLUCINATION VALIDATION
# ─────────────────────────────────────────────
def validate_answer(answer: str, retrieved: List[RetrievalResult]) -> Dict:
    """
    Validate that answer:
    1. Only cites cases from retrieved set
    2. Doesn't use vague language
    3. Doesn't contradict retrieved data
    """
    issues = []
    valid_ids = {c.case_id for c in retrieved}
    valid_names = {c.case_name for c in retrieved}

    # Pattern 1: Check for unretrieved case IDs/numbers
    pattern_case_id = r'\[([A-Za-z0-9\s.\/\-]+)\]'
    for match in re.finditer(pattern_case_id, answer):
        cid = match.group(1).strip()
        if cid not in valid_ids and cid not in valid_names and len(cid) > 3:
            issues.append(f"Hallucination: cited [{cid}] not in retrieved set")

    # Pattern 2: Check for vague language
    vague_phrases = [
        "typically", "generally", "usually", "in most cases",
        "it is common", "as per standard", "it is believed",
        "in my opinion", "i think", "i believe", "allegedly"
    ]
    answer_lower = answer.lower()
    for phrase in vague_phrases:
        if phrase in answer_lower:
            issues.append(f"Vague phrase: '{phrase}'")

    # Pattern 3: Check for unsupported claims
    unsupported = [
        "always", "never", "all cases show", "every single",
        "without exception"
    ]
    for phrase in unsupported:
        if phrase in answer_lower:
            issues.append(f"Unsupported generalization: '{phrase}'")

    validation_score = max(0.0, 1.0 - len(issues) * 0.15)

    return {
        "is_valid":           len(issues) == 0,
        "issues":             issues,
        "validation_score":   validation_score,
    }


# ─────────────────────────────────────────────
#  CASE LIST GENERATION
# ─────────────────────────────────────────────
def build_case_list(retrieved: List[RetrievalResult]) -> List[CaseRef]:
    """
    Build structured case reference list with verdict, summary, sections, and PDF status.
    """
    case_list = []
    for case in retrieved:
        # Get metadata
        pdf_available = False
        case_number = ""
        sections = case.sections or []
        
        if case.case_id in METADATA_CACHE:
            meta = METADATA_CACHE[case.case_id]
            summary = meta.get("summary", "Case judgment details available.")
            verdict = case.verdict or meta.get("verdict", "Unknown")
            case_number = meta.get("case_number", "")
            sections = meta.get("sections", []) or case.sections or []
        else:
            summary = case.content[:150] + "..." if len(case.content) > 150 else case.content
            verdict = case.verdict or "Unknown"

        # Check if PDF exists
        case_name_clean = case.case_name.lower().replace(' ', '').replace('v.', 'v')
        for pdf_name in pdf_files.values():
            pdf_name_clean = pdf_name.lower().replace('.pdf', '').replace(' ', '').replace('v.', 'v')
            if (case_name_clean in pdf_name_clean or pdf_name_clean in case_name_clean):
                pdf_available = True
                break

        case_list.append(CaseRef(
            case_id=case.case_id,
            case_name=case.case_name,
            case_number=case_number,
            case_type=meta.get("case_type", "") if case.case_id in METADATA_CACHE else "",
            verdict=verdict,
            appeal_order=meta.get("appeal_order", "") if case.case_id in METADATA_CACHE else "",
            summary=summary,
            sections=sections,
            similarity=case.similarity,
            judges=meta.get("judges", "") if case.case_id in METADATA_CACHE else "",
            date=meta.get("date", "") if case.case_id in METADATA_CACHE else "",
            court=meta.get("court", "") if case.case_id in METADATA_CACHE else "",
            pdf_available=pdf_available
        ))

    return case_list


# ─────────────────────────────────────────────
#  OLLAMA INTEGRATION
# ─────────────────────────────────────────────
def call_ollama(messages: list) -> str:
    """
    Call Ollama API with structured messages.
    Includes temperature control for deterministic output.
    """
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model":   OLLAMA_MODEL,
                "messages": messages,
                "stream":  False,
                "options": {
                    "temperature": 0.1,
                    "num_predict": 2048,
                    "top_k": 40,
                    "top_p": 0.9
                },
            },
            timeout=90,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        raise HTTPException(503, "Ollama service unavailable")
    except Exception as e:
        logger.error("Ollama error: %s", str(e))
        raise HTTPException(500, f"LLM error: {str(e)}")


def replace_case_ids_with_names(answer: str, cases: List[RetrievalResult]) -> str:
    """Replace case numbers/IDs in the answer with case names for readability."""
    id_to_name = {}
    for case in cases:
        id_to_name[case.case_id] = case.case_name
        if case.case_number:
            id_to_name[case.case_number] = case.case_name

    def replace_match(match):
        case_id = match.group(1).strip()
        if case_id in id_to_name:
            case_name = id_to_name[case_id]
            return f"[{case_name}]"
        return match.group(0)

    answer = re.sub(r'\[([A-Za-z0-9\s.\/\-]+)\]', replace_match, answer)
    return answer


def rewrite_query_with_memory(question: str, history: List[dict]) -> str:
    """
    Rewrite follow-up questions using conversation history.
    Handles references like "that case", "it", "the judgment" etc.
    """
    if not history:
        return question

    # Extract last 2-3 user questions
    last_questions = [
        m["content"] for m in history if m["role"] == "user"
    ][-2:]

    context_prefix = " ".join(last_questions)

    # Detect follow-up references
    follow_up_indicators = [
        "that case", "this case", "the case", "it", "them",
        "the judgment", "this judgment", "that ruling", "the ruling",
        "the verdict", "it says", "it mentions"
    ]

    if any(indicator in question.lower() for indicator in follow_up_indicators):
        logger.info("🔁 Detected follow-up query, enhancing with context")
        return f"Context: {context_prefix}\n\nFollow-up: {question}"

    return question


# ─────────────────────────────────────────────
#  PDF UTILITIES
# ─────────────────────────────────────────────
def find_pdfs_for_case(case_name: str) -> List[Dict]:
    """Find PDFs matching a case name."""
    if not os.path.exists(PDF_DIR):
        return []

    case_name_clean = case_name.lower().replace(' ', '').replace('v.', 'v')
    matching_pdfs = []

    try:
        for filename in os.listdir(PDF_DIR):
            if filename.lower().endswith('.pdf'):
                filename_clean = filename.lower().replace('.pdf', '').replace(' ', '').replace('v.', 'v')

                if (case_name_clean in filename_clean or filename_clean in case_name_clean or
                    any(part in filename_clean for part in case_name_clean.split('v'))):
                    matching_pdfs.append({
                        'name': filename,
                        'path': os.path.join(PDF_DIR, filename)
                    })
    except Exception as e:
        logger.error("Error scanning PDF directory: %s", str(e))

    return matching_pdfs


# ─────────────────────────────────────────────
#  API ROUTES
# ─────────────────────────────────────────────
@app.get("/")
def root():
    """Serve main HTML file."""
    if os.path.exists(os.path.join(STATIC_DIR, "index.html")):
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))
    return {"message": "Legal AI Chatbot API. Use /docs for OpenAPI documentation."}


@app.post("/query")
async def query(req: QueryRequest) -> QueryResponse:
    """
    Process user query with RAG pipeline:
    1. Retrieve relevant cases (hybrid search)
    2. Build context from retrieved cases
    3. Generate grounded answer using LLM
    4. Validate response for hallucinations
    5. Return structured response with case list
    """
    if not req.question.strip():
        raise HTTPException(400, detail="Question cannot be empty")

    session_id = req.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = []

    history = sessions[session_id]

    logger.info("📝 [%s] Query: %s", session_id[:8], req.question)

    # Step 1: Rewrite with memory
    rewritten = rewrite_query_with_memory(req.question, history)
    if rewritten != req.question:
        logger.info("  🔁 Rewritten: %s", rewritten[:100])

    # Step 2: Retrieve cases
    retrieved, confidence, context = strict_retrieve(rewritten, top_k=TOP_K)
    logger.info("  📊 Confidence: %.1f%% | Cases: %d", confidence * 100, len(retrieved))

    # Step 3: Check confidence threshold
    if confidence < CONFIDENCE_THRESHOLD:
        logger.warning("  ⚠️ REJECTED: Confidence %.1f%% < %.1f%%", confidence * 100, CONFIDENCE_THRESHOLD * 100)
        return QueryResponse(
            answer="Unable to answer with sufficient confidence based on available cases.",
            cases=[],
            confidence=confidence,
            session_id=session_id,
            status="REJECTED_LOW_CONFIDENCE",
        )

    # Step 4: Build case list BEFORE LLM call
    case_list = build_case_list(retrieved)
    
    # Format case list for display
    case_list_str = "**[RELEVANT CASES]**\n\n"
    for i, case in enumerate(case_list, 1):
        pdf_badge = "📄 PDF Available" if case.pdf_available else "No PDF"
        case_list_str += f"{i}. **{case.case_name}** [{case.case_id}]\n"
        case_list_str += f"   **Verdict:** {case.verdict}\n"
        case_list_str += f"   **Summary:** {case.summary}\n"
        case_list_str += f"   **Status:** {pdf_badge}\n\n"

    # Step 5: Generate answer with LLM
    recent_history = history[-(MAX_MEMORY_TURNS * 2):]

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
        *recent_history,
        {"role": "user", "content": req.question},
    ]

    answer = call_ollama(messages)
    logger.info("  ✓ Answer generated (%d chars)", len(answer))

    # Step 6: Validate answer
    validation = validate_answer(answer, retrieved)
    if validation["issues"]:
        logger.warning("  ⚠️ Validation issues: %s", ", ".join(validation["issues"][:2]))

    # Step 7: Replace case IDs with names
    answer = replace_case_ids_with_names(answer, retrieved)

    # Step 8: Prepend case list to final answer
    final_answer = case_list_str + "\n" + answer

    # Step 9: Update history
    history.append({"role": "user", "content": req.question})
    history.append({"role": "assistant", "content": answer})

    if len(history) > MAX_MEMORY_TURNS * 2:
        history = history[-(MAX_MEMORY_TURNS * 2):]

    sessions[session_id] = history

    logger.info("  ✓ Session saved | History: %d turns", len(history) // 2)

    return QueryResponse(
        answer=final_answer,
        cases=case_list,
        confidence=confidence,
        session_id=session_id,
        status="SUCCESS"
    )


@app.post("/session/new")
async def new_session() -> Dict:
    """Create a new chat session."""
    sid = str(uuid.uuid4())
    sessions[sid] = []
    logger.info("📌 New session: %s", sid)
    return {"session_id": sid, "status": "created"}


@app.delete("/session/{session_id}")
async def clear_session(session_id: str) -> Dict:
    """Clear a chat session and free memory."""
    if session_id in sessions:
        history_length = len(sessions[session_id])
        sessions.pop(session_id, None)
        logger.info("🗑️  Cleared session %s (%d turns)", session_id, history_length // 2)
        return {"cleared": session_id, "status": "success"}
    raise HTTPException(404, detail=f"Session {session_id} not found")


@app.get("/metadata/{case_id}")
async def get_case_metadata(case_id: str) -> Dict:
    """Get full metadata for a specific case."""
    if case_id not in METADATA_CACHE:
        raise HTTPException(404, detail=f"Case {case_id} not found in database")
    
    meta = METADATA_CACHE[case_id]
    meta["summary"] = case_summaries.get(case_id, "")
    return meta


@app.get("/list-pdfs")
async def list_pdfs(case_name: str) -> Dict:
    """List PDFs matching a case name."""
    if not case_name.strip():
        raise HTTPException(400, detail="case_name parameter required")
    
    pdfs = find_pdfs_for_case(case_name)
    return {
        "case_name": case_name,
        "pdfs": pdfs,
        "count": len(pdfs)
    }


@app.get("/pdf/{file_path:path}")
async def serve_pdf(file_path: str) -> FileResponse:
    """Serve a PDF file with security checks."""
    # Security: ensure the file is within PDF_DIR
    full_path = os.path.normpath(os.path.join(PDF_DIR, file_path))
    pdf_dir_norm = os.path.normpath(PDF_DIR)

    if not full_path.startswith(pdf_dir_norm):
        raise HTTPException(403, detail="Access denied: path traversal attempt")

    if not os.path.exists(full_path):
        raise HTTPException(404, detail=f"PDF not found: {file_path}")

    if not full_path.lower().endswith('.pdf'):
        raise HTTPException(403, detail="Only PDF files are allowed")

    logger.info("📄 Serving PDF: %s", file_path)
    return FileResponse(full_path, media_type="application/pdf")


@app.get("/health")
async def health() -> Dict:
    """Health check endpoint with system status."""
    # Check Ollama connectivity
    ollama_ok = False
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        ollama_ok = resp.status_code == 200
    except Exception:
        pass

    # Check ChromaDB
    chroma_ok = False
    try:
        chroma_ok = collection.count() > 0
    except Exception:
        pass

    return {
        "status": "healthy" if (ollama_ok and chroma_ok) else "degraded",
        "timestamp": datetime.utcnow().isoformat(),
        "services": {
            "ollama": "✓" if ollama_ok else "✗",
            "chromadb": "✓" if chroma_ok else "✗",
        },
        "database": {
            "cases": unique_cases,
            "chunks": len(_docs),
            "collection": COLLECTION_NAME,
        },
        "anti_hallucination": {
            "enabled": True,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
        },
        "sessions": {
            "active": len(sessions),
            "max_history_turns": MAX_MEMORY_TURNS,
        },
        "files": {
            "pdf_folder": os.path.exists(PDF_DIR),
            "pdf_path": PDF_DIR,
            "pdfs_available": len(pdf_files),
        }
    }


@app.get("/stats")
async def get_stats() -> Dict:
    """Get system statistics."""
    total_turns = sum(len(h) // 2 for h in sessions.values())
    return {
        "sessions": {
            "active": len(sessions),
            "total_turns": total_turns,
        },
        "database": {
            "cases": unique_cases,
            "chunks": len(_docs),
        },
        "configuration": {
            "model": OLLAMA_MODEL,
            "embedding_model": EMBED_MODEL,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "top_k": TOP_K,
            "max_memory_turns": MAX_MEMORY_TURNS,
        },
        "timestamp": datetime.utcnow().isoformat(),
    }


# ─────────────────────────────────────────────
#  STARTUP & SHUTDOWN
# ─────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """Log startup information."""
    logger.info("🚀 Legal AI Chatbot Server starting...")
    logger.info("   Model: %s", OLLAMA_MODEL)
    logger.info("   Embedding: %s", EMBED_MODEL)
    logger.info("   Cases indexed: %d", unique_cases)


@app.on_event("shutdown")
async def shutdown_event():
    """Log shutdown information."""
    logger.info("⛔ Server shutting down...")
    logger.info("   Active sessions: %d", len(sessions))


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
        access_log=True
    )