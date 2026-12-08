from __future__ import annotations

import os
import re
import sqlite3
import logging
from io import BytesIO
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Optional, TypedDict
from uuid import uuid4

import requests
from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from pypdf import PdfReader


load_dotenv()
_LOGGER = logging.getLogger(__name__)


# -------------------
# 1. LLM + embeddings
# -------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0,
)

_QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "rag-chatbot-documents")
_QDRANT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_THREAD_METADATA: dict[str, dict] = {}
_ROOT = Path(__file__).resolve().parent
_RESUME_PATH = _ROOT / "frontend" / "public" / "Vivek_AI_Enginner.pdf"
_RESUME_TEXT: Optional[str] = None


@lru_cache(maxsize=1)
def _get_qdrant_client():
    """Connect lazily so chat startup does not depend on Qdrant being configured."""
    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip()
    if not url or not api_key:
        raise RuntimeError("QDRANT_URL and QDRANT_API_KEY must be configured to use PDF search.")

    from qdrant_client import QdrantClient

    return QdrantClient(
        url=url,
        api_key=api_key,
        cloud_inference=True,
        timeout=45,
    )


def _ensure_qdrant_collection() -> None:
    from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

    client = _get_qdrant_client()
    if not client.collection_exists(_QDRANT_COLLECTION):
        client.create_collection(
            collection_name=_QDRANT_COLLECTION,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
    client.create_payload_index(
        collection_name=_QDRANT_COLLECTION,
        field_name="thread_id",
        field_schema=PayloadSchemaType.KEYWORD,
        wait=True,
    )


def _thread_qdrant_filter(thread_id: str):
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    return Filter(
        must=[FieldCondition(key="thread_id", match=MatchValue(value=str(thread_id)))]
    )


def _load_thread_metadata(thread_id: str) -> dict:
    thread_id = str(thread_id)
    if thread_id in _THREAD_METADATA:
        return _THREAD_METADATA[thread_id]

    try:
        client = _get_qdrant_client()
        if not client.collection_exists(_QDRANT_COLLECTION):
            _THREAD_METADATA[thread_id] = {}
            return {}
        records, _ = client.scroll(
            collection_name=_QDRANT_COLLECTION,
            scroll_filter=_thread_qdrant_filter(thread_id),
            limit=1,
            with_payload=True,
            with_vectors=False,
        )
    except Exception as exc:
        _LOGGER.warning(
            "Could not load Qdrant metadata for thread %s (%s)",
            thread_id,
            type(exc).__name__,
        )
        return {}

    if not records:
        _THREAD_METADATA[thread_id] = {}
        return {}

    payload = records[0].payload or {}
    metadata = {
        "filename": payload.get("filename", "Uploaded PDF"),
        "documents": payload.get("document_pages", 0),
        "chunks": payload.get("document_chunks", 0),
    }
    _THREAD_METADATA[thread_id] = metadata
    return metadata


# -------------------
# 2. PDF retrieval
# -------------------

def _get_resume_text() -> Optional[str]:
    """Read and cache the short shared resume without needing embeddings."""
    global _RESUME_TEXT
    if _RESUME_TEXT is not None:
        return _RESUME_TEXT
    if not _RESUME_PATH.is_file():
        return None
    pages = PdfReader(str(_RESUME_PATH)).pages
    _RESUME_TEXT = "\n\n".join(
        text for page in pages if (text := (page.extract_text() or "").strip())
    )
    return _RESUME_TEXT or None


def is_roman_hinglish(text: str) -> bool:
    """Detect common Roman Hindi words mixed with English."""
    hindi_words = {
        "aap", "ap", "apka", "apki", "batao", "btao", "baare", "bare",
        "hai", "hain", "ho", "h", "kya", "ka", "ki", "ke", "mein",
        "me", "mera", "meri", "mere", "mujhe", "m", "nahi", "nahin",
        "aur", "se", "ko", "kaise", "kar", "karo", "kr", "sakte",
        "chahiye", "bta", "mujh", "kuch", "bhi", "kyu", "kyon",
    }
    words = set(re.findall(r"\b[a-z]+\b", text.lower()))
    return len(words & hindi_words) >= 2


def _is_resume_query(text: str) -> bool:
    terms = (
        "resume", "cv", "education", "educational", "qualification", "degree",
        "college", "university", "school", "skills", "experience", "career",
        "work history", "profile", "certificate", "padhai", "shiksha", "kaam",
        "naukri", "रिज्यूमे", "शिक्षा", "पढ़ाई", "कौशल", "अनुभव", "डिग्री",
        "योग्यता", "नौकरी", "बायोडाटा",
    )
    lower_text = text.lower()
    return any(term in lower_text for term in terms)


def rewrite_answer_in_hinglish(question: str, answer: str) -> str:
    """Rewrite a Devanagari answer in the user's Roman Hinglish style."""
    response = llm.invoke([
        SystemMessage(content=(
            "Rewrite the draft answer in natural Roman Hinglish, matching the user's "
            "way of writing Hindi with Latin letters and English words. Use Latin "
            "letters only; do not output any Devanagari characters. Preserve all "
            "facts and useful Markdown structure. Do not add or remove facts. Never "
            "label the answer as Hinglish or put '(Hinglish)' in a heading."
        )),
        HumanMessage(content=f"User's question:\n{question}\n\nDraft answer:\n{answer}"),
    ])
    content = response.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "") for part in content
            if isinstance(part, dict) and part.get("type", "text") == "text"
        ).strip()
    return str(content).strip()


def ingest_pdf(
    file_bytes: bytes,
    thread_id: str,
    filename: Optional[str] = None
) -> dict:
    """
    Store a PDF's chunks in Qdrant using Qdrant Cloud Inference.
    """

    if not file_bytes:
        raise ValueError("No bytes received for ingestion.")

    thread_id = str(thread_id)
    safe_filename = Path(filename or "Uploaded PDF").name
    pages = PdfReader(BytesIO(file_bytes)).pages
    docs = [
        Document(page_content=text, metadata={"page": page_number})
        for page_number, page in enumerate(pages, start=1)
        if (text := (page.extract_text() or "").strip())
    ]
    if not docs:
        raise ValueError("Could not extract readable text from this PDF.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    _ensure_qdrant_collection()

    from qdrant_client.models import Document as QdrantDocument, PointStruct

    client = _get_qdrant_client()
    client.delete(
        collection_name=_QDRANT_COLLECTION,
        points_selector=_thread_qdrant_filter(thread_id),
        wait=True,
    )

    for offset in range(0, len(chunks), 64):
        points = [
            PointStruct(
                id=str(uuid4()),
                vector=QdrantDocument(
                    text=chunk.page_content,
                    model=_QDRANT_EMBEDDING_MODEL,
                ),
                payload={
                    **chunk.metadata,
                    "thread_id": thread_id,
                    "filename": safe_filename,
                    "page_content": chunk.page_content,
                    "document_pages": len(docs),
                    "document_chunks": len(chunks),
                },
            )
            for chunk in chunks[offset : offset + 64]
        ]
        client.upsert(
            collection_name=_QDRANT_COLLECTION,
            points=points,
            wait=True,
        )

    _THREAD_METADATA[thread_id] = {
        "filename": safe_filename,
        "documents": len(docs),
        "chunks": len(chunks),
    }
    return {
        "filename": safe_filename,
        "documents": len(docs),
        "chunks": len(chunks),
    }


# -------------------
# 3. Tools
# -------------------

@tool
def web_search(query: str) -> str:
    """Search the web for current information."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return "Web search is unavailable: TAVILY_API_KEY is not configured."

    try:
        response = requests.post(
            "https://api.tavily.com/search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "search_depth": "basic",
                "max_results": 5,
                "include_answer": True,
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        return f"Web search failed: {exc}"
    except ValueError:
        return "Web search failed: Tavily returned an invalid response."

    results = []
    answer = data.get("answer")
    if answer:
        results.append(f"Tavily summary: {answer}")
    for result in data.get("results", []):
        title = result.get("title", "Untitled result")
        url = result.get("url", "")
        content = result.get("content", "")
        results.append(f"{title}\n{url}\n{content}")
    return "\n\n".join(results) or "Tavily did not find relevant results."


@tool
def calculator(
    first_num: float,
    second_num: float,
    operation: str
) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.

    Supported operations:
    add, sub, mul, div
    """

    try:

        if operation == "add":
            result = first_num + second_num

        elif operation == "sub":
            result = first_num - second_num

        elif operation == "mul":
            result = first_num * second_num

        elif operation == "div":

            if second_num == 0:
                return {
                    "error": "Division by zero is not allowed"
                }

            result = first_num / second_num

        else:
            return {
                "error": f"Unsupported operation '{operation}'"
            }

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }

    except Exception as e:

        return {
            "error": str(e)
        }


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a given symbol
    using Alpha Vantage.
    """

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return {
            "error": "ALPHA_VANTAGE_API_KEY is not configured."
        }

    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE"
        f"&symbol={symbol}"
        f"&apikey={api_key}"
    )

    try:

        response = requests.get(
            url,
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:

        return {
            "error": str(e)
        }


@tool
def rag_tool(
    query: str,
    thread_id: Optional[str] = None
) -> dict:
    """
    Retrieve relevant information from this chat's uploaded PDF and the owner's
    resume, which is available in every chat.

    Always include the thread_id when calling this tool.
    """

    context = []
    metadata = []
    source_files = []
    if thread_id and _load_thread_metadata(str(thread_id)):
        from qdrant_client.models import Document as QdrantDocument

        result = _get_qdrant_client().query_points(
            collection_name=_QDRANT_COLLECTION,
            query=QdrantDocument(text=query, model=_QDRANT_EMBEDDING_MODEL),
            query_filter=_thread_qdrant_filter(str(thread_id)),
            limit=4,
            with_payload=True,
        )
        for point in result.points:
            payload = point.payload or {}
            source = payload.get("filename", "Uploaded PDF")
            page_content = payload.get("page_content", "")
            if page_content:
                context.append(f"Source: {source}\n{page_content}")
                metadata.append({
                    key: value
                    for key, value in payload.items()
                    if key not in {"thread_id", "filename", "page_content", "document_pages", "document_chunks"}
                } | {"source_file": source, "score": point.score})
                if source not in source_files:
                    source_files.append(source)

    if _is_resume_query(query):
        resume_text = _get_resume_text()
        if resume_text:
            source_files.append(_RESUME_PATH.name)
            context.append(f"Source: {_RESUME_PATH.name}\n{resume_text}")
            metadata.append({"source_file": _RESUME_PATH.name})

    if not context:
        return {
            "error": (
                "No resume or document is available. "
                "Upload a PDF first."
            ),
            "query": query,
        }

    return {
        "query": query,
        "context": context,
        "metadata": metadata,
        "source_files": source_files,
    }


tools = [
    web_search,
    get_stock_price,
    calculator,
    rag_tool,
]


llm_with_tools = llm.bind_tools(tools)


# -------------------
# 4. State
# -------------------

class ChatState(TypedDict):
    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]


# -------------------
# 5. Nodes
# -------------------

def chat_node(
    state: ChatState,
    config=None
):
    """
    LLM node that may answer
    or request a tool call.
    """

    thread_id = None

    if config and isinstance(config, dict):

        thread_id = (
            config
            .get("configurable", {})
            .get("thread_id")
        )

    latest_user_message = next(
        (message for message in reversed(state["messages"]) if isinstance(message, HumanMessage)),
        None,
    )
    latest_user_text = (
        latest_user_message.content
        if latest_user_message and isinstance(latest_user_message.content, str)
        else ""
    )

    latest_user_index = next(
        (index for index in range(len(state["messages"]) - 1, -1, -1)
         if isinstance(state["messages"][index], HumanMessage)),
        -1,
    )
    current_turn_messages = (
        state["messages"][latest_user_index + 1:]
        if latest_user_index >= 0
        else []
    )
    rag_tool_already_ran = any(
        isinstance(message, ToolMessage) and message.name == "rag_tool"
        for message in current_turn_messages
    )
    has_uploaded_pdf = bool(thread_id and _load_thread_metadata(str(thread_id)))

    # Do not leave document retrieval to an LLM tool-selection decision. When
    # this conversation has an indexed PDF, route every new turn through the
    # existing rag_tool once before generating the answer. ToolNode executes it
    # in this graph invocation, so its exact ToolMessage is both passed to the
    # model and available to evaluation capture.
    if has_uploaded_pdf and not rag_tool_already_ran:
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "rag_tool",
                        "args": {
                            "query": latest_user_text,
                            "thread_id": str(thread_id),
                        },
                        "id": uuid4().hex,
                        "type": "tool_call",
                    }],
                )
            ]
        }

    system_content = (
            "You are a helpful AI assistant.\n\n"

            "Format responses in clean GitHub-flavored Markdown. Start with a direct "
            "answer or a brief summary, then organize details under clear headings. "
            "Use short paragraphs and concise bullet points, with one idea per bullet. "
            "For news and other grouped facts, use topic headings and bullets instead "
            "of a table. Do not use tables unless the user asks for one or a compact "
            "comparison truly needs it. Match the user's language and writing script. "
            "If the user writes Hindi in Latin letters (Hinglish), reply in natural "
            "Hinglish using Latin letters; do not switch to Devanagari. If the user "
            "writes Hindi in Devanagari, reply in Devanagari. If the user writes in "
            "English, reply in English. For mixed-language messages, follow the "
            "dominant language and script. Never include raw "
            "language labels such as '(Hinglish)' in headings or answers. "
            "HTML tags such as `<br>`.\n\n"

            "For questions about the uploaded PDF or the owner's resume, "
            "use the `rag_tool` and include the thread_id "
            f"`{thread_id}`. The owner's resume is available in every chat.\n\n"

            "For questions about a company, its people, policies, rules, or "
            "handbook-specific details, treat the uploaded PDF as the source of "
            "truth even when the user does not explicitly mention the document. "
            "Call `rag_tool` before answering. Answer these questions only from "
            "the retrieved document context. If the requested detail is absent, "
            "say the handbook does not specify it; do not fill gaps with general "
            "knowledge, assumptions, or web search. Keep handbook answers concise "
            "and do not add generic advice or examples not present in the document.\n\n"

            "You can use web search for current information, "
            "the stock price tool for stock information, "
            "and the calculator for arithmetic.\n\n"

            "If the user asks about a document, use the rag_tool before answering. "
            "The owner's resume is searchable even when no user PDF has been uploaded."
    )

    if is_roman_hinglish(latest_user_text):
        system_content += (
            "\n\nSTRICT SCRIPT RULE FOR THIS MESSAGE: The user wrote in Roman Hinglish. "
            "Write the entire answer in Roman Hinglish using Latin letters only. "
            "Do not use Devanagari anywhere, including headings or bullets."
        )

    if _is_resume_query(latest_user_text):
        resume_text = _get_resume_text()
        if resume_text:
            system_content += (
                "\n\nThe user is asking about the owner's resume. Use this extracted "
                "resume text as the source of truth and answer from it. Do not say "
                "the resume needs to be uploaded; it is already provided. If a detail "
                "is absent from this text, say that the resume does not specify it.\n"
                f"RESUME TEXT:\n{resume_text}"
            )

    if rag_tool_already_ran:
        system_content += (
            "\n\nThe rag_tool has already retrieved context for this exact user "
            "message. Use that ToolMessage as the retrieved evidence and do not "
            "call rag_tool again for this turn."
        )

    system_message = SystemMessage(content=system_content)

    messages = [
        system_message,
        *state["messages"]
    ]

    # Once retrieval has completed for the current turn, remove rag_tool from
    # the model's available tools so the same query cannot trigger a duplicate
    # search. Other existing tools remain available.
    active_model = (
        llm.bind_tools([candidate for candidate in tools if candidate.name != "rag_tool"])
        if rag_tool_already_ran
        else llm_with_tools
    )
    response = active_model.invoke(
        messages,
        config=config
    )

    # LangGraph checkpoints this message, so its ID remains stable in history.
    if not response.id:
        response.id = str(uuid4())

    return {
        "messages": [response]
    }


tool_node = ToolNode(tools)


# -------------------
# 6. Checkpointer
# -------------------

conn = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False
)

checkpointer = SqliteSaver(
    conn=conn
)


# -------------------
# 7. Graph
# -------------------

graph = StateGraph(ChatState)

graph.add_node(
    "chat_node",
    chat_node
)

graph.add_node(
    "tools",
    tool_node
)

graph.add_edge(
    START,
    "chat_node"
)

graph.add_conditional_edges(
    "chat_node",
    tools_condition
)

graph.add_edge(
    "tools",
    "chat_node"
)

chatbot = graph.compile(
    checkpointer=checkpointer
)


# -------------------
# 8. Helpers
# -------------------

def retrieve_all_threads():

    all_threads = set()

    for checkpoint in checkpointer.list(None):

        all_threads.add(
            checkpoint.config[
                "configurable"
            ]["thread_id"]
        )

    return list(all_threads)


def thread_has_document(
    thread_id: str
) -> bool:

    return bool(_load_thread_metadata(str(thread_id)))


def thread_document_metadata(
    thread_id: str
) -> dict:

    return _load_thread_metadata(str(thread_id))


def delete_thread(thread_id: str) -> None:
    """Delete a chat's saved checkpoints and its Qdrant PDF vectors."""
    thread_id = str(thread_id)
    checkpointer.delete_thread(thread_id)
    try:
        client = _get_qdrant_client()
        if client.collection_exists(_QDRANT_COLLECTION):
            client.delete(
                collection_name=_QDRANT_COLLECTION,
                points_selector=_thread_qdrant_filter(thread_id),
                wait=True,
            )
    except RuntimeError:
        pass
    _THREAD_METADATA.pop(thread_id, None)
