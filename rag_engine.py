from __future__ import annotations

import base64
import hashlib
import importlib
import io
import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import pandas as pd
from docx import Document
from PIL import Image, ImageOps, UnidentifiedImageError
from pypdf import PdfReader

st = importlib.import_module("streamlit")


# =============================================================================
# Configuration
# =============================================================================

APP_TITLE = "本機文件依據問答 Baseline"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "gemma4:e4b"
MODEL_CHOICES = ["gemma4:e4b", "gemma2:9b"]
VISION_MODEL_HINTS = ("gemma4", "llava", "bakllava", "moondream", "minicpm-v")
IMAGE_QUESTION_TERMS = ["圖片", "照片", "這張", "影像", "圖中", "image", "photo", "picture"]

EMBEDDING_MODEL_CANDIDATES = [
    "BAAI/bge-large-zh-v1.5",
    "BAAI/bge-m3",
    "intfloat/multilingual-e5-small",
    "sentence-transformers/all-MiniLM-L6-v2",
]
RERANKER_MODEL_CANDIDATES = [
    "BAAI/bge-reranker-large",
    "BAAI/bge-reranker-v2-m3",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "cross-encoder/ms-marco-MiniLM-L6-v2",
]

CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
EMBEDDING_CANDIDATE_K = 20
TOP_K_CHUNKS = 5
MAX_CHAT_IMAGES = 3
MAX_VISION_IMAGE_SIDE = 1024

DOCUMENT_TYPES = ["pdf", "docx", "txt", "md", "csv"]
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "gif"]
UPLOAD_TYPES = DOCUMENT_TYPES + IMAGE_TYPES

GROUNDED_SYSTEM_PROMPT = """
你是一個文件依據問答助理。請嚴格遵守：
1. 只能根據本次提供的「文件片段」回答，不要使用外部知識補空白。
2. 如果文件片段沒有足夠證據，請清楚回答「目前上傳文件中的證據不足，無法判定」。
3. 可以使用圖片作為輔助觀察，但圖片不能取代文件證據；如果答案依賴圖片，請明確標示那是圖片觀察。
4. 回答請使用繁體中文，除非使用者指定其他語言。
5. 引用文件時請使用片段標籤，例如 [R1]、[R2]；不要捏造未提供的來源。
""".strip()


@dataclass
class DocumentSegment:
    filename: str
    text: str
    location_label: str
    page: int | None = None
    row_range: str | None = None


@dataclass
class ParsedDocument:
    filename: str
    text: str
    note: str
    segments: list[DocumentSegment] = field(default_factory=list)


@dataclass
class TextChunk:
    filename: str
    index: int
    text: str
    location_label: str
    page: int | None = None
    row_range: str | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass
class RetrievalMatch:
    chunk: TextChunk
    embedding_score: float
    rerank_score: float | None
    reference_id: str


@dataclass
class CitationSource:
    reference_id: str
    filename: str
    chunk_index: int
    location_label: str
    embedding_score: float
    rerank_score: float | None
    snippet: str
    text: str
    page: int | None = None
    row_range: str | None = None
    char_start: int | None = None
    char_end: int | None = None


@dataclass
class ChatTurn:
    role: str
    content: str
    citations: list[CitationSource] = field(default_factory=list)


@dataclass
class AssistantResponse:
    content: str
    citations: list[CitationSource] = field(default_factory=list)


@dataclass
class UploadedImage:
    filename: str
    mime_type: str
    image_bytes: bytes
    width: int
    height: int
    vision_bytes: bytes


@dataclass
class ModelLoadResult:
    name: str | None
    model: Any | None
    messages: list[str]


def coerce_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value)
    return text if text else default


def coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def coerce_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def coerce_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def stored_value(source: Any, key: str, default: Any = None) -> Any:
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def normalize_citation_source(stored_source: Any) -> CitationSource:
    if isinstance(stored_source, CitationSource):
        return CitationSource(
            reference_id=stored_source.reference_id,
            filename=stored_source.filename,
            chunk_index=stored_source.chunk_index,
            location_label=stored_source.location_label,
            page=stored_source.page,
            row_range=stored_source.row_range,
            char_start=stored_source.char_start,
            char_end=stored_source.char_end,
            embedding_score=stored_source.embedding_score,
            rerank_score=stored_source.rerank_score,
            snippet=stored_source.snippet,
            text=stored_source.text,
        )

    page_value = stored_value(stored_source, "page", None)
    row_range_value = stored_value(stored_source, "row_range", None)
    char_start_value = stored_value(stored_source, "char_start", None)
    char_end_value = stored_value(stored_source, "char_end", None)

    return CitationSource(
        reference_id=coerce_str(stored_value(stored_source, "reference_id", "")),
        filename=coerce_str(stored_value(stored_source, "filename", "")),
        chunk_index=coerce_int(stored_value(stored_source, "chunk_index", 0)),
        location_label=coerce_str(stored_value(stored_source, "location_label", "")),
        embedding_score=coerce_float(stored_value(stored_source, "embedding_score", 0.0)),
        rerank_score=coerce_optional_float(stored_value(stored_source, "rerank_score", None)),
        snippet=coerce_str(stored_value(stored_source, "snippet", "")),
        text=coerce_str(stored_value(stored_source, "text", "")),
        page=coerce_int(page_value, default=0) if page_value is not None else None,
        row_range=coerce_str(row_range_value) if row_range_value is not None else None,
        char_start=coerce_int(char_start_value, default=0) if char_start_value is not None else None,
        char_end=coerce_int(char_end_value, default=0) if char_end_value is not None else None,
    )


def normalize_citation_sources(stored_sources: Any) -> list[CitationSource]:
    if stored_sources is None:
        return []
    if isinstance(stored_sources, (list, tuple)):
        return [normalize_citation_source(source) for source in stored_sources]
    return [normalize_citation_source(stored_sources)]


def serialize_citation_source(source: Any) -> dict[str, Any]:
    normalized = normalize_citation_source(source)
    return {
        "reference_id": normalized.reference_id,
        "filename": normalized.filename,
        "chunk_index": normalized.chunk_index,
        "location_label": normalized.location_label,
        "embedding_score": normalized.embedding_score,
        "rerank_score": normalized.rerank_score,
        "snippet": normalized.snippet,
        "text": normalized.text,
        "page": normalized.page,
        "row_range": normalized.row_range,
        "char_start": normalized.char_start,
        "char_end": normalized.char_end,
    }


def normalize_chat_turn(stored_turn: Any) -> ChatTurn:
    if isinstance(stored_turn, ChatTurn):
        return ChatTurn(
            role=stored_turn.role,
            content=stored_turn.content,
            citations=normalize_citation_sources(stored_turn.citations),
        )

    if isinstance(stored_turn, dict) or (hasattr(stored_turn, "role") and hasattr(stored_turn, "content")):
        return ChatTurn(
            role=coerce_str(stored_value(stored_turn, "role", "assistant"), "assistant"),
            content=coerce_str(stored_value(stored_turn, "content", "")),
            citations=normalize_citation_sources(stored_value(stored_turn, "citations", [])),
        )

    if isinstance(stored_turn, tuple) and len(stored_turn) >= 2:
        return ChatTurn(role=coerce_str(stored_turn[0], "assistant"), content=coerce_str(stored_turn[1], ""), citations=[])
    return ChatTurn(role="assistant", content=coerce_str(stored_turn, ""), citations=[])


def serialize_chat_turn(turn: Any) -> dict[str, Any]:
    normalized = normalize_chat_turn(turn)
    return {
        "role": normalized.role,
        "content": normalized.content,
        "citations": [serialize_citation_source(source) for source in normalized.citations],
    }


# =============================================================================
# State
# =============================================================================

def init_state() -> None:
    defaults: dict[str, Any] = {
        "documents": [],
        "chunks": [],
        "chunk_embeddings": None,
        "embedding_model_name": None,
        "images": [],
        "messages": [],
        "parse_messages": [],
        "retrieval_messages": [],
        "image_reports": [],
        "upload_signature": (),
        "citation_widget_keys": set(),
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_citation_state() -> None:
    widget_keys = set(st.session_state.get("citation_widget_keys", set()))
    widget_keys.update(key for key in list(st.session_state.keys()) if str(key).startswith("citation-select-"))
    for key in widget_keys:
        if key in st.session_state:
            del st.session_state[key]
    st.session_state.citation_widget_keys = set()


def clear_session_data() -> None:
    clear_citation_state()
    st.session_state.documents = []
    st.session_state.chunks = []
    st.session_state.chunk_embeddings = None
    st.session_state.embedding_model_name = None
    st.session_state.images = []
    st.session_state.messages = []
    st.session_state.parse_messages = []
    st.session_state.retrieval_messages = []
    st.session_state.image_reports = []
    st.session_state.upload_signature = ()


# =============================================================================
# File parsing
# =============================================================================

class ParseError(Exception):
    """Friendly parsing error shown in the Streamlit UI."""


def check_file_size(filename: str, size: int | None) -> None:
    return None


def checked_upload_bytes(uploaded_file: Any) -> bytes:
    return uploaded_file.getvalue()


def clean_text(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def redact_sensitive(text: str) -> str:
    redacted = re.sub(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[email hidden]", text)
    redacted = re.sub(r"(?<!\d)09\d{2}[-\s]?\d{3}[-\s]?\d{3}(?!\d)", "[phone hidden]", redacted)
    redacted = re.sub(r"(?<!\d)\(?0\d{1,2}\)?[-\s]?\d{3,4}[-\s]?\d{3,4}(?!\d)", "[phone hidden]", redacted)
    return redacted


def build_parsed_document(
    filename: str,
    raw_segments: list[DocumentSegment],
    note_prefix: str = "",
) -> ParsedDocument:
    segments: list[DocumentSegment] = []
    total_chars = 0

    for segment in raw_segments:
        segment_text = clean_text(segment.text)
        if not segment_text:
            continue
        segments.append(
            DocumentSegment(
                filename=segment.filename,
                text=segment_text,
                location_label=segment.location_label,
                page=segment.page,
                row_range=segment.row_range,
            )
        )
        total_chars += len(segment_text)

    if not segments:
        raise ParseError(f"{filename} 沒有讀到可用文字。")

    note_parts = [
        part
        for part in [
            note_prefix,
            f"已完整建立 {len(segments):,} 個文字區段，共 {total_chars:,} 個字元。",
            "大型文件可能較慢。",
        ]
        if part
    ]

    return ParsedDocument(
        filename=filename,
        text="\n\n".join(segment.text for segment in segments),
        note=" ".join(note_parts),
        segments=segments,
    )


def parse_pdf(filename: str, file_bytes: bytes) -> ParsedDocument:
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ParseError(f"{filename} 不是可讀取的 PDF，或檔案已損壞。") from exc

    page_count = len(reader.pages)
    segments: list[DocumentSegment] = []
    for page_number in range(page_count):
        try:
            page_text = reader.pages[page_number].extract_text() or ""
        except Exception as exc:
            raise ParseError(f"{filename} 第 {page_number + 1} 頁讀取失敗。") from exc
        segments.append(
            DocumentSegment(
                filename=filename,
                text=page_text,
                location_label=f"第 {page_number + 1} 頁",
                page=page_number + 1,
            )
        )

    note_prefix = f"PDF 共 {page_count:,} 頁，已全部讀取。"
    return build_parsed_document(filename, segments, note_prefix=note_prefix)


def parse_docx(filename: str, file_bytes: bytes) -> ParsedDocument:
    try:
        document = Document(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ParseError(f"{filename} 不是可讀取的 DOCX，或檔案已損壞。") from exc

    segments: list[DocumentSegment] = []
    paragraph_index = 1
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            segments.append(
                DocumentSegment(
                    filename=filename,
                    text=paragraph.text,
                    location_label=f"段落 {paragraph_index}",
                )
            )
            paragraph_index += 1

    for table_index, table in enumerate(document.tables, start=1):
        for row_index, row in enumerate(table.rows, start=1):
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                segments.append(
                    DocumentSegment(
                        filename=filename,
                        text=" | ".join(cells),
                        location_label=f"表格 {table_index}，列 {row_index}",
                        row_range=str(row_index),
                    )
                )
    return build_parsed_document(filename, segments)


def parse_text_file(filename: str, file_bytes: bytes) -> ParsedDocument:
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ParseError(f"{filename} 需要是 UTF-8 編碼的文字檔。") from exc

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        paragraphs = [text]
    segments = [
        DocumentSegment(filename=filename, text=paragraph, location_label=f"段落 {index}")
        for index, paragraph in enumerate(paragraphs, start=1)
    ]
    return build_parsed_document(filename, segments)


def parse_csv_summary(filename: str, file_bytes: bytes) -> ParsedDocument:
    try:
        dataframe = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ParseError(f"{filename} 不是可讀取的 CSV，請確認分隔符號與編碼。") from exc

    summary_lines = [
        f"CSV 檔名：{filename}",
        f"資料列數：{len(dataframe):,}",
        f"欄位數：{len(dataframe.columns):,}",
        "欄位名稱：" + ", ".join(str(column) for column in dataframe.columns),
        "欄位型態：",
    ]
    summary_lines.extend(f"- {column}: {dtype}" for column, dtype in dataframe.dtypes.items())
    summary_lines.append("缺漏值數量：")
    summary_lines.extend(f"- {column}: {int(count)}" for column, count in dataframe.isna().sum().items())

    segments = [
        DocumentSegment(
            filename=filename,
            text="\n".join(summary_lines),
            location_label="CSV 摘要",
        )
    ]
    for row_position, (_, row) in enumerate(dataframe.iterrows(), start=1):
        row_text = "; ".join(f"{column}: {redact_sensitive(str(row[column]))}" for column in dataframe.columns)
        segments.append(
            DocumentSegment(
                filename=filename,
                text=row_text,
                location_label=f"CSV 第 {row_position} 列",
                row_range=str(row_position),
            )
        )

    note_prefix = f"CSV 共 {len(dataframe):,} 列，已建立摘要與全部 row-level chunks。"
    return build_parsed_document(filename, segments, note_prefix=note_prefix)


def parse_document_upload(uploaded_file: Any) -> ParsedDocument:
    filename = uploaded_file.name
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    file_bytes = checked_upload_bytes(uploaded_file)

    if suffix == "pdf":
        return parse_pdf(filename, file_bytes)
    if suffix == "docx":
        return parse_docx(filename, file_bytes)
    if suffix in {"txt", "md"}:
        return parse_text_file(filename, file_bytes)
    if suffix == "csv":
        return parse_csv_summary(filename, file_bytes)
    raise ParseError(f"{filename} 不是支援的文件格式。")


def normalize_image_for_vision(filename: str, image_bytes: bytes) -> tuple[int, int, bytes]:
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened_image:
            preview = ImageOps.exif_transpose(opened_image)
            width, height = preview.size
            if width <= 0 or height <= 0:
                raise ParseError(f"{filename} 圖片尺寸異常，無法讀取。")

            normalized = preview.convert("RGB")
            normalized.thumbnail((MAX_VISION_IMAGE_SIDE, MAX_VISION_IMAGE_SIDE))
            output = io.BytesIO()
            normalized.save(output, format="PNG", optimize=True)
            return width, height, output.getvalue()
    except UnidentifiedImageError as exc:
        raise ParseError(f"{filename} 不是可讀取的圖片檔。") from exc
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(f"{filename} 圖片讀取失敗。") from exc


def parse_image_upload(uploaded_file: Any) -> UploadedImage:
    filename = uploaded_file.name
    image_bytes = checked_upload_bytes(uploaded_file)
    width, height, vision_bytes = normalize_image_for_vision(filename, image_bytes)
    mime_type = getattr(uploaded_file, "type", "") or "image/unknown"
    return UploadedImage(
        filename=filename,
        mime_type=mime_type,
        image_bytes=image_bytes,
        width=width,
        height=height,
        vision_bytes=vision_bytes,
    )


# =============================================================================
# Chunking, embeddings, and retrieval
# =============================================================================

def chunk_text(document: ParsedDocument) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    chunk_index = 1
    for segment in document.segments:
        start = 0
        while start < len(segment.text):
            end = min(start + CHUNK_SIZE, len(segment.text))
            chunk = segment.text[start:end].strip()
            if chunk:
                location = segment.location_label
                if len(segment.text) > CHUNK_SIZE:
                    location = f"{location}，字元 {start + 1}-{end}"
                chunks.append(
                    TextChunk(
                        filename=document.filename,
                        index=chunk_index,
                        text=chunk,
                        location_label=location,
                        page=segment.page,
                        row_range=segment.row_range,
                        char_start=start + 1,
                        char_end=end,
                    )
                )
                chunk_index += 1
            if end >= len(segment.text):
                break
            start = max(0, end - CHUNK_OVERLAP)
    return chunks


def rebuild_chunks() -> None:
    all_chunks: list[TextChunk] = []
    for document in st.session_state.documents:
        all_chunks.extend(chunk_text(document))
    st.session_state.chunks = all_chunks
    st.session_state.chunk_embeddings = None
    st.session_state.embedding_model_name = None


@st.cache_resource(show_spinner=False)
def load_embedding_model() -> ModelLoadResult:
    messages: list[str] = []
    try:
        sentence_transformers = importlib.import_module("sentence_transformers")
    except ImportError as exc:
        return ModelLoadResult(
            name=None,
            model=None,
            messages=[f"⚠️ 無法匯入 sentence-transformers：{exc}。請確認已安裝 requirements.txt。"],
        )
    sentence_transformer = sentence_transformers.SentenceTransformer

    for model_name in EMBEDDING_MODEL_CANDIDATES:
        try:
            model = sentence_transformer(model_name, local_files_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            messages.append(f"⚠️ Embedding 模型 `{model_name}` 無法從本機快取載入：{exc}")
            continue
        if messages:
            messages.append(f"ℹ️ 已改用 embedding fallback：`{model_name}`。")
        else:
            messages.append(f"✅ Embedding 模型：`{model_name}`。")
        return ModelLoadResult(name=model_name, model=model, messages=messages)

    messages.append("⚠️ 所有 embedding 模型都無法從本機快取載入，文件檢索暫時無法使用；請先預下載模型。")
    return ModelLoadResult(name=None, model=None, messages=messages)


@st.cache_resource(show_spinner=False)
def load_reranker_model() -> ModelLoadResult:
    messages: list[str] = []
    try:
        sentence_transformers = importlib.import_module("sentence_transformers")
    except ImportError as exc:
        return ModelLoadResult(
            name=None,
            model=None,
            messages=[f"⚠️ 無法匯入 CrossEncoder：{exc}。將只使用 embedding 排名。"],
        )
    cross_encoder = sentence_transformers.CrossEncoder

    for model_name in RERANKER_MODEL_CANDIDATES:
        try:
            model = cross_encoder(model_name, local_files_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            messages.append(f"⚠️ Reranker `{model_name}` 無法從本機快取載入：{exc}")
            continue
        if messages:
            messages.append(f"ℹ️ 已改用 reranker fallback：`{model_name}`。")
        else:
            messages.append(f"✅ Reranker：`{model_name}`。")
        return ModelLoadResult(name=model_name, model=model, messages=messages)

    messages.append("⚠️ 所有 reranker 都無法從本機快取載入，將只使用 embedding 排名；請先預下載模型。")
    return ModelLoadResult(name=None, model=None, messages=messages)


def prepare_embedding_text(text: str, model_name: str, *, is_query: bool) -> str:
    if model_name.startswith("intfloat/"):
        prefix = "query: " if is_query else "passage: "
        return f"{prefix}{text}"
    return text


def encode_with_embedding_model(texts: list[str], *, is_query: bool) -> np.ndarray | None:
    load_result = load_embedding_model()
    if load_result.model is None or load_result.name is None:
        st.session_state.retrieval_messages = load_result.messages
        return None

    prepared_texts = [prepare_embedding_text(text, load_result.name, is_query=is_query) for text in texts]
    try:
        embeddings = load_result.model.encode(
            prepared_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        st.session_state.retrieval_messages = load_result.messages + [f"⚠️ Embedding 編碼失敗：{exc}"]
        return None
    return np.asarray(embeddings, dtype=np.float32)


def rebuild_chunk_embeddings() -> None:
    chunks = list(st.session_state.chunks)
    if not chunks:
        st.session_state.chunk_embeddings = None
        st.session_state.embedding_model_name = None
        st.session_state.retrieval_messages = []
        return

    embeddings = encode_with_embedding_model([chunk.text for chunk in chunks], is_query=False)
    load_result = load_embedding_model()
    if embeddings is None or load_result.name is None:
        st.session_state.chunk_embeddings = None
        st.session_state.embedding_model_name = None
        return

    st.session_state.chunk_embeddings = embeddings
    st.session_state.embedding_model_name = load_result.name
    st.session_state.retrieval_messages = load_result.messages + [
        f"✅ 已在本次工作階段記憶體建立 {len(chunks):,} 個 chunk embeddings。"
    ]


def ensure_chunk_embeddings() -> bool:
    embeddings = st.session_state.get("chunk_embeddings")
    chunks = st.session_state.get("chunks", [])
    if embeddings is not None and len(embeddings) == len(chunks):
        return True
    rebuild_chunk_embeddings()
    embeddings = st.session_state.get("chunk_embeddings")
    return embeddings is not None and len(embeddings) == len(chunks)


def retrieve_chunks(question: str, chunks: list[TextChunk]) -> list[RetrievalMatch]:
    if not chunks:
        return []
    if not ensure_chunk_embeddings():
        return []

    query_embedding = encode_with_embedding_model([question], is_query=True)
    if query_embedding is None:
        return []

    chunk_embeddings = np.asarray(st.session_state.chunk_embeddings, dtype=np.float32)
    similarity_scores = chunk_embeddings @ query_embedding[0]
    candidate_count = min(EMBEDDING_CANDIDATE_K, len(chunks))
    candidate_indices = np.argsort(-similarity_scores)[:candidate_count]

    candidates = [
        RetrievalMatch(
            chunk=chunks[int(index)],
            embedding_score=float(similarity_scores[int(index)]),
            rerank_score=None,
            reference_id="",
        )
        for index in candidate_indices
    ]

    rerank_result = load_reranker_model()
    retrieval_messages = list(st.session_state.get("retrieval_messages", [])) + rerank_result.messages
    if rerank_result.model is not None:
        try:
            rerank_scores = rerank_result.model.predict([(question, match.chunk.text) for match in candidates])
        except (OSError, RuntimeError, ValueError) as exc:
            retrieval_messages.append(f"⚠️ Reranker 推論失敗：{exc}。將只使用 embedding 排名。")
        else:
            for match, score in zip(candidates, rerank_scores, strict=True):
                match.rerank_score = float(score)

    candidates.sort(
        key=lambda match: (
            match.rerank_score if match.rerank_score is not None else match.embedding_score,
            match.embedding_score,
        ),
        reverse=True,
    )
    final_matches = candidates[:TOP_K_CHUNKS]
    for index, match in enumerate(final_matches, start=1):
        match.reference_id = f"R{index}"
    st.session_state.retrieval_messages = deduplicate_messages(retrieval_messages)
    return final_matches


def deduplicate_messages(messages: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for message in messages:
        if message not in seen:
            seen.add(message)
            result.append(message)
    return result


def snippet(text: str, limit: int = 220) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def format_score(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def build_source_context(matches: list[RetrievalMatch]) -> str:
    context_blocks: list[str] = []
    for match in matches:
        chunk = match.chunk
        context_blocks.append(
            "\n".join(
                [
                    f"[{match.reference_id}] 文件：{chunk.filename}",
                    f"chunk：{chunk.index}",
                    f"位置：{chunk.location_label}",
                    f"embedding score：{format_score(match.embedding_score)}",
                    f"rerank score：{format_score(match.rerank_score)}",
                    "內容：",
                    chunk.text,
                ]
            )
        )
    return "\n\n".join(context_blocks)


def format_references(matches: list[RetrievalMatch], title: str = "參考來源") -> str:
    if not matches:
        return f"{title}：\n- 無。目前沒有可引用的文件片段。"

    lines = [f"{title}："]
    for match in matches:
        chunk = match.chunk
        details = [f"文件 `{chunk.filename}`", f"chunk {chunk.index}", f"位置：{chunk.location_label}"]
        if chunk.page is not None:
            details.append(f"頁碼：{chunk.page}")
        if chunk.row_range is not None:
            details.append(f"列：{chunk.row_range}")
        details.append(f"embedding score：{format_score(match.embedding_score)}")
        details.append(f"rerank score：{format_score(match.rerank_score)}")
        details.append(f"snippet：{snippet(chunk.text)}")
        lines.append(f"- [{match.reference_id}] " + "；".join(details))
    return "\n".join(lines)


def citation_source_from_match(match: RetrievalMatch) -> CitationSource:
    chunk = match.chunk
    return CitationSource(
        reference_id=match.reference_id,
        filename=chunk.filename,
        chunk_index=chunk.index,
        location_label=chunk.location_label,
        page=chunk.page,
        row_range=chunk.row_range,
        char_start=chunk.char_start,
        char_end=chunk.char_end,
        embedding_score=match.embedding_score,
        rerank_score=match.rerank_score,
        snippet=snippet(chunk.text),
        text=chunk.text,
    )


def extract_reference_ids(answer: str) -> set[str]:
    return set(re.findall(r"\[(R\d+)\]", answer))


def references_for_answer(answer: str, matches: list[RetrievalMatch]) -> str:
    used_ids = extract_reference_ids(answer)
    if used_ids:
        used_matches = [match for match in matches if match.reference_id in used_ids]
        return format_references(used_matches)
    if matches:
        return format_references(matches, title="檢索到的候選來源（模型未在回答中標出引用）")
    return format_references([])


def citation_sources_for_answer(answer: str, matches: list[RetrievalMatch]) -> list[CitationSource]:
    used_ids = extract_reference_ids(answer)
    if used_ids:
        used_matches = [match for match in matches if match.reference_id in used_ids]
        return [citation_source_from_match(match) for match in used_matches]
    return [citation_source_from_match(match) for match in matches]


def format_retrieval_status() -> str:
    messages = st.session_state.get("retrieval_messages", [])
    notable = [message for message in messages if message.startswith(("⚠️", "ℹ️"))]
    if not notable:
        return ""
    return "檢索狀態：\n" + "\n".join(f"- {message}" for message in notable)


def escape_markdown_text(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>])", r"\\\1", text)


def question_mentions_image(question: str) -> bool:
    normalized = question.lower().replace(" ", "")
    return any(term.lower().replace(" ", "") in normalized for term in IMAGE_QUESTION_TERMS)


def build_image_chat_context(model: str, question: str) -> tuple[str, list[str], list[str]]:
    uploaded_images = list(st.session_state.images)[-MAX_CHAT_IMAGES:]
    if not uploaded_images:
        return "", [], []

    image_hints = [f"圖片：{image.filename}（{image.width} x {image.height}）" for image in uploaded_images]
    image_list = "\n".join(f"- {hint}" for hint in image_hints)

    if not question_mentions_image(question):
        context = f"使用者有上傳圖片，但本題沒有明確詢問圖片；請優先依據文件證據回答。\n{image_list}"
        return context, [], image_hints

    if not model_supports_vision(model):
        context = f"""
使用者已上傳圖片，但目前選擇的模型 `{model}` 不支援圖片輸入。
已上傳圖片：
{image_list}
如果問題需要圖片內容，請提醒使用者改用 `{DEFAULT_MODEL}`。
""".strip()
        return context, [], image_hints

    context = f"""
以下是使用者已上傳、會跟本次問題一起送入模型的圖片：
{image_list}

圖片只能作為輔助觀察；若文件片段沒有證據，請不要把圖片觀察寫成文件結論。
""".strip()
    image_payloads = [image_to_base64(image.vision_bytes) for image in uploaded_images]
    return context, image_payloads, image_hints


# =============================================================================
# Ollama calls
# =============================================================================

def call_ollama_chat(model: str, messages: list[dict[str, Any]], images: list[str] | None = None) -> str:
    outbound_messages = [dict(message) for message in messages]
    if images:
        outbound_messages[-1]["images"] = images

    payload = {
        "model": model,
        "messages": outbound_messages,
        "stream": False,
        "options": {"temperature": 0.2},
    }
    request = Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        opener = build_opener(ProxyHandler({}))
        with opener.open(request, timeout=120) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama 回應錯誤：HTTP {exc.code}，{detail}") from exc
    except URLError as exc:
        raise RuntimeError("連不到 Ollama，請確認 `ollama serve` 已在本機啟動。") from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama 回應逾時，請稍後再試或換較短的問題。") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama 回傳格式無法解析。") from exc

    message = response_data.get("message", {})
    content = message.get("content", "")
    if not content.strip():
        raise RuntimeError("Ollama 沒有回傳文字內容。")
    return content.strip()


def answer_with_ollama(model: str, question: str) -> AssistantResponse:
    matches = retrieve_chunks(question, st.session_state.chunks)
    context = build_source_context(matches)
    image_context, image_payloads, image_hints = build_image_chat_context(model, question)

    if st.session_state.images and not model_supports_vision(model) and question_mentions_image(question):
        image_list = "\n".join(f"- {hint}" for hint in image_hints)
        parts = [
            f"我有看到已上傳圖片，但目前選擇的 `{model}` 不是支援圖片輸入的模型。",
            f"請在左側模型選單改用 `{DEFAULT_MODEL}` 後，再問圖片內容。",
            f"目前已上傳：\n{image_list}",
            format_references(matches),
        ]
        return AssistantResponse(
            content="\n\n".join(parts),
            citations=[citation_source_from_match(match) for match in matches],
        )

    if not matches and not image_payloads:
        parts = [
            "目前上傳文件中的證據不足，無法判定。",
            format_references([]),
        ]
        return AssistantResponse(content="\n\n".join(parts), citations=[])

    if matches:
        document_context = f"""
以下是從使用者上傳文件中檢索並 rerank 後的片段。回答必須只依據這些片段：

{context}
""".strip()
    else:
        document_context = "目前沒有找到可用的上傳文件片段；請明確說文件證據不足，不要假裝讀過不存在的文件。"

    image_section = image_context or "目前沒有上傳圖片；不要假裝看過圖片。"
    user_prompt = f"""
使用者問題：{question}

文件資料：
{document_context}

圖片資料：
{image_section}

請遵守：
- 優先依據文件片段回答；資料不足要明說，不要編造。
- 如果使用圖片，請把圖片內容標示為輔助觀察，且不得替代文件證據。
- 使用 [R1]、[R2] 這類標籤標明根據哪些文件片段回答。
""".strip()

    messages = [
        {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    answer = call_ollama_chat(model, messages, images=image_payloads)
    parts = [answer, references_for_answer(answer, matches)]
    return AssistantResponse(
        content="\n\n".join(parts),
        citations=citation_sources_for_answer(answer, matches),
    )


# =============================================================================
# Image analysis
# =============================================================================

def model_supports_vision(model: str) -> bool:
    normalized = model.lower()
    return any(hint in normalized for hint in VISION_MODEL_HINTS)


def image_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("ascii")


def analyze_image_with_ollama(model: str, uploaded_image: UploadedImage) -> str:
    prompt = f"""
請用繁體中文描述這張圖片可直接觀察到的內容，並避免推測看不到的資訊。

圖片檔名：{uploaded_image.filename}
圖片大小：{uploaded_image.width} x {uploaded_image.height}

請遵守：
- 這只是圖片輔助說明，不是文件證據。
- 不要做身份、意圖、專業結論或高風險判斷。
- 如果圖片需要搭配文件才能回答，請明確說需要文件證據。
""".strip()
    messages = [
        {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    return call_ollama_chat(model, messages, images=[image_to_base64(uploaded_image.vision_bytes)])


# =============================================================================
# UI
# =============================================================================

def render_sidebar() -> str:
    st.sidebar.header("設定")
    model = st.sidebar.selectbox(
        "Ollama 聊天模型",
        MODEL_CHOICES,
        index=MODEL_CHOICES.index(DEFAULT_MODEL),
        help="預設使用 gemma4:e4b。gemma2:9b 不是視覺模型，不能分析圖片。",
    )
    st.sidebar.caption(f"Ollama API：`{OLLAMA_CHAT_URL}`，`stream: false`")
    st.sidebar.divider()
    st.sidebar.write("本機檢索模型")
    st.sidebar.caption(
        "Embedding 優先順序：`BAAI/bge-large-zh-v1.5` → `BAAI/bge-m3` → "
        "`intfloat/multilingual-e5-small` → `sentence-transformers/all-MiniLM-L6-v2`。"
    )
    st.sidebar.caption(
        "Reranker 優先順序：`BAAI/bge-reranker-large` → `BAAI/bge-reranker-v2-m3` → "
        "`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` → `cross-encoder/ms-marco-MiniLM-L6-v2`。"
    )
    st.sidebar.divider()
    st.sidebar.write("文件處理")
    st.sidebar.caption(
        "這個 app 不做人為單檔、頁數、字數或 chunk 上限；大型文件可能較慢。"
        "若 Streamlit 預設上傳額度不足，請用 `--server.maxUploadSize` 或 `.streamlit/config.toml` 調高。"
    )
    if st.sidebar.button("清除本次資料", type="secondary"):
        clear_session_data()
        st.rerun()
    return model


def render_disclaimer() -> None:
    st.info(
        "這是本機文件依據問答 baseline。回答應只根據你本次上傳的文件片段；"
        "如果證據不足，系統會要求模型明說不足。上傳內容只保存在目前 Streamlit 工作階段記憶體中。",
        icon="📎",
    )


def process_uploads(uploaded_files: list[Any]) -> None:
    clear_citation_state()
    st.session_state.documents = []
    st.session_state.chunks = []
    st.session_state.chunk_embeddings = None
    st.session_state.embedding_model_name = None
    st.session_state.images = []
    st.session_state.messages = []
    st.session_state.parse_messages = []
    st.session_state.retrieval_messages = []
    st.session_state.image_reports = []

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        try:
            if suffix in DOCUMENT_TYPES:
                document = parse_document_upload(uploaded_file)
                st.session_state.documents.append(document)
                st.session_state.parse_messages.append(f"✅ {filename}：{document.note}")
            elif suffix in IMAGE_TYPES:
                uploaded_image = parse_image_upload(uploaded_file)
                st.session_state.images.append(uploaded_image)
                st.session_state.parse_messages.append(
                    f"✅ {filename}：圖片 {uploaded_image.width} x {uploaded_image.height}，已放入本次工作階段。"
                )
            else:
                st.session_state.parse_messages.append(f"⚠️ {filename}：不支援的檔案格式。")
        except ParseError as exc:
            st.session_state.parse_messages.append(f"⚠️ {exc}")

    rebuild_chunks()
    if st.session_state.chunks:
        st.session_state.parse_messages.append(
            f"ℹ️ 已建立 {len(st.session_state.chunks):,} 個文字片段並納入檢索；大型文件可能較慢。"
        )
        rebuild_chunk_embeddings()


def build_upload_signature(uploaded_files: list[Any] | None) -> tuple[str, ...]:
    if not uploaded_files:
        return ()
    signatures: list[str] = []
    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        size = getattr(uploaded_file, "size", None)
        mime_type = getattr(uploaded_file, "type", "")
        file_bytes = uploaded_file.getvalue()
        digest = hashlib.sha256(file_bytes).hexdigest()
        signatures.append(f"{filename}:{size or 0}:{mime_type}:{digest}")
    return tuple(signatures)


def render_status_messages(messages: list[str]) -> None:
    for message in messages:
        safe_message = escape_markdown_text(message)
        if message.startswith("✅"):
            st.success(safe_message)
        elif message.startswith("ℹ️"):
            st.info(safe_message)
        else:
            st.warning(safe_message)


def citation_option_label(source: CitationSource) -> str:
    return f"[{source.reference_id}] {source.filename} — chunk {source.chunk_index}，{source.location_label}"


def render_citation_viewer(message_index: int, citations: list[CitationSource]) -> None:
    if not citations:
        return

    st.caption("可點選下方來源查看引用原文；純文字參考來源仍保留在回答內容中。")
    options = list(range(len(citations)))
    widget_key = f"citation-select-{message_index}"
    st.session_state.citation_widget_keys.add(widget_key)
    selected_index = st.radio(
        "選擇來源",
        options,
        format_func=lambda index: citation_option_label(citations[index]),
        key=widget_key,
        horizontal=True,
        label_visibility="collapsed",
    )
    source = citations[int(selected_index)]

    with st.expander(f"來源檢視器：[{source.reference_id}] {source.filename}", expanded=True):
        st.text(f"檔名：{source.filename}")
        st.text(f"位置：chunk {source.chunk_index}，{source.location_label}")
        if source.page is not None:
            st.text(f"頁碼：{source.page}")
        if source.row_range is not None:
            st.text(f"列：{source.row_range}")
        if source.char_start is not None and source.char_end is not None:
            st.text(f"字元：{source.char_start}-{source.char_end}")
        st.text(f"embedding score：{format_score(source.embedding_score)}")
        st.text(f"rerank score：{format_score(source.rerank_score)}")
        st.text("snippet：")
        st.text(source.snippet)
        st.text_area(
            f"引用原文（[{source.reference_id}] 對應文字，已框選標示）",
            value=source.text,
            height=220,
            disabled=True,
            key=f"citation-text-{message_index}-{source.reference_id}",
        )


def render_chat_turn(message_index: int, turn: ChatTurn) -> None:
    with st.chat_message(turn.role):
        st.text(turn.content)
        if turn.role == "assistant":
            render_citation_viewer(message_index, turn.citations)


def render_upload_area(model: str) -> None:
    uploaded_files = st.file_uploader(
        "上傳文件或圖片",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        help="文件與圖片只會讀到記憶體中的本次工作階段，不會寫入 data/tmp 或 data/vector_store；若 Streamlit 預設上傳額度不足，請用 `--server.maxUploadSize` 或 `.streamlit/config.toml` 調高。",
    )
    current_signature = build_upload_signature(uploaded_files)
    if current_signature and current_signature != st.session_state.upload_signature:
        with st.spinner("正在解析檔案並建立本機 embeddings..."):
            process_uploads(uploaded_files or [])
            st.session_state.upload_signature = current_signature
    elif not current_signature and st.session_state.upload_signature:
        clear_session_data()

    st.caption(
        "上傳後會自動解析文件、切成 chunk，並在本次 session 記憶體中建立 embeddings；大型文件可能較慢。"
        f"圖片會先轉成 PNG，問答頁最多附上最近 {MAX_CHAT_IMAGES} 張圖片。"
    )
    if st.button("重新讀取上傳檔案", type="secondary", disabled=not uploaded_files):
        with st.spinner("正在重新解析檔案並建立本機 embeddings..."):
            process_uploads(uploaded_files or [])
            st.session_state.upload_signature = current_signature

    render_status_messages(st.session_state.parse_messages)
    render_status_messages(st.session_state.retrieval_messages)

    if st.session_state.documents:
        st.subheader("已讀取文件")
        for document in st.session_state.documents:
            st.text(f"- {document.filename}：{document.note}")
        st.caption(f"目前可檢索片段：{len(st.session_state.chunks)} 個")

    if st.session_state.images:
        st.subheader("圖片預覽與分析")
        st.caption(
            f"圖片是文件問答的輔助資訊；你也可以到問答頁直接問圖片內容，系統會附上最近 {MAX_CHAT_IMAGES} 張圖片。"
        )
        if not model_supports_vision(model):
            st.info(f"目前選擇 `{model}`，這不是支援圖片的模型。請改用 `{DEFAULT_MODEL}` 再分析圖片。")
        for image_index, uploaded_image in enumerate(st.session_state.images):
            st.image(uploaded_image.image_bytes, caption=uploaded_image.filename, use_container_width=True)
            if st.button(
                f"分析圖片：{uploaded_image.filename}",
                disabled=not model_supports_vision(model),
                key=f"analyze-image-{image_index}-{uploaded_image.filename}",
            ):
                with st.spinner("正在用本機 Ollama 分析圖片，請稍候..."):
                    try:
                        report = analyze_image_with_ollama(model, uploaded_image)
                    except RuntimeError as exc:
                        st.error(str(exc))
                    else:
                        st.session_state.image_reports.append((uploaded_image.filename, report))
        for filename, report in st.session_state.image_reports:
            st.text(f"{filename} 分析結果")
            st.text(report)


def render_chat(model: str) -> None:
    st.subheader("文件依據問答")
    normalized_messages = [normalize_chat_turn(message) for message in st.session_state.messages]
    st.session_state.messages = [serialize_chat_turn(message) for message in normalized_messages]
    for message_index, turn in enumerate(normalized_messages):
        render_chat_turn(message_index, turn)

    question = st.chat_input("詢問已上傳文件內容，或補充詢問圖片內容")
    if not question:
        return

    st.session_state.messages.append(serialize_chat_turn(ChatTurn(role="user", content=question)))
    with st.chat_message("user"):
        st.text(question)

    with st.spinner("正在檢索文件、rerank，並用本機 Ollama 產生回答..."):
        try:
            response = answer_with_ollama(model, question)
        except RuntimeError as exc:
            response = AssistantResponse(content=f"目前無法取得 Ollama 回答：{exc}", citations=[])

    assistant_turn = ChatTurn(role="assistant", content=response.content, citations=response.citations)
    st.session_state.messages.append(serialize_chat_turn(assistant_turn))
    render_chat_turn(len(st.session_state.messages) - 1, assistant_turn)


def boot() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="📎", layout="wide")
    init_state()
    model = render_sidebar()

    st.title("📎 本機文件依據問答 Baseline")
    st.caption("本機 Ollama + session-only 文件解析 + sentence-transformers embeddings + cross-encoder reranker + 結構化引用。")
    render_disclaimer()

    tab_docs, tab_chat = st.tabs(["1. 上傳資料", "2. 問答"])
    with tab_docs:
        render_upload_area(model)
    with tab_chat:
        render_chat(model)


if __name__ == "__main__":
    boot()
