"""
멀티세션 RAG 챗봇 — Supabase(pgvector) 세션·벡터 저장, OpenAI 임베딩/채팅.
실행: 프로젝트 루트에서 `streamlit run 7.MultiService/code/multi-session-ref.py`
"""

from __future__ import annotations

import json
import logging
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Iterable, List, Optional

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# --- 경로: AI-Education 루트 ---
_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATH = _REPO_ROOT / ".env"
_LOG_DIR = _REPO_ROOT / "logs"
_LOGO_PATH = _REPO_ROOT / "logo.png"

# --- 모델명 (프롬프트 지정 그대로) ---
CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
VECTOR_BATCH = 10
RAG_TOP_K = 10
MEMORY_MAX_TURNS = 50


def _setup_logging() -> None:
    # Streamlit Cloud/컨테이너 환경에서는 소스 트리가 읽기 전용일 수 있어
    # repo 하위에 로그 폴더 생성이 실패한다. 실패 시 임시 디렉터리로 폴백한다.
    log_dir = Path(str(st.secrets.get("LOG_DIR", ""))).expanduser() if hasattr(st, "secrets") else Path()
    if not str(log_dir).strip():
        log_dir = Path(__import__("os").getenv("LOG_DIR", "")).expanduser()
    if not str(log_dir).strip():
        log_dir = _LOG_DIR

    try:
        log_dir.mkdir(parents=True, exist_ok=True)
    except (PermissionError, OSError):
        log_dir = Path(tempfile.gettempdir()) / "ai-education" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"chatbot_{datetime.now().strftime('%Y%m%d')}.log"
    for noisy in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    try:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.WARNING)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
            root.addHandler(fh)
    except (PermissionError, OSError):
        # 파일 로그가 막혀 있어도 앱은 계속 실행되도록 한다.
        if not root.handlers:
            logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def remove_separators(text: str) -> str:
    text = re.sub(r"~~.+?~~", "", text, flags=re.DOTALL)
    text = re.sub(r"^[\t ]*(?:---|===|___)[\t ]*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_env() -> tuple[Optional[str], Optional[str], Optional[str]]:
    load_dotenv(dotenv_path=_ENV_PATH, override=True)
    import os

    return (
        os.getenv("OPENAI_API_KEY"),
        os.getenv("SUPABASE_URL"),
        os.getenv("SUPABASE_ANON_KEY"),
    )


def get_supabase(url: str, key: str) -> Client:
    return create_client(url, key)


def parse_embedding(raw: Any) -> List[float]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [float(x) for x in raw]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("[") and s.endswith("]"):
            return [float(x) for x in json.loads(s)]
        return [float(x) for x in s.strip("[]").split(",") if x.strip()]
    return []


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def fetch_sessions(supabase: Client) -> list[dict[str, Any]]:
    res = (
        supabase.table("chat_sessions")
        .select("id,title,updated_at")
        .order("updated_at", desc=True)
        .execute()
    )
    return res.data or []


def fetch_messages(supabase: Client, session_id: str) -> list[dict[str, str]]:
    res = (
        supabase.table("chat_messages")
        .select("role,content,position")
        .eq("session_id", session_id)
        .order("position")
        .execute()
    )
    rows = res.data or []
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def ensure_session_in_db(supabase: Client) -> str:
    if st.session_state.active_session_id and st.session_state.session_in_db:
        return st.session_state.active_session_id
    sid = str(uuid.uuid4())
    supabase.table("chat_sessions").insert({"id": sid, "title": "새 세션"}).execute()
    st.session_state.active_session_id = sid
    st.session_state.session_in_db = True
    st.session_state.title_generated = False
    return sid


def persist_messages(supabase: Client) -> None:
    sid = st.session_state.active_session_id
    if not sid or not st.session_state.session_in_db:
        return
    supabase.table("chat_messages").delete().eq("session_id", sid).execute()
    rows: list[dict[str, Any]] = []
    for i, m in enumerate(st.session_state.chat_history):
        rows.append(
            {
                "session_id": sid,
                "role": m["role"],
                "content": m["content"],
                "position": i,
            }
        )
    if rows:
        supabase.table("chat_messages").insert(rows).execute()
    now = datetime.now(timezone.utc).isoformat()
    supabase.table("chat_sessions").update({"updated_at": now}).eq("id", sid).execute()


def generate_session_title_llm(openai_key: str, first_q: str, first_a: str) -> str:
    llm = ChatOpenAI(
        model=CHAT_MODEL,
        temperature=0.3,
        api_key=openai_key,
        streaming=False,
    )
    msg = (
        "다음은 채팅의 첫 질문과 첫 답변입니다. 이 대화를 대표하는 짧은 세션 제목을 한 줄로만 출력하세요. "
        "따옴표나 부가 설명 없이 제목만 출력합니다.\n\n"
        f"[질문]\n{first_q[:2000]}\n\n[답변]\n{first_a[:2000]}"
    )
    out = llm.invoke([HumanMessage(content=msg)])
    title = (out.content or "").strip().splitlines()[0].strip()
    return title[:120] if title else "새 세션"


def maybe_refresh_title(supabase: Client, openai_key: str) -> None:
    if st.session_state.get("title_generated"):
        return
    hist = st.session_state.chat_history
    if len(hist) < 2:
        return
    first_q = next((m["content"] for m in hist if m["role"] == "user"), "")
    first_a = next((m["content"] for m in hist if m["role"] == "assistant"), "")
    if not first_q or not first_a:
        return
    sid = st.session_state.active_session_id
    if not sid:
        return
    try:
        title = generate_session_title_llm(openai_key, first_q, first_a)
        supabase.table("chat_sessions").update({"title": title}).eq("id", sid).execute()
        st.session_state.title_generated = True
    except Exception as e:
        logging.warning("세션 제목 생성 실패: %s", e)


def retrieve_documents(
    supabase: Client,
    embedder: OpenAIEmbeddings,
    session_id: str,
    query: str,
) -> list[Document]:
    q_emb = embedder.embed_query(query)
    if len(q_emb) != EMBEDDING_DIM:
        logging.warning("임베딩 차원 불일치: %s", len(q_emb))

    try:
        res = supabase.rpc(
            "match_vector_documents",
            {
                "query_embedding": q_emb,
                "match_count": RAG_TOP_K,
                "filter_session_id": session_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in res.data or []:
            docs.append(
                Document(
                    page_content=row.get("content") or "",
                    metadata={
                        "file_name": row.get("file_name") or "",
                        "id": str(row.get("id", "")),
                    },
                )
            )
        if docs:
            return docs
    except Exception as e:
        logging.warning("RPC match_vector_documents 실패, 로컬 필터 폴백: %s", e)

    res = (
        supabase.table("vector_documents")
        .select("id,content,file_name,embedding")
        .eq("session_id", session_id)
        .execute()
    )
    rows = res.data or []
    scored: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        emb = parse_embedding(row.get("embedding"))
        scored.append((cosine_similarity(q_emb, emb), row))
    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[Document] = []
    for _, row in scored[:RAG_TOP_K]:
        out.append(
            Document(
                page_content=row.get("content") or "",
                metadata={"file_name": row.get("file_name") or "", "id": str(row.get("id", ""))},
            )
        )
    return out


def ingest_pdfs_to_supabase(
    supabase: Client,
    embedder: OpenAIEmbeddings,
    session_id: str,
    file_paths: Iterable[tuple[str, Path]],
) -> None:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    for display_name, path in file_paths:
        loader = PyPDFLoader(str(path))
        pages = loader.load()
        for d in pages:
            d.metadata = dict(d.metadata or {})
            d.metadata["file_name"] = display_name
        chunks = splitter.split_documents(pages)
        texts = [c.page_content for c in chunks]
        for i in range(0, len(texts), VECTOR_BATCH):
            batch_texts = texts[i : i + VECTOR_BATCH]
            batch_chunks = chunks[i : i + VECTOR_BATCH]
            embs = embedder.embed_documents(batch_texts)
            rows = []
            for ch, emb in zip(batch_chunks, embs):
                fn = ch.metadata.get("file_name") or display_name
                rows.append(
                    {
                        "session_id": session_id,
                        "file_name": fn,
                        "content": ch.page_content,
                        "embedding": emb,
                    }
                )
            if rows:
                supabase.table("vector_documents").insert(rows).execute()


def build_lc_messages_for_chat(hist: list[dict[str, str]], system_prompt: str) -> list:
    msgs: list = [SystemMessage(content=system_prompt)]
    tail = hist[-MEMORY_MAX_TURNS * 2 :] if hist else []
    for m in tail:
        if m["role"] == "user":
            msgs.append(HumanMessage(content=m["content"]))
        else:
            msgs.append(AIMessage(content=m["content"]))
    return msgs


def stream_llm_answer(
    openai_key: str,
    lc_messages: list,
) -> Generator[str, None, None]:
    llm = ChatOpenAI(
        model=CHAT_MODEL,
        temperature=0.7,
        api_key=openai_key,
        streaming=True,
    )
    for chunk in llm.stream(lc_messages):
        if chunk.content:
            yield chunk.content


def duplicate_session_snapshot(supabase: Client, openai_key: str) -> None:
    old_sid = st.session_state.active_session_id
    hist = st.session_state.chat_history
    if not old_sid or not st.session_state.session_in_db or not hist:
        st.warning("저장할 세션 또는 대화가 없습니다.")
        return
    first_q = next((m["content"] for m in hist if m["role"] == "user"), "")
    first_a = next((m["content"] for m in hist if m["role"] == "assistant"), "")
    title = (
        generate_session_title_llm(openai_key, first_q, first_a)
        if first_q and first_a
        else "저장된 세션"
    )
    new_sid = str(uuid.uuid4())
    supabase.table("chat_sessions").insert({"id": new_sid, "title": title}).execute()
    rows = [
        {"session_id": new_sid, "role": m["role"], "content": m["content"], "position": i}
        for i, m in enumerate(hist)
    ]
    supabase.table("chat_messages").insert(rows).execute()

    vecs = (
        supabase.table("vector_documents")
        .select("file_name,content,embedding")
        .eq("session_id", old_sid)
        .execute()
    )
    data = vecs.data or []
    for i in range(0, len(data), VECTOR_BATCH):
        part = data[i : i + VECTOR_BATCH]
        insert_rows = [
            {
                "session_id": new_sid,
                "file_name": r["file_name"],
                "content": r["content"],
                "embedding": r["embedding"],
            }
            for r in part
        ]
        if insert_rows:
            supabase.table("vector_documents").insert(insert_rows).execute()

    st.session_state.active_session_id = new_sid
    st.session_state.session_in_db = True
    st.session_state.title_generated = True
    st.success("새 세션으로 저장되었습니다. (기존 세션은 그대로 유지됩니다.)")
    st.rerun()


def delete_selected_session(supabase: Client, session_id: str) -> None:
    supabase.table("chat_sessions").delete().eq("id", session_id).execute()
    if st.session_state.active_session_id == session_id:
        st.session_state.chat_history = []
        st.session_state.active_session_id = None
        st.session_state.session_in_db = False
        st.session_state.title_generated = False
    st.success("세션이 삭제되었습니다.")
    st.rerun()


def load_session_ui(supabase: Client, session_id: str) -> None:
    st.session_state.chat_history = fetch_messages(supabase, session_id)
    st.session_state.active_session_id = session_id
    st.session_state.session_in_db = True
    st.session_state.title_generated = True


def inject_sidebar_css() -> None:
    st.markdown(
        """
        <style>
        div[data-testid="stSidebarContent"] button { background-color: #ff69b4 !important; color: #111 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    c1, c2, c3 = st.columns([1, 3, 1])
    with c1:
        if _LOGO_PATH.exists():
            st.image(str(_LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            """
            <div style="text-align:center;font-size:4rem !important;line-height:1.1;">
              <span style="color:#1f77b4 !important;font-weight:700;">멀티세션</span>
              <span style="color:#ffd700 !important;font-weight:700;"> RAG 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()


def main() -> None:
    _setup_logging()
    st.set_page_config(
        page_title="멀티세션 RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
        h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
        h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
        div[data-testid="stChatMessage"] { border-radius: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    openai_key, sb_url, sb_key = load_env()
    missing = [k for k, v in [("OPENAI_API_KEY", openai_key), ("SUPABASE_URL", sb_url), ("SUPABASE_ANON_KEY", sb_key)] if not v]
    if missing:
        st.error("다음 환경 변수가 .env에 없습니다: " + ", ".join(missing))
        st.stop()

    assert openai_key and sb_url and sb_key
    supabase = get_supabase(sb_url, sb_key)
    embedder = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=openai_key)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "active_session_id" not in st.session_state:
        st.session_state.active_session_id = None
    if "session_in_db" not in st.session_state:
        st.session_state.session_in_db = False
    if "title_generated" not in st.session_state:
        st.session_state.title_generated = False
    if "rag_enabled" not in st.session_state:
        st.session_state.rag_enabled = "RAG 사용"
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []

    inject_sidebar_css()
    render_header()

    sessions = fetch_sessions(supabase)
    id_by_label: dict[str, str] = {}
    labels: list[str] = []
    for row in sessions:
        sid = str(row["id"])
        label = f"{row.get('title') or '제목 없음'} [{sid[:8]}]"
        id_by_label[label] = sid
        labels.append(label)

    def on_session_pick_change() -> None:
        lab = st.session_state.get("session_pick")
        if not lab or lab not in id_by_label:
            return
        load_session_ui(supabase, id_by_label[lab])
        st.rerun()

    with st.sidebar:
        st.markdown("### LLM 모델")
        st.radio(
            "모델",
            options=["gpt-4o-mini", "gemini-3-pro-preview", "claude-sonnet-4-5"],
            index=0,
            disabled=True,
            help="본 앱은 gpt-4o-mini 고정입니다.",
        )
        st.markdown("### RAG (PDF)")
        st.session_state.rag_enabled = st.radio(
            "RAG 선택",
            options=["사용 안 함", "RAG 사용"],
            index=1 if st.session_state.rag_enabled == "RAG 사용" else 0,
        )
        uploaded = st.file_uploader("PDF 업로드", type=["pdf"], accept_multiple_files=True)
        if st.button("파일 처리하기", type="primary"):
            if not uploaded:
                st.warning("PDF 파일을 선택하세요.")
            else:
                try:
                    sid = ensure_session_in_db(supabase)
                    tmpdir = _REPO_ROOT / "logs" / "tmp_pdf"
                    tmpdir.mkdir(parents=True, exist_ok=True)
                    paths: list[tuple[str, Path]] = []
                    for uf in uploaded:
                        p = tmpdir / f"{uuid.uuid4().hex}_{uf.name}"
                        p.write_bytes(uf.getvalue())
                        paths.append((uf.name, p))
                    ingest_pdfs_to_supabase(supabase, embedder, sid, paths)
                    st.session_state.processed_files = sorted(
                        {*st.session_state.processed_files, *[n for n, _ in paths]}
                    )
                    now = datetime.now(timezone.utc).isoformat()
                    supabase.table("chat_sessions").update({"updated_at": now}).eq("id", sid).execute()
                    persist_messages(supabase)
                    st.success("PDF 처리 및 벡터 저장이 완료되었습니다. (자동 세션 저장)")
                    st.rerun()
                except Exception as e:
                    logging.warning("PDF 처리 오류: %s", e)
                    st.error(f"PDF 처리 중 오류: {e}")

        st.text(
            f"모델: {CHAT_MODEL}\n"
            f"RAG: {st.session_state.rag_enabled}\n"
            f"처리된 파일: {len(st.session_state.processed_files)}개\n"
            f"대화 수: {len(st.session_state.chat_history)}개 메시지\n"
            f"활성 세션 DB: {'예' if st.session_state.session_in_db else '아니오'}"
        )

        st.markdown("### 세션 관리")
        _sb_kwargs: dict[str, Any] = {
            "label": "세션 선택",
            "options": labels if labels else ["(저장된 세션 없음)"],
            "key": "session_pick",
        }
        if labels:
            _sb_kwargs["on_change"] = on_session_pick_change
        pick = st.selectbox(**_sb_kwargs)

        bcol1, bcol2 = st.columns(2)
        with bcol1:
            if st.button("세션로드"):
                if not labels or pick not in id_by_label:
                    st.warning("불러올 세션이 없습니다.")
                else:
                    load_session_ui(supabase, id_by_label[pick])
                    st.rerun()
        with bcol2:
            if st.button("세션저장"):
                duplicate_session_snapshot(supabase, openai_key)

        if st.button("세션삭제"):
            if not labels or pick not in id_by_label:
                st.warning("삭제할 세션을 선택하세요.")
            else:
                delete_selected_session(supabase, id_by_label[pick])

        if st.button("화면초기화"):
            st.session_state.chat_history = []
            st.session_state.active_session_id = None
            st.session_state.session_in_db = False
            st.session_state.title_generated = False
            st.session_state.processed_files = []
            st.info("화면이 초기화되었습니다. 새 대화는 다음 입력부터 새 세션으로 저장됩니다.")
            st.rerun()

        if st.button("vectordb"):
            sid = st.session_state.active_session_id
            if not sid:
                st.warning("활성 세션이 없습니다. 대화를 시작하거나 세션을 선택하세요.")
            else:
                res = (
                    supabase.table("vector_documents")
                    .select("file_name")
                    .eq("session_id", sid)
                    .execute()
                )
                names = sorted({r.get("file_name") for r in (res.data or []) if r.get("file_name")})
                st.text("파일명:\n" + ("\n".join(names) if names else "(없음)"))

    user_text = st.chat_input("메시지를 입력하세요")
    new_user_message = False
    if user_text:
        st.session_state.chat_history.append({"role": "user", "content": user_text})
        new_user_message = True

    # --- 메인 채팅 (입력 반영 후 전체 렌더) ---
    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(remove_separators(m["content"]), unsafe_allow_html=False)

    if not new_user_message:
        return

    hist = st.session_state.chat_history
    if not hist or hist[-1]["role"] != "user":
        return

    sid = ensure_session_in_db(supabase)
    last_user_content = hist[-1]["content"]
    use_rag = st.session_state.rag_enabled == "RAG 사용"
    context_docs: list[Document] = []
    if use_rag:
        context_docs = retrieve_documents(supabase, embedder, sid, last_user_content)
        if not context_docs:
            st.warning("이 세션에 인덱싱된 PDF가 없습니다. 사이드바에서 PDF를 처리하세요.")

    context_block = ""
    if context_docs:
        parts = []
        for d in context_docs:
            fn = d.metadata.get("file_name", "")
            parts.append(f"[파일: {fn}]\n{d.page_content}")
        context_block = "\n\n".join(parts)[:12000]

    system_prompt = (
        "당신은 친절한 한국어 어시스턴트입니다. 답변은 반드시 Markdown 헤딩(# ## ###)으로 구조화하고, "
        "존댓말과 완전한 문장을 사용합니다. 구분선(---, ===, ___)과 취소선(~~)은 쓰지 마세요. "
        "출처/참고 문구는 쓰지 마세요. 답변 마지막에 반드시 다음 섹션을 포함합니다:\n"
        "### 💡 다음에 물어볼 수 있는 질문들\n"
        "1. ...\n2. ...\n3. ...\n"
    )
    if context_block:
        system_prompt += (
            "\n아래 [문서 내용]만 근거로 답하되, 문서에 없으면 모른다고 말하세요.\n\n[문서 내용]\n"
            + context_block
        )

    lc_messages = build_lc_messages_for_chat(
        hist[:-1],
        system_prompt,
    )
    lc_messages.append(HumanMessage(content=last_user_content))

    assistant_box = st.chat_message("assistant")
    accumulated = ""
    with assistant_box:
        ph = st.empty()
        try:
            for delta in stream_llm_answer(openai_key, lc_messages):
                accumulated += delta
                ph.markdown(remove_separators(accumulated), unsafe_allow_html=False)
        except Exception as e:
            logging.warning("스트리밍 응답 오류: %s", e)
            st.error(f"응답 생성 오류: {e}")
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": "응답 생성 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
                }
            )
            persist_messages(supabase)
            st.rerun()

    final_text = remove_separators(accumulated)
    st.session_state.chat_history.append({"role": "assistant", "content": final_text})
    persist_messages(supabase)
    maybe_refresh_title(supabase, openai_key)
    st.rerun()


if __name__ == "__main__":
    main()
