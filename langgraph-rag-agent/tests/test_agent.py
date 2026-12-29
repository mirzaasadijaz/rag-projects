"""Agent tests with a scripted model and fake embeddings: no API keys or downloads."""

import pymupdf
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from streamlit.testing.v1 import AppTest

import chatbot_backend
import tools

APP = str(chatbot_backend.DEFAULT_DB_PATH.with_name("streamlit_frontend.py"))


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def tool_call(name, args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call-1"}])


def make_pdf(*pages):
    pdf = pymupdf.open()
    for text in pages:
        pdf.new_page().insert_text((72, 72), text)
    return pdf.tobytes()


@pytest.fixture(autouse=True)
def isolated_tools(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(tools, "get_embeddings", lambda: DeterministicFakeEmbedding(size=16))
    monkeypatch.setattr(tools, "_vector_stores", {})


@pytest.fixture
def run_agent(tmp_path):
    def run(*responses, document_id="session-a"):
        chatbot = chatbot_backend.build_chatbot(ScriptedModel(messages=iter(responses)), tmp_path / "chat.db")
        config = {"configurable": {"thread_id": "thread-1", "document_id": document_id}}
        return chatbot.invoke({"messages": [HumanMessage("question")]}, config)["messages"]

    return run


def test_pdf_answer_uses_only_the_sessions_own_document(run_agent):
    tools.index_pdf(make_pdf("", "The launch code word is heron."), "session-a")
    query = {"query": "code word"}

    own = run_agent(tool_call("query_uploaded_pdf", query), AIMessage("heron"))
    other = run_agent(tool_call("query_uploaded_pdf", query), AIMessage("none"), document_id="session-b")

    assert "Excerpt (page 2)" in own[2].content and "heron" in own[2].content
    assert other[-2].content.startswith("No PDF document is currently loaded")


def test_failed_search_does_not_abort_the_turn(run_agent, monkeypatch):
    def fail(self, *args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(tools.DuckDuckGoSearchRun, "_run", fail)
    messages = run_agent(tool_call("duckduckgo_search", {"query": "news"}), AIMessage("Search is unavailable."))

    assert isinstance(messages[2], ToolMessage) and messages[2].status == "error"
    assert messages[-1].content == "Search is unavailable."


def test_conversations_persist_and_are_listed(tmp_path):
    path = tmp_path / "chat.db"
    model = ScriptedModel(messages=iter([AIMessage("one"), AIMessage("two")]))
    chatbot = chatbot_backend.build_chatbot(model, path)
    for thread in ("first", "second"):
        chatbot.invoke({"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": thread}})

    reopened = chatbot_backend.build_chatbot(ScriptedModel(messages=iter([])), path)
    assert chatbot_backend.list_thread_ids(reopened) == ["second", "first"]
    saved = reopened.get_state({"configurable": {"thread_id": "first"}}).values["messages"]
    assert saved[-1].content == "one"


@pytest.mark.parametrize(("data", "message"), [(make_pdf(""), "No text"), (b"not a pdf", "could not be read")])
def test_unusable_pdfs_are_rejected(data, message):
    with pytest.raises(ValueError, match=message):
        tools.index_pdf(data, "session-a")


def test_tavily_is_optional(monkeypatch):
    assert "tavily_search" not in {tool.name for tool in tools.get_tools()}
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    assert "tavily_search" in {tool.name for tool in tools.get_tools()}


def test_missing_groq_key_is_explained(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        chatbot_backend.build_chatbot(db_path=tmp_path / "chat.db")


def test_ui_shows_answer_and_survives_model_failure(monkeypatch, tmp_path):
    # The scripted model has one answer, so the second question fails.
    chatbot = chatbot_backend.build_chatbot(ScriptedModel(messages=iter([AIMessage("hello Asad")])), tmp_path / "c.db")
    monkeypatch.setattr(chatbot_backend, "build_chatbot", lambda: chatbot)

    app = AppTest.from_file(APP, default_timeout=30).run()
    app.chat_input[0].set_value("hi").run()
    assert not app.exception
    assert "hello Asad" in [element.value for element in app.markdown]

    app.chat_input[0].set_value("again").run()
    assert not app.exception
    assert "request failed" in app.error[0].value
