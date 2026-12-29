"""Transcript and chain tests with fakes: no network, API keys, or downloads."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from streamlit.testing.v1 import AppTest

import agent
import rag
from utils import extract_video_id

VIDEO_ID = "lLS0EGR_hjU"
APP = str(Path(agent.__file__).with_name("app.py"))


@pytest.mark.parametrize(
    "value",
    [
        VIDEO_ID,
        f" https://www.youtube.com/watch?v={VIDEO_ID}&t=10s ",
        f"https://www.youtube.com/watch?list=PLabcdefghijklmnop&v={VIDEO_ID}",
        f"youtu.be/{VIDEO_ID}?si=abc",
        f"https://m.youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/embed/{VIDEO_ID}",
        f"https://www.youtube.com/live/{VIDEO_ID}",
    ],
)
def test_extracts_video_id(value):
    assert extract_video_id(value) == VIDEO_ID


@pytest.mark.parametrize(
    "value",
    [
        "",
        "hello world",  # 11 characters, but not a valid ID.
        "https://example.com/somethinglong/x",
        "https://www.youtube.com/playlist?list=PL12345678901234",
        "https://www.youtube.com/@SomeChannelName",
        "http://[broken",
    ],
)
def test_rejects_other_input(value):
    assert extract_video_id(value) is None


class FakeTranscripts:
    """Stands in for the transcript list; the real class picks the first match too."""

    def __init__(self, texts):
        self.texts = texts

    def __iter__(self):
        return (SimpleNamespace(language_code=code) for code in self.texts)

    def find_transcript(self, codes):
        text = next(self.texts[code] for code in codes if code in self.texts)
        return SimpleNamespace(fetch=lambda: [SimpleNamespace(text=part) for part in text.split("|")])


@pytest.fixture
def set_transcripts(monkeypatch):
    def set_texts(texts):
        api = SimpleNamespace(list=lambda video_id: FakeTranscripts(texts))
        monkeypatch.setattr(rag, "YouTubeTranscriptApi", lambda: api)

    monkeypatch.setattr(rag, "get_embeddings", lambda: DeterministicFakeEmbedding(size=16))
    return set_texts


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        ({"ur": "salam", "en": "hello|there"}, "hello there"),
        ({"ar": "marhaba", "en-GB": "hello"}, "hello"),
        ({"ur": "salam"}, "salam"),
    ],
)
def test_transcript_language_choice(set_transcripts, texts, expected):
    set_transcripts(texts)
    assert rag.fetch_transcript(VIDEO_ID) == expected


def test_empty_transcript_is_rejected(set_transcripts):
    set_transcripts({"en": " "})
    with pytest.raises(ValueError, match="empty"):
        rag.build_vector_store(VIDEO_ID)


def test_chain_sends_context_history_and_question(set_transcripts):
    set_transcripts({"en": "The guest recommends {green} tea."})
    store, _ = rag.build_vector_store(VIDEO_ID)
    seen = []

    class RecordingModel(GenericFakeChatModel):
        def _generate(self, messages, *args, **kwargs):
            seen.extend(messages)
            return super()._generate(messages, *args, **kwargs)

    chain = agent.get_conversational_chain(store.as_retriever(), RecordingModel(messages=iter([AIMessage("Tea.")])))
    answer = chain.invoke({"question": "Which drink?", "chat_history": [HumanMessage("Hi"), AIMessage("Hello")]})

    assert answer == "Tea."
    assert "The guest recommends {green} tea." in seen[0].content
    assert [message.content for message in seen[1:]] == ["Hi", "Hello", "Which drink?"]


def test_ui_loads_video_and_answers(set_transcripts, monkeypatch):
    set_transcripts({"en": "The guest recommends green tea."})
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(agent, "ChatGroq", lambda **kwargs: GenericFakeChatModel(messages=iter([AIMessage("Tea")])))

    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_input[0].set_value("hello world")
    app.button[0].click().run()
    assert app.error[0].value == "Invalid YouTube URL or ID."

    app.text_input[0].set_value(VIDEO_ID)
    app.button[0].click().run()
    app.chat_input[0].set_value("Which drink?").run()
    assert not app.exception
    assert [message.markdown[0].value for message in app.chat_message] == ["Which drink?", "Tea"]
