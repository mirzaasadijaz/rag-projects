"""LangGraph agent: a chat node that loops through tools, with SQLite memory."""

import logging
import os
import sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolInvocationError

from prompt import system_instruction
from tools import get_tools

load_dotenv()

LLM_MODEL = "openai/gpt-oss-20b"
DEFAULT_DB_PATH = Path(__file__).with_name("chatbot.db")

logger = logging.getLogger(__name__)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _describe_tool_error(error: Exception) -> str:
    """Give the model a readable failure instead of aborting the turn.

    An aborted turn would leave a tool call without a result in the saved
    conversation, which chat model APIs may reject on every later message.
    """
    if isinstance(error, ToolInvocationError):
        return str(error)  # Explains the invalid arguments, so the model can retry.
    logger.warning("Tool call failed: %s", error)
    return f"The tool failed ({type(error).__name__}). Answer without it or tell the user."


def build_chatbot(
    llm: BaseChatModel | None = None, db_path: str | Path = DEFAULT_DB_PATH
) -> CompiledStateGraph:
    """Compile the agent graph. ``llm`` can be replaced in tests."""
    if llm is None:
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        llm = ChatGroq(model=LLM_MODEL, temperature=0)

    tools = get_tools()
    llm_with_tools = llm.bind_tools(tools)

    def chat_node(state: ChatState) -> dict:
        # The system prompt is added on every call and is not stored in the history.
        return {"messages": [llm_with_tools.invoke([system_instruction, *state["messages"]])]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=_describe_tool_error))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    connection = sqlite3.connect(db_path, check_same_thread=False)
    return graph.compile(checkpointer=SqliteSaver(connection))


def list_thread_ids(chatbot: CompiledStateGraph) -> list[str]:
    """Return saved conversation ids, most recently active first."""
    checkpoints = chatbot.checkpointer.list(None)
    return list(dict.fromkeys(c.config["configurable"]["thread_id"] for c in checkpoints))
