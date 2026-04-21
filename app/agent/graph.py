"""
LangGraph ReAct agent for the voice assistant.

Uses a prebuilt ReAct graph (create_react_agent) with tool-calling.
The graph handles: LLM call → tool dispatch → tool result → LLM call loop.
"""
import logging
from dataclasses import dataclass

from langchain_core.messages import BaseMessage

from app.agent.memory import Session
from app.agent.tools import get_enabled_tools
from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    response_text: str
    tool_calls_made: list[str]


def _get_llm():
    s = get_settings()
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=s.llm_model, anthropic_api_key=s.anthropic_api_key)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=s.llm_model, openai_api_key=s.openai_api_key, temperature=0.7)


def run_agent(session: Session, user_text: str) -> AgentResult:
    """Run one turn of the ReAct agent given a session and new user text."""
    from langgraph.prebuilt import create_react_agent

    tools = get_enabled_tools()
    llm = _get_llm()
    agent = create_react_agent(llm, tools)

    session.add_human(user_text)

    result = agent.invoke({"messages": session.messages})

    # Extract the final AI response
    response_text = ""
    tool_calls_made = []

    for msg in reversed(result["messages"]):
        if hasattr(msg, "content") and msg.content and not hasattr(msg, "tool_call_id"):
            if msg.__class__.__name__ == "AIMessage":
                response_text = msg.content if isinstance(msg.content, str) else str(msg.content)
                break

    # Collect tool call names for telemetry
    for msg in result["messages"]:
        if hasattr(msg, "tool_calls"):
            for tc in msg.tool_calls:
                tool_calls_made.append(tc["name"] if isinstance(tc, dict) else tc.name)

    if not response_text:
        response_text = "I'm sorry, I couldn't generate a response."

    session.add_ai(response_text)
    logger.info("Agent responded (%d chars), tools used: %s", len(response_text), tool_calls_made)

    return AgentResult(response_text=response_text, tool_calls_made=tool_calls_made)
