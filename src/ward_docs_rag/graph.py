"""run_agent() と同じエージェントを LangGraph で組んだもの。道具・指示文・上限回数は共通で、違うのはループだけ。

START → model ─（道具を呼んだ）→ tools → model …
              └（答えた・上限に達した）→ END
"""

from typing import Any

import anthropic
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from .config import Settings
from .llm import AGENT_RULES, BETAS, MAX_AGENT_TURNS, Answer, to_answer, tool_functions
from .search import Searcher


def build_graph(searcher: Searcher, s: Settings, client: anthropic.Anthropic, log: list[str]) -> Any:
    tools = [StructuredTool.from_function(f, parse_docstring=True) for f in tool_functions(searcher, s, log)]
    model = ChatAnthropic(
        model=s.llm_model,
        max_tokens=16000,
        output_config={"effort": s.llm_effort},
        betas=BETAS,
        model_kwargs={"fallbacks": "default", "cache_control": {"type": "ephemeral"}},
        client=client,
    ).bind_tools(tools)

    def call_model(state: MessagesState) -> dict[str, Any]:
        return {"messages": [model.invoke([SystemMessage(AGENT_RULES), *state["messages"]])]}

    def route(state: MessagesState) -> str:
        turns = sum(isinstance(m, AIMessage) for m in state["messages"])
        wants_tool = state["messages"][-1].response_metadata.get("stop_reason") == "tool_use"
        return "tools" if wants_tool and turns < MAX_AGENT_TURNS else END

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, ["tools", END])
    graph.add_edge("tools", "model")
    return graph.compile()


def run_graph(question: str, searcher: Searcher, s: Settings, client: anthropic.Anthropic) -> Answer:
    log: list[str] = []
    graph = build_graph(searcher, s, client, log)
    messages = graph.invoke({"messages": [("user", question)]}, {"recursion_limit": MAX_AGENT_TURNS * 2 + 2})[
        "messages"
    ]
    replies = [m for m in messages if isinstance(m, AIMessage)]
    last = replies[-1]
    content = [{"type": "text", "text": last.content}] if isinstance(last.content, str) else last.content
    usage = [m.usage_metadata or {} for m in replies]
    tokens = (sum(u.get("input_tokens", 0) for u in usage), sum(u.get("output_tokens", 0) for u in usage))
    meta = last.response_metadata
    result = to_answer(content, meta.get("stop_reason"), meta.get("model_name", ""), tokens)
    result.searches = log
    return result
