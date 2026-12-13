"""组装 ReAct 图，支持审批、上下文压缩和并行论文检索。

call_llm 先检查工具预算。总轮次达限时收尾，单批超限时回填原因并让模型重试。
通过预算检查后，guard 暂停需要审批的批次。无需审批的纯检索批次可通过 Send
分发给多个 execute_search 任务，collect_search_results 收齐后回到 call_llm。
其余放行的批次由 call_tool 串行执行。

上下文压缩只从 START 进入，审批恢复直接从中断的 guard 节点继续。
"""
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.nodes import (
    call_llm,
    call_tool,
    collect_search_results,
    compress_node,
    execute_search,
    force_answer,
    guard_node,
    reject_tool_batch,
    route_after_guard,
    route_after_llm,
    route_from_start,
)
from agent.state import AgentState
from app.config import settings
from core.dispatcher import Dispatcher


def build_graph(llm, dispatcher, checkpointer=None, llm_tracker=None,
                compress_keep_rounds: int | None = None, *,
                parallel_search_dispatcher: Dispatcher | None = None) -> CompiledStateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("call_llm", call_llm(llm, dispatcher, tracker=llm_tracker))
    graph.add_node("guard", guard_node(dispatcher))
    graph.add_node("call_tool", call_tool(dispatcher))
    graph.add_node("execute_search", execute_search(parallel_search_dispatcher or dispatcher))
    graph.add_node("collect_search_results", collect_search_results)
    graph.add_node("reject_tool_batch", reject_tool_batch)
    # 软上限收尾节点：裸 LLM（不绑工具）——工具轮次达 max_tool_rounds 时
    # route_after_llm 分流到这里，基于已有检索结果体面作答（P0，见压测总报告 §3.4）
    graph.add_node("force_answer", force_answer(llm))

    if compress_keep_rounds:
        # 压缩按请求粒度触发（configurable.compress），不触发时零开销直达 call_llm
        graph.add_node("compress", compress_node(llm, compress_keep_rounds))
        graph.add_conditional_edges(
            START, route_from_start, {"compress": "compress", "call_llm": "call_llm"},
        )
        graph.add_edge("compress", "call_llm")
    else:
        graph.add_edge(START, "call_llm")
    graph.add_edge("call_tool", "call_llm")
    graph.add_edge("execute_search", "collect_search_results")
    graph.add_edge("collect_search_results", "call_llm")
    graph.add_edge("reject_tool_batch", "call_llm")
    graph.add_edge("force_answer", END)
    graph.add_conditional_edges("call_llm", route_after_llm)
    graph.add_conditional_edges(
        "guard",
        route_after_guard,
        {"approve": "call_tool", "noop": "call_tool", "reject": "call_llm", "execute_search": "execute_search"},
    )

    return graph.compile(checkpointer=checkpointer).with_config({"max_concurrency": settings.max_parallel_searches})
