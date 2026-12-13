"""图行为测试（不依赖真实 LLM / RAG 服务）。

用 FakeLLM 模拟 langchain_openai.ChatOpenAI 的 bind_tools().invoke() 返回，
验证 call_llm → call_tool → 回填 → 结束的完整循环。
"""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, BoundedSemaphore, Event, Lock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel, ChatGenerationChunk
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END

from agent.graph import build_graph
from agent.nodes import call_llm, call_tool, route_after_llm
from agent.state import AgentState
from app.config import settings
from core import Dispatcher, ToolRegistry
from core.stream_guard import GenerationCancelled
from core.tool import ToolBase, ToolResult
from core.usage import UsageCallbackHandler


class _EchoTool(ToolBase):
    """假工具：回显参数。"""

    def name(self) -> str:
        return "echo"

    def build_schema(self):
        return {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "回显输入",
                "parameters": {"type": "object", "properties": {}},
            },
        }

    def execute(self, args, user_id=None):
        return ToolResult(success=True, data={"echo": args.get("msg")})


class FakeLLM:
    """模拟 ChatOpenAI：bind_tools 记录 schema，invoke/stream 返回预设的 AIMessage 序列。"""

    def __init__(self, replies):
        # replies: list of AIMessage，按调用顺序逐个返回
        self._replies = list(replies)
        self.calls = []
        self.last_bound_tools = None

    def bind_tools(self, tools):
        self.last_bound_tools = tools
        return self

    def invoke(self, messages):
        self.calls.append({"messages": messages, "tools": self.last_bound_tools})
        return self._replies.pop(0)

    def stream(self, messages):
        self.calls.append({"messages": messages, "tools": self.last_bound_tools})
        reply = self._replies.pop(0)
        # 模拟流式：整段回复作为一个 chunk 吐出来（保留 tool_calls，供路由判断）
        yield AIMessageChunk(content=reply.content, tool_calls=reply.tool_calls)


def _tool_call_message(name: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": "call_1", "name": name, "args": args}])


def _build_dispatcher() -> Dispatcher:
    registry = ToolRegistry()
    registry.register(_EchoTool())
    return Dispatcher(registry)


def test_full_loop():
    dispatcher = _build_dispatcher()

    llm = FakeLLM([
        _tool_call_message("echo", {"msg": "hi"}),
        AIMessage(content="回答：hi"),
    ])

    llm_node = call_llm(llm, dispatcher)
    tool_node = call_tool(dispatcher)

    state: AgentState = {"messages": []}

    # call_llm 第一轮
    state["messages"] += llm_node(state)["messages"]
    assert route_after_llm(state) == "guard"

    # call_tool 执行并回填
    state["messages"] += tool_node(state)["messages"]
    assert state["messages"][-1].content == "{'echo': 'hi'}"

    # call_llm 第二轮（带 tool 结果）
    state["messages"] += llm_node(state)["messages"]
    assert route_after_llm(state) == END
    assert state["messages"][-1].content == "回答：hi"


def test_route_ends_without_tools():
    dispatcher = _build_dispatcher()
    llm = FakeLLM([AIMessage(content="直接回答")])

    llm_node = call_llm(llm, dispatcher)
    state: AgentState = {"messages": []}
    state["messages"] += llm_node(state)["messages"]
    assert route_after_llm(state) == END


def test_engine_full_loop():
    """用官方 LangGraph 引擎完整跑一遍图（FakeLLM 模拟 LLM）。"""
    dispatcher = _build_dispatcher()
    llm = FakeLLM([
        _tool_call_message("echo", {"msg": "hi"}),
        AIMessage(content="回答：hi"),
    ])

    graph = build_graph(llm, dispatcher)
    final_state = graph.invoke({
        "messages": [SystemMessage(content="sys"), HumanMessage(content="hi")],
    })

    contents = [m.content for m in final_state["messages"]]
    assert contents == ["sys", "hi", "", "{'echo': 'hi'}", "回答：hi"]

    # 第二次调用 LLM 时，tools 已带上且 messages 是历史
    tools_arg = llm.calls[1]["tools"]
    assert tools_arg[0]["function"]["name"] == "echo"


def _search_batch(*queries: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"id": f"search_{index}", "name": "search_rag", "args": {"query": query}}
        for index, query in enumerate(queries)
    ])


def test_parallel_search_collects_once_in_call_order_and_keeps_partial_results(monkeypatch):
    monkeypatch.setattr(settings, "max_tool_rounds", 4)
    monkeypatch.setattr(settings, "max_parallel_searches", 2)
    started = Barrier(2, timeout=5)
    finished_b = Event()
    completed = []

    def search(name, args_json, user_id=None, on_event=None):
        assert name == "search_rag" and user_id == "user-7" and on_event is None
        query = json.loads(args_json)["query"]
        started.wait()
        if query == "A":
            assert finished_b.wait(5)
            completed.append(query)
            return ToolResult(success=False, error="A 检索失败")
        completed.append(query)
        finished_b.set()
        return ToolResult(success=True, data={"evidence": query})

    serial_dispatcher = _build_dispatcher()
    search_dispatcher = _build_dispatcher()
    monkeypatch.setattr(search_dispatcher, "dispatch", search)
    llm = FakeLLM([
        AIMessage(content="旧对话摘要"), _search_batch("A", "B"), _search_batch("C", "D"),
        _search_batch("E", "F"), AIMessage(content="回答"),
    ])
    graph = build_graph(llm, serial_dispatcher, InMemorySaver(), compress_keep_rounds=1,
                        parallel_search_dispatcher=search_dispatcher)
    config = {
        "configurable": {
            "user_id": "user-7", "thread_id": "parallel", "compress": True,
            "parallel_search_slots": BoundedSemaphore(2),
        },
        "max_concurrency": 3,
        "recursion_limit": 20,
    }

    history = [SystemMessage(content="系统提示"), HumanMessage(content="旧问题"),
               AIMessage(content="旧回答"), HumanMessage(content="问")]
    events = list(graph.stream({"messages": history}, config, stream_mode=["custom", "updates"]))

    assert completed[:2] == ["B", "A"]
    assert set(completed[2:4]) == {"C", "D"} and set(completed[4:]) == {"E", "F"}
    assert sum(mode == "updates" and "collect_search_results" in chunk for mode, chunk in events) == 3
    labels = [chunk["label"] for mode, chunk in events if mode == "custom"]
    assert "对话较长，正在压缩历史…" in labels
    assert labels.count("正在并行检索 2 条查询…") == 3
    assert "并行检索结束 · 共 2 条，失败 1 条" in labels
    assert "并行检索结束 · 共 2 条，失败 0 条" in labels
    first = [msg for msg in llm.calls[2]["messages"] if isinstance(msg, ToolMessage)]
    assert [msg.tool_call_id for msg in first] == ["search_0", "search_1"]
    assert first[0].status == "error" and "A 检索失败" in first[0].content
    assert first[1].status == "success" and "'evidence': 'B'" in first[1].content
    state = graph.get_state(config).values
    assert state["parallel_search_results"] == []
    messages = [msg for msg in state["messages"] if isinstance(msg, ToolMessage)]
    assert len(messages) == 6 and "'evidence': 'C'" in messages[2].content
    assert sum("[系统提示]" in msg.content for msg in messages) == 2
    assert state["messages"][-1].content == "回答"


@pytest.mark.parametrize("mixed", [False, True])
def test_single_search_and_mixed_batch_stay_on_serial_path(monkeypatch, mixed):
    serial_dispatcher = _build_dispatcher()
    search_dispatcher = _build_dispatcher()
    calls = []

    def serial_dispatch(name, *args, **kwargs):
        calls.append(name)
        return ToolResult(success=True, data="结果")

    def unexpected_parallel_call(*args, **kwargs):
        pytest.fail("普通批次不应进入并行分支")

    monkeypatch.setattr(serial_dispatcher, "dispatch", serial_dispatch)
    monkeypatch.setattr(search_dispatcher, "dispatch", unexpected_parallel_call)
    batch = _search_batch("A")
    if mixed:
        batch.tool_calls += _tool_call_message("echo", {"msg": "hi"}).tool_calls
    llm = FakeLLM([batch, AIMessage(content="回答")])
    graph = build_graph(llm, serial_dispatcher, parallel_search_dispatcher=search_dispatcher)
    graph.invoke({"messages": [HumanMessage(content="问")]})

    assert calls == (["search_rag", "echo"] if mixed else ["search_rag"])


@pytest.mark.parametrize("streaming", [False, True])
def test_parallel_search_respects_concurrency_limit(monkeypatch, streaming):
    monkeypatch.setattr(settings, "max_parallel_searches", 3)
    monkeypatch.setattr(settings, "max_tool_calls_per_round", 4)
    lock = Lock()
    three_started = Event()
    fourth_started = Event()
    release = Event()
    started = []

    def search(name, args_json, **kwargs):
        with lock:
            started.append(json.loads(args_json)["query"])
            if len(started) == 3:
                three_started.set()
            elif len(started) == 4:
                fourth_started.set()
        assert release.wait(5)
        return ToolResult(success=True, data="结果")

    dispatcher = _build_dispatcher()
    monkeypatch.setattr(dispatcher, "dispatch", search)
    llm = FakeLLM([_search_batch("A", "B", "C", "D"), AIMessage(content="回答")])
    graph = build_graph(llm, dispatcher)

    def run_graph():
        initial = {"messages": [HumanMessage(content="问")]}
        if not streaming:
            return graph.invoke(initial)["messages"][-1].content
        config = {"configurable": {"parallel_search_slots": BoundedSemaphore(3)}, "max_concurrency": 4}
        values = [values for mode, values in graph.stream(initial, config, stream_mode=["values", "custom"])
                  if mode == "values"]
        return values[-1]["messages"][-1].content

    with ThreadPoolExecutor(max_workers=1) as executor:
        run = executor.submit(run_graph)
        try:
            assert three_started.wait(5)
            assert not fourth_started.wait(0.1)
        finally:
            release.set()
        assert run.result(timeout=5) == "回答"
    assert set(started) == {"A", "B", "C", "D"}


def test_parallel_search_cancellation_skips_queued_requests_and_model(monkeypatch):
    monkeypatch.setattr(settings, "max_parallel_searches", 1)
    cancel = Event()
    started = []

    def search(name, args_json, **kwargs):
        started.append(json.loads(args_json)["query"])
        cancel.set()
        return ToolResult(success=True, data="结果")

    dispatcher = _build_dispatcher()
    monkeypatch.setattr(dispatcher, "dispatch", search)
    llm = FakeLLM([_search_batch("A", "B")])
    graph = build_graph(llm, dispatcher)
    with pytest.raises(GenerationCancelled):
        graph.invoke({"messages": [HumanMessage(content="问")]}, {"configurable": {"cancel_event": cancel}})
    assert len(started) == 1
    assert len(llm.calls) == 1


class _UsageLLM(BaseChatModel):
    """真实走 LangChain 回调管线的假模型：流式 chunk 带 usage_metadata。

    FakeLLM 不触发 on_llm_end（不是 Runnable），测 callback 采集必须用这个。
    """

    def __init__(self, replies):
        super().__init__()
        self._replies = list(replies)

    @property
    def _llm_type(self) -> str:
        return "fake-usage"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """BaseChatModel.bind_tools 默认 NotImplementedError，重写为返回自身。"""
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._replies.pop(0))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=self._replies.pop(0))


def test_usage_callback_accumulates_multi_round():
    """方案 B：UsageCallbackHandler 累计一轮 query 里多次 LLM 调用（工具循环两轮）。"""
    dispatcher = _build_dispatcher()
    llm = _UsageLLM([
        AIMessageChunk(
            content="",
            tool_calls=[{"id": "call_1", "name": "echo", "args": {"msg": "hi"}}],
            usage_metadata={"input_tokens": 15, "output_tokens": 5, "total_tokens": 20},
        ),
        AIMessageChunk(
            content="回答：hi",
            usage_metadata={"input_tokens": 28, "output_tokens": 20, "total_tokens": 48},
        ),
    ])

    graph = build_graph(llm, dispatcher)
    handler = UsageCallbackHandler("t1", "u1", session_input=100, session_output=30)
    graph.invoke(
        {"messages": [HumanMessage(content="hi")]},
        config={"callbacks": [handler]},
    )

    # 两轮 LLM 调用全部累计：input 15+28，output 5+20
    assert handler.usage.input_tokens == 43
    assert handler.usage.output_tokens == 25
    assert handler.usage.calls == 2
    snap = handler.snapshot()
    assert snap["query_total"] == 68
    # 会话累计 = 基线 + 本次
    assert snap["session_input"] == 143
    assert snap["session_output"] == 55
    assert snap["session_total"] == 198
