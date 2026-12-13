"""对话路由。"""
import json
import logging
import threading
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from agent.nodes import GenerationCancelled
from app import db
from app.auth import CurrentUser
from app.errors import classify_exception
from app.schemas import CancelRequest, ChatRequest, ChatResponse
from app.span import span
from core.usage import UsageCallbackHandler

logger = logging.getLogger(__name__)

router = APIRouter()


def _sse(event: str, data: dict) -> str:
    """把事件打包成一条 SSE 文本。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _resolve_thread(req: ChatRequest, request: Request, user) -> str:
    """线程归属校验（chat 与 chat/stream 共用）：已有会话校验归属；新会话由服务端生成。"""
    if req.thread_id:
        thread = db.get_thread(request.app.state.pool, req.thread_id)
        if thread is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        if thread["user_id"] != user["id"]:
            raise HTTPException(status_code=403, detail="无权访问该会话")
        return req.thread_id
    thread_id = uuid.uuid4().hex
    db.create_thread(request.app.state.pool, thread_id, user["id"])
    return thread_id


def _need_compress(app_state, thread_usage: dict, limits) -> bool:
    """压缩触发判定：上次实测水位 ≥ 阈值 × 输入预算 → 本次进图先压缩历史。

    用 query_usage.last_input_tokens（provider 测量值）判定，不引入 tokenizer；
    开关关闭 / 预算未知（窗口未知）/ 新会话（水位 0）→ 永不压缩。
    """
    settings = getattr(app_state, "settings", None)
    if settings is None or not settings.context_compression_enabled:
        return False
    if not limits or not limits.input_budget:
        return False
    last_input = thread_usage.get("last_input_tokens") or 0
    return last_input >= settings.compression_threshold * limits.input_budget


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, user=CurrentUser) -> ChatResponse:
    graph = request.app.state.graph
    system_prompt = request.app.state.system_prompt

    # 线程归属：已有会话校验归属（404/403）；新会话由服务端生成 thread_id 并绑定用户
    # （与 /chat/stream 共用 _resolve_thread，逻辑一致）
    thread_id = _resolve_thread(req, request, user)
    request.state.thread_id = thread_id  # 捎带给 exception_handler 做日志关联
    request.state.user_id = str(user["id"])

    # 用量统计：读 session 基线 + 上次水位 → 挂 callback（节点零改动，图内所有 LLM 调用自动累计）
    limits = getattr(request.app.state, "llm_limits", None)
    thread_usage = db.get_thread_usage(request.app.state.pool, thread_id)
    session_in = thread_usage["input_tokens"]
    session_out = thread_usage["output_tokens"]
    # 压缩触发：上次实测水位 ≥ 阈值 × 输入预算 → 本次进图先压缩历史（compress 节点）
    compress = _need_compress(request.app.state, thread_usage, limits)
    usage_handler = UsageCallbackHandler(
        thread_id,
        str(user["id"]),
        session_in,
        session_out,
        input_budget=limits.input_budget if limits else None,
        context_window=limits.context_window if limits else None,
    )
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": str(user["id"]),
            "compress": compress,
        },
        # 硬保险丝：langgraph 1.x 默认 10007 等于无保险丝，必须显式设置（P0）
        "recursion_limit": request.app.state.settings.recursion_limit,
        "callbacks": [usage_handler],
    }

    # 已有会话 → 读取快照判断状态（挂起中 / 已完成 / 不存在）
    snapshot = graph.get_state(config) if req.thread_id else None

    # 防御：该会话正挂起等待审批 → 拒绝新命令，避免覆盖存档
    if snapshot is not None and snapshot.interrupts:
        raise HTTPException(
            status_code=409,
            detail="该会话正在等待审批，请先调用 /api/approve 完成审批，或开启新会话",
        )

    # 新会话带 system prompt；续聊只追加用户消息（历史里已有 system）
    msgs = [HumanMessage(content=req.query)]
    is_new = snapshot is None or not snapshot.values.get("messages")
    if is_new:
        msgs.insert(0, SystemMessage(content=system_prompt))

    # span：非流式接口的端到端秒表（graph.invoke 含 HITL 挂起语义：
    # 挂起时 invoke 返回 __interrupt__，dur 只算到挂起点——审批等待不进服务耗时）
    with span("chat", thread_id=thread_id):
        try:
            result = graph.invoke({"messages": msgs}, config=config)
        except GraphRecursionError:
            # 硬保险丝触发（软上限 force_answer 正常时到不了这里）
            raise HTTPException(status_code=500,
                                detail="已达到最大推理步数，请换个问法或缩小问题范围")

    # 用量落库（awaiting_approval 挂起也落已完成轮次）
    db.record_usage(request.app.state.pool, thread_id, str(user["id"]),
                    usage_handler.usage.input_tokens,
                    usage_handler.usage.output_tokens,
                    usage_handler.usage.calls,
                    usage_handler.last_input_tokens)

    if "__interrupt__" in result:
        intr = result["__interrupt__"][0]
        return ChatResponse(
            status="awaiting_approval",
            thread_id=thread_id,
            approval_payload=intr.value,
        )
    return ChatResponse(reply=result["messages"][-1].content, thread_id=thread_id)


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request, user=CurrentUser):
    """SSE 流式对话：把图执行过程实时推给前端。

    事件协议：
      event: session  data: {"thread_id"}                会话 ID（最先发，前端据此可随时取消）
      event: stage    data: {"label": "..."}             阶段进度（LLM 理解 / 检索中 / 命中N条…）
      event: token    data: {"delta": "..."}             最终回答逐 token
      event: approval data: {"thread_id","approval_payload"}   HITL 挂起，等待审批
      event: cancel   data: {"thread_id"}                用户主动停止（前端 POST /chat/cancel 触发）
      event: done     data: {"thread_id"}                正常跑完
      event: error    data: {"message"}                  执行失败
    """
    graph = request.app.state.graph
    system_prompt = request.app.state.system_prompt

    thread_id = _resolve_thread(req, request, user)
    request.state.thread_id = thread_id
    request.state.user_id = str(user["id"])

    # 取消标记：独立请求 /chat/cancel 置位，节点逐 token 检查。
    # 存进 app.state.cancels（进程内 dict），生成结束在 finally 清理。
    cancel_event = threading.Event()
    request.app.state.cancels[thread_id] = cancel_event

    # 用量统计：读 session 基线 + 上次水位 → 挂 callback；gen() 里每轮推送 + finally 落库
    limits = getattr(request.app.state, "llm_limits", None)
    thread_usage = db.get_thread_usage(request.app.state.pool, thread_id)
    session_in = thread_usage["input_tokens"]
    session_out = thread_usage["output_tokens"]
    # 压缩触发：上次实测水位 ≥ 阈值 × 输入预算 → 本次进图先压缩历史（compress 节点）
    compress = _need_compress(request.app.state, thread_usage, limits)
    usage_handler = UsageCallbackHandler(
        thread_id,
        str(user["id"]),
        session_in,
        session_out,
        input_budget=limits.input_budget if limits else None,
        context_window=limits.context_window if limits else None,
    )
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": str(user["id"]),
            "cancel_event": cancel_event,
            "parallel_search_slots": threading.BoundedSemaphore(request.app.state.settings.max_parallel_searches),
            "compress": compress,
        },
        # 同步 SSE 有一个 LangGraph 后台线程等待事件。额外留出一个线程，检索仍由信号量限并发。
        "max_concurrency": request.app.state.settings.max_parallel_searches + 1,
        # 硬保险丝：langgraph 1.x 默认 10007 等于无保险丝，必须显式设置（P0）
        "recursion_limit": request.app.state.settings.recursion_limit,
        "callbacks": [usage_handler],
    }

    # 已有会话 → 读取快照判断状态（挂起中 / 已完成 / 不存在）
    snapshot = graph.get_state(config) if req.thread_id else None
    if snapshot is not None and snapshot.interrupts:
        raise HTTPException(
            status_code=409,
            detail="该会话正在等待审批，请先调用 /api/approve 完成审批，或开启新会话",
        )

    msgs = [HumanMessage(content=req.query)]
    is_new = snapshot is None or not snapshot.values.get("messages")
    if is_new:
        msgs.insert(0, SystemMessage(content=system_prompt))

    def gen():
        # span：SSE 端到端秒表。必须包在生成器内部——路由函数 return
        # StreamingResponse 后流才开始迭代，包在外面只量到响应头就绪（[ACCESS] 已是那个口径）。
        # 生成器在线程池 worker 里迭代，contextvar 复制可达，rid/run_id 自动带上。
        # ok 语义：cancel（用户主动停）= 1；流内异常已被转成 error 事件 → 手动标 0。
        with span("chat_stream", thread_id=thread_id) as sp:
            try:
                # 先把会话 ID 发给前端：新会话时前端据此才拿到 thread_id，才能调用 /chat/cancel
                yield _sse("session", {"thread_id": thread_id})
                # 用量基线：请求开始先推一次，前端立即显示会话累计（随后每轮增长）
                yield _sse("usage", usage_handler.snapshot())
                # 注意：用同步 graph.stream，而不是 astream——
                # PostgresSaver 只实现了同步 checkpoint 方法，astream 会调它没实现的
                # aget_tuple 抛 NotImplementedError（即之前看到的"服务内部错误"）。
                # 同步 stream 由 FastAPI 在线程池里迭代，不会阻塞事件循环。
                for mode, chunk in graph.stream(
                    {"messages": msgs},
                    config=config,
                    stream_mode=["values", "custom", "messages"],
                ):
                    if mode == "custom":
                        # call_llm / call_tool / HttpTool 转发的阶段进度 / 用量快照
                        if isinstance(chunk, dict):
                            if "usage" in chunk:
                                yield _sse("usage", chunk["usage"])
                            else:
                                yield _sse("stage", chunk)
                    elif mode == "messages":
                        # LLM token 增量：列表模式下标出的是 (message, metadata) 元组。
                        # 只转发模型输出节点（call_tool 的 ToolMessage 会混进来，必须过滤掉）；
                        # force_answer（软上限收尾）的回答也要下发，否则降级路径用户收不到答案。
                        msg, meta = chunk if isinstance(chunk, tuple) else (chunk, {})
                        if isinstance(msg, ToolMessage) or meta.get("langgraph_node") not in ("call_llm", "force_answer"):
                            continue
                        text = msg.content if getattr(msg, "content", None) else ""
                        if isinstance(text, list):  # 多模态 content 可能是内容块列表
                            text = "".join(
                                str(b.get("text", "")) for b in text if isinstance(b, dict)
                            )
                        if text:
                            yield _sse("token", {"delta": text})
                    elif mode == "values":
                        # 图挂起等待审批 → 推 approval 事件后结束
                        if "__interrupt__" in chunk:
                            intr = chunk["__interrupt__"][0]
                            yield _sse("approval", {
                                "thread_id": thread_id,
                                "approval_payload": intr.value,
                            })
                            return
                yield _sse("usage", usage_handler.snapshot())  # done 前补最终用量
                yield _sse("done", {"thread_id": thread_id})
            except GenerationCancelled:
                # 用户主动停止 → 推 cancel 事件，前端显示"已停止生成"（ok 保持 1）
                yield _sse("cancel", {"thread_id": thread_id})
            except GraphRecursionError:
                # 硬保险丝触发（软上限 force_answer 正常时到不了这里）——最后的防线
                sp.ok = 0
                logger.error("chat_stream_recursion_limit thread_id=%s", thread_id)
                yield _sse("error", {"error_code": "GRAPH_RECURSION_LIMIT",
                                     "message": "已达到最大推理步数，请换个问法或缩小问题范围"})
            except Exception as e:
                # 流中途失败（LLM 报错等）→ 用 SSE error 事件收尾，避免前端白屏。
                # 异常被转成 error 事件，span 看不到 → 手动标 ok=0（阶段错误率要数它）
                sp.ok = 0
                logger.error("chat_stream_failed thread_id=%s exc_type=%s exc_msg=%s",
                             thread_id, type(e).__name__, str(e)[:500])
                logger.debug("chat_stream_failed_traceback", exc_info=True)
                _, code, message = classify_exception(e)
                yield _sse("error", {"error_code": code, "message": message})
            finally:
                # 清理取消标记，防止内存泄漏 / 下次误置位
                request.app.state.cancels.pop(thread_id, None)
                # 用量落库：cancel / error 也落已完成轮次，不丢账
                db.record_usage(request.app.state.pool, thread_id, str(user["id"]),
                                usage_handler.usage.input_tokens,
                                usage_handler.usage.output_tokens,
                                usage_handler.usage.calls,
                                usage_handler.last_input_tokens)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    })


@router.post("/chat/cancel")
def chat_cancel(req: CancelRequest, request: Request, user=CurrentUser):
    """中断指定会话正在进行的生成（幂等）。

    只置位取消标记（threading.Event）；正在跑的图会在下一个 token / 工具边界
    检查到并抛出 GenerationCancelled，/chat/stream 随即以 cancel 事件收尾。
    归属校验与 /chat 一致：不是本人会话 → 403。
    """
    thread = db.get_thread(request.app.state.pool, req.thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    if thread["user_id"] != user["id"]:
        raise HTTPException(status_code=403, detail="无权访问该会话")

    cancel_event = request.app.state.cancels.get(req.thread_id)
    if cancel_event is not None:
        cancel_event.set()
        return {"status": "cancelled"}
    # 幂等：该会话当前没有正在进行的生成也算成功
    return {"status": "no_active_generation"}
