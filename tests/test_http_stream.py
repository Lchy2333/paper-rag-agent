"""HttpTool 流式 SSE 消费的回归测试。

关键：RAG 返回的 Content-Type 是 text/event-stream（无 charset），requests 会按
ISO-8859-1 解码，若用 decode_unicode=True 会把 UTF-8 中文变乱码（之前线上就是这么
坏的）。这里用真实本地 HTTP 服务验证：中文内容必须原样保留。
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

from app.request_context import request_id_var
from tools.http_tool import HttpTool


class _SSEHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = (
            'event: progress\ndata: {"stage":"embed","status":"done","ms":10}\n\n'
            'event: result\ndata: {"results":[{"content":"钢管混凝土受力机制"}],"total_chunks":1}\n\n'
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_streaming_tool_decodes_utf8_chinese():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        tool = HttpTool(
            requests.Session(),
            f"http://127.0.0.1:{srv.server_address[1]}",
            {"path": "/search", "method": "POST", "streaming": True, "timeout": 10},
            "search_rag",
        )
        events = []
        result = tool.execute({"query": "钢管混凝土"}, user_id=None, on_event=events.append)

        assert result.success, f"执行失败: {result.error}"
        # 中文必须原样保留（不能被 ISO-8859-1 转码成乱码）
        assert result.data["results"][0]["content"] == "钢管混凝土受力机制"
        assert result.data["total_chunks"] == 1
        # progress 事件被翻译成人话标签转发
        assert events and "检索中" in events[0]["label"]
    finally:
        srv.shutdown()


def test_streaming_tool_missing_result_raises():
    """SSE 流没等到 result 就结束（如 RAG 返回的是旧版 JSON）→ 抛错（由 Dispatcher 兜底转失败）。"""
    import pytest

    class _JsonHandler(_SSEHandler):
        def do_POST(self):
            body = '{"results":[]}'.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _JsonHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        tool = HttpTool(
            requests.Session(),
            f"http://127.0.0.1:{srv.server_address[1]}",
            {"path": "/search", "method": "POST", "streaming": True, "timeout": 10},
            "search_rag",
        )
        with pytest.raises(RuntimeError, match="ended without result"):
            tool.execute({"query": "q"}, user_id=None)
    finally:
        srv.shutdown()


def test_parallel_search_http_sessions_keep_request_identity_and_close():
    both_received = threading.Barrier(2, timeout=5)
    sessions = []

    class _TrackingSession(requests.Session):
        closed = False

        def close(self):
            self.closed = True
            super().close()

    class _ConcurrentHandler(_SSEHandler):
        def do_POST(self):
            query = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["query"]
            both_received.wait()
            data = {
                "query": query,
                "user_id": self.headers.get("X-User-ID"),
                "request_id": self.headers.get("X-Request-ID"),
                "api_key": self.headers.get("X-API-Key"),
            }
            body = f"event: result\ndata: {json.dumps(data)}\n\n".encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def create_session():
        session = _TrackingSession()
        session.headers["X-API-Key"] = "test-rag-key"
        sessions.append(session)
        return session

    with ThreadingHTTPServer(("127.0.0.1", 0), _ConcurrentHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        tool = HttpTool(
            None, f"http://127.0.0.1:{server.server_address[1]}",
            {"path": "/search", "method": "POST", "streaming": True, "timeout": 5},
            "search_rag", session_factory=create_session,
        )

        def search(index):
            token = request_id_var.set(f"req-{index}")
            try:
                return tool.execute({"query": f"query-{index}"}, user_id=f"user-{index}").data
            finally:
                request_id_var.reset(token)

        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                outcomes = list(executor.map(search, range(2)))
        finally:
            server.shutdown()
            thread.join(timeout=5)

    assert outcomes == [
        {"query": f"query-{index}", "user_id": f"user-{index}",
         "request_id": f"req-{index}", "api_key": "test-rag-key"}
        for index in range(2)
    ]
    assert len(sessions) == 2 and sessions[0] is not sessions[1]
    assert all(session.closed for session in sessions)
