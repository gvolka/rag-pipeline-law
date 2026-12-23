"""A local server that streams replies the way Claude does, so tests need no key."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic


def reply_events(blocks, stop_reason="end_turn"):
    """blocks: [(text, [(search_result_index, start_block, end_block), ...]), ...]"""
    yield {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-4-5", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 100, "output_tokens": 1}}}
    for i, (text, cites) in enumerate(blocks):
        yield {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": "", "citations": []}}
        for result, start, end in cites:
            yield {"type": "content_block_delta", "index": i, "delta": {"type": "citations_delta", "citation": {
                "type": "search_result_location", "cited_text": "x", "source": "s", "title": "t",
                "search_result_index": result, "start_block_index": start, "end_block_index": end}}}
        yield {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": text}}
        yield {"type": "content_block_stop", "index": i}
    yield {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None},
           "usage": {"output_tokens": 20}}
    yield {"type": "message_stop"}


class FakeClaude:
    def __init__(self, blocks=(), stop_reason="end_turn", status=200, judge=None):
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(sent)
                self.send_response(status)
                if status != 200:
                    body = b'{"type": "error", "error": {"type": "api_error", "message": "fake failure"}}'
                    self.send_header("Content-Type", "application/json")
                elif not sent.get("stream"):  # the Ragas judge asks for a tool call in one piece
                    body = json.dumps({
                        "id": "msg_1", "type": "message", "role": "assistant", "model": sent["model"],
                        "content": [{"type": "tool_use", "id": "toolu_1", "name": sent["tools"][0]["name"],
                                     "input": judge(sent)}],
                        "stop_reason": "tool_use", "stop_sequence": None,
                        "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
                    self.send_header("Content-Type", "application/json")
                else:
                    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n"
                                   for e in reply_events(blocks, stop_reason)).encode()
                    self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.client = anthropic.Anthropic(api_key="test", base_url=self.url, max_retries=0)
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
