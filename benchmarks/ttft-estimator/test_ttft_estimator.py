# SPDX-License-Identifier: Apache-2.0
# Standard
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import json
import runpy
import time

# Third Party
import pytest


@pytest.fixture
def benchmark():
    return runpy.run_path(str(Path(__file__).with_name("ttft-estimator.py")))


@pytest.mark.parametrize("text", ["hello", None])
def test_measures_first_text_on_configured_endpoint(benchmark, text):
    paths = []
    delay = 0.15

    class Handler(BaseHTTPRequestHandler):
        def emit(self, choices):
            chunk = {
                "id": "test",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": choices,
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()

        def do_POST(self):
            paths.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.emit([])
            self.emit([{"index": 0, "delta": {"role": "assistant", "content": ""}}])
            if text is not None:
                time.sleep(delay)
                self.emit([{"index": 0, "delta": {"content": text}}])
            self.wfile.write(b"data: [DONE]\n\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            with benchmark["open_client"]("127.0.0.1", server.server_port) as client:
                measure = benchmark["query_and_measure_ttft"]
                if text is None:
                    with pytest.raises(RuntimeError, match="stream contained no text"):
                        measure(client, "test-model", "prompt")
                else:
                    assert measure(client, "test-model", "prompt") >= delay
        finally:
            server.shutdown()
            thread.join()

    assert paths == ["/v1/chat/completions"]
