"""Keep the DeepSeek credential on the host and meter each forwarded call."""

from contextlib import contextmanager
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler
import json
from socketserver import UnixStreamServer
from threading import Thread

import httpx


MODEL = "deepseek-flash"
ENDPOINT = "https://api.deepseek.com/chat/completions"


@contextmanager
def model_relay(socket, credential, session_token, calls):
    with httpx.Client(timeout=120, follow_redirects=False) as client:
        class Relay(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def reply(self, status, body):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_POST(self):
                if self.path != "/chat/completions":
                    self.reply(404, b'{"error":{"message":"Unknown endpoint"}}')
                    return
                if not compare_digest(self.headers.get("Authorization", ""), f"Bearer {session_token}"):
                    self.reply(401, b'{"error":{"message":"Invalid relay session"}}')
                    return
                self.connection.settimeout(10)
                try:
                    length = int(self.headers["Content-Length"])
                    if not 0 < length <= 8 * 1024 * 1024:
                        raise ValueError
                    request = json.loads(self.rfile.read(length))
                    if not isinstance(request, dict) or request.get("model") != MODEL or request.get("stream"):
                        raise ValueError
                except (KeyError, TypeError, ValueError, OSError, RecursionError):
                    self.reply(400, b'{"error":{"message":"Invalid relay request"}}')
                    return

                call = {}
                calls.append(call)
                try:
                    response = client.post(ENDPOINT, json=request, headers={"Authorization": f"Bearer {credential}"})
                    call["http_status"] = response.status_code
                    content = response.json()
                    if not isinstance(content, dict):
                        raise ValueError
                    if isinstance(content.get("usage"), dict):
                        call["usage"] = content["usage"]
                    call["returned_model"] = content.get("model")
                    choices = content.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        call["finish_reason"] = choices[0].get("finish_reason")
                except (httpx.HTTPError, ValueError) as error:
                    call["error"] = type(error).__name__
                    self.reply(502, b'{"error":{"message":"DeepSeek response unavailable"}}')
                    return
                self.reply(response.status_code, response.content.replace(credential.encode(), b"[redacted]"))

        with UnixStreamServer(str(socket), Relay) as server:
            # The directory is private on the host. The container receives only the socket.
            socket.chmod(0o666)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield
            finally:
                server.shutdown()
                thread.join()


def api_failure(calls):
    if not calls:
        return False
    status = calls[-1].get("http_status", 0)
    return (
        "error" in calls[-1] or status in {401, 402, 403, 404, 408, 429} or status >= 500
        or (status >= 400 and not any(200 <= call.get("http_status", 0) < 300 for call in calls))
    )


def usage_totals(calls):
    metered = [call["usage"] for call in calls if "usage" in call]
    return {
        "model_calls": len(calls),
        "model_calls_without_usage": len(calls) - len(metered),
        "input_tokens": sum(usage.get("prompt_tokens") or 0 for usage in metered),
        "output_tokens": sum(usage.get("completion_tokens") or 0 for usage in metered),
        "prompt_cache_hit_tokens": sum(usage.get("prompt_cache_hit_tokens") or 0 for usage in metered),
    }
