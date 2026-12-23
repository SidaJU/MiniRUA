"""Dynamic OpenAI-compatible gateway for Fast-RUA online RL with per-step model/temp/records switching.

Supports optional backward-compatible per-request temperature override when a client sets
``"_use_request_temp": true`` alongside ``"temperature"`` (used by Fork-GRPO rollback branches
without mutating the global gateway temperature seen by concurrent episodes).
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import httpx


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=48710)
    ap.add_argument("--model", required=True)
    ap.add_argument("--upstream", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--records-dir", type=Path, default=Path("./gateway_records"))
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    state = {
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "records_dir": args.records_dir,
        "serial": 1,
    }
    state["records_dir"].mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    client = httpx.Client(
        trust_env=False,
        timeout=httpx.Timeout(args.timeout, connect=30.0),
        limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, payload):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            with lock:
                self.reply(200, {
                    "ready": True,
                    "model": state["model"],
                    "temperature": state["temperature"],
                    "records_dir": str(state["records_dir"]),
                    "upstream": args.upstream,
                })

        def do_POST(self):
            started = time.monotonic()
            folder = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))

                if self.path == "/_admin/config":
                    with lock:
                        if "model" in body:
                            state["model"] = str(body["model"])
                        if "temperature" in body:
                            state["temperature"] = float(body["temperature"])
                        if "top_p" in body:
                            state["top_p"] = float(body["top_p"])
                        if "records_dir" in body:
                            rec_dir = Path(body["records_dir"])
                            rec_dir.mkdir(parents=True, exist_ok=True)
                            state["records_dir"] = rec_dir
                            state["serial"] = 1 + max(
                                (int(p.name) for p in rec_dir.iterdir() if p.is_dir() and p.name.isdigit()),
                                default=0,
                            )
                        snap = {
                            "model": state["model"],
                            "temperature": state["temperature"],
                            "top_p": state["top_p"],
                            "records_dir": str(state["records_dir"]),
                        }
                    self.reply(200, {"ok": True, **snap})
                    return

                ep_tag = None
                if self.path.startswith("/ep/"):
                    parts = self.path.split("/")
                    if len(parts) >= 3 and parts[2]:
                        ep_tag = parts[2]

                with lock:
                    model_name = state["model"]
                    temp = state["temperature"]
                    top_p = state["top_p"]
                    if ep_tag:
                        ep_dir = state["records_dir"] / ep_tag
                        ep_dir.mkdir(parents=True, exist_ok=True)
                        idx = 1 + max(
                            (int(p.name) for p in ep_dir.iterdir() if p.is_dir() and p.name.isdigit()),
                            default=0,
                        )
                        folder = ep_dir / f"{idx:05d}"
                    else:
                        idx = state["serial"]
                        state["serial"] += 1
                        folder = state["records_dir"] / f"{idx:05d}"
                    folder.mkdir(parents=True, exist_ok=True)

                body["model"] = model_name
                use_req_temp = bool(body.pop("_use_request_temp", False))
                if not (use_req_temp and "temperature" in body):
                    body["temperature"] = temp
                body["top_p"] = top_p
                body["chat_template_kwargs"] = {"enable_thinking": args.enable_thinking}
                body.pop("reasoning_effort", None)
                body["stream"] = False
                body.pop("stream_options", None)

                write_json(folder / "request.json", body)
                resp = client.post(args.upstream, json=body)
                try:
                    data = resp.json()
                except Exception:
                    data = {"error": {"message": resp.text[:1000]}}
                write_json(folder / "response.json", data)
                write_json(folder / "result.json", {
                    "path": self.path,
                    "status": "completed" if resp.status_code == 200 else "provider_error",
                    "http_status": resp.status_code,
                    "seconds": round(time.monotonic() - started, 3),
                    "model": data.get("model") if isinstance(data, dict) else None,
                    "usage": data.get("usage") if isinstance(data, dict) else None,
                })
                self.reply(resp.status_code, data)
            except Exception as exc:
                if folder is not None:
                    write_json(folder / "result.json", {
                        "status": "failed",
                        "error": str(exc),
                        "seconds": round(time.monotonic() - started, 3),
                    })
                self.reply(502, {"error": {"message": str(exc)}})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"RL gateway listening on {args.host}:{args.port} -> {args.upstream} (model={args.model})", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        client.close()


if __name__ == "__main__":
    main()
