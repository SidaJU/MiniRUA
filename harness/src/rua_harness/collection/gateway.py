"""Loopback Chat -> Responses capture gateway, using the pinned Responses-to-Chat translator.

Only visible assistant text and function calls enter subsequent Chat requests.
The complete upstream output (including any reasoning items) stays in the archive.
Credentials are used in HTTP headers only and are never written to the archive.
"""
from __future__ import annotations

import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time

import httpx

from rua_harness.runtime.llm import _lines, _sse_data
from .transport.chat_transport import to_chat, to_responses


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


class CaptureGateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, root, cases, prompt, *, api_key, upstream='https://api.openai.com/v1/responses',
                 proxy=None, model='gpt-6-astra', timeout=870, case_prompts=None, resume=False):
        self.case_prompts = dict(case_prompts) if case_prompts is not None else {k: prompt for k in cases}
        if set(self.case_prompts) != set(cases) or any(not isinstance(p, str) for p in self.case_prompts.values()):
            raise ValueError('Expected exactly one frozen prompt per collection case')
        self.root = Path(root)
        self.records = self.root / 'requests'
        self.records.mkdir(exist_ok=resume)
        self.cases = cases
        self.prompt = prompt
        self.model, self.upstream, self.timeout = model, upstream, timeout
        self.lock = threading.Lock()
        self.serial = 1 + max((int(p.name) for p in self.records.iterdir() if p.is_dir() and p.name.isdigit()), default=-1)
        self.http_options = dict(headers={'Authorization': f'Bearer {api_key}'},
                                 trust_env=False, proxy=proxy,
                                 timeout=httpx.Timeout(timeout, connect=20., pool=20.))
        super().__init__(('127.0.0.1', 0), CaptureHandler)

    def server_close(self):
        super().server_close()

    def capture(self, case_id, body):
        if case_id not in self.cases:
            raise ValueError('Unknown collection case')
        if (body.get('model') != self.model or body.get('stream') or
                body.get('reasoning_effort') != 'xhigh' or body.get('max_tokens') != 8192):
            raise ValueError('Expected non-streaming Chat request with the pinned teacher profile')
        messages = body.get('messages', [])
        prompt = self.case_prompts[case_id]
        if not messages or messages[0] != {'role': 'system', 'content': prompt}:
            raise ValueError('System prompt does not match the frozen collection prompt')
        if {t['function']['name'] for t in body.get('tools', [])} != {'python'}:
            raise ValueError('Collection requires the native python tool only')
        with self.lock:
            folder = self.records / f'{self.serial:05d}'
            self.serial += 1
            folder.mkdir()
        write_json(folder / 'case.json', dict(self.cases[case_id], id=case_id))
        write_json(folder / 'request.json', body)
        images = sum(p.get('type') == 'image_url' for m in messages
                     if isinstance(m.get('content'), list) for p in m['content'])
        write_json(folder / 'protocol.json', dict(images=images, prompt_sha256=digest(prompt.encode()),
                   assistant_turn=1 + sum(m['role'] == 'assistant' for m in messages)))
        upstream = to_responses(body)
        upstream['stream'] = True
        write_json(folder / 'upstream_request.json', upstream)
        started = time.monotonic()
        try:
            status, data = self.post(upstream, folder)
            if status != 200:
                write_json(folder / 'result.json', dict(status='provider_error', http_status=status,
                           seconds=time.monotonic() - started))
                return status, data
            # Do not execute incomplete function calls or admit them as training targets.
            if data.get('status') != 'completed':
                raise ValueError('Upstream response was not completed')
            if not str(data.get('model', '')).startswith(self.model):
                raise ValueError('Returned model differs from the collection teacher')
            response = to_chat(data)
            write_json(folder / 'response.json', response)
            write_json(folder / 'result.json', dict(status='completed', model=data['model'],
                       usage=data.get('usage'), seconds=time.monotonic() - started,
                       request_sha256=digest((folder / 'request.json').read_bytes()),
                       response_sha256=digest((folder / 'response.json').read_bytes())))
            return 200, response
        except Exception as exc:
            write_json(folder / 'result.json', dict(status='failed', error=type(exc).__name__,
                       message=str(exc)[:400], seconds=time.monotonic() - started))
            return 502, {'error': {'message': 'Teacher capture failed; inspect request archive'}}

    def post(self, body, folder):
        """Save the exact SSE body plus decoded events and terminal Responses object."""
        started = time.monotonic()
        data, first_s, status, event_count = None, None, None, 0
        try:
            # Scope pools to one request. A failed proxy TLS tunnel must never
            # strand capacity shared by subsequent episodes or other requests.
            with httpx.Client(**self.http_options) as client, client.stream('POST', self.upstream, json=body) as response:
                status = response.status_code
                with (folder / 'upstream_events.raw').open('wb') as raw:
                    def chunks():
                        for chunk in response.iter_bytes():
                            raw.write(chunk)
                            raw.flush()
                            if time.monotonic() - started > self.timeout:
                                raise TimeoutError('Total upstream deadline exceeded')
                            yield chunk
                    if status != 200 or 'event-stream' not in response.headers.get('content-type', ''):
                        data = json.loads(b''.join(chunks()))
                    else:
                        with (folder / 'upstream_events.jsonl').open('w') as events:
                            for text in _sse_data(_lines(chunks())):
                                if text == '[DONE]':
                                    continue
                                event = json.loads(text)
                                events.write(json.dumps(event, ensure_ascii=False) + '\n')
                                events.flush()
                                event_count += 1
                                if first_s is None:
                                    first_s = time.monotonic() - started
                                if event.get('type') in ('response.completed', 'response.incomplete', 'response.failed'):
                                    data = event.get('response')
                                elif event.get('type') == 'error':
                                    raise ValueError('Upstream stream reported an error')
            if data is None:
                raise ValueError('Stream ended without a terminal response')
            with gzip.open(folder / 'upstream_response.json.gz', 'wt') as stream:
                json.dump(data, stream, ensure_ascii=False)
            return status, data
        finally:
            write_json(folder / 'upstream_transport.json', dict(http_status=status, events=event_count,
                       first_s=first_s, seconds=time.monotonic() - started,
                       received_terminal_response=data is not None))


class CaptureHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def reply(self, code, value):
        raw = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.reply(200, dict(ready=True, model=self.server.model))

    def do_POST(self):
        try:
            match = re.fullmatch(r'/cases/([A-Za-z0-9_-]+)/v1/chat/completions', self.path)
            if not match:
                raise ValueError('Invalid case route')
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 32_000_000:
                raise ValueError('Invalid body length')
            body = json.loads(self.rfile.read(length))
            status, value = self.server.capture(match[1], body)
            self.reply(status, value)
        except (ValueError, KeyError, TypeError) as exc:
            self.reply(400, {'error': {'message': str(exc)}})
        except (BrokenPipeError, ConnectionResetError):
            pass
