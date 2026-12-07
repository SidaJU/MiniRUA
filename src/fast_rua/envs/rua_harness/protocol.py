from __future__ import annotations

import json
import re
from typing import Any

from fast_rua.agent_loop.protocol import InvalidAction

TRANSPORT = """
Fast-RUA TOOL TRANSPORT
Use the robot API and Python session described above. End each reply with exactly one call:
<tool_call>{"name":"python","arguments":{"code":"print(robot.state())"}}</tool_call>
The code is a JSON string; escape newlines as \\n. Variables persist between calls.
To stop without claiming success, use:
<tool_call>{"name":"finish","arguments":{"status":"stuck","summary":"What remains"}}</tool_call>
Allowed finish status: no_budget, stuck, keep_partial. Only the simulator decides success.
Tool output and requested pictures arrive as user messages. Do not use native function-call XML,
markdown code fences, or multiple tool calls. Keep reasoning outside the tool_call block.
"""
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)

# Appended by RuaHarnessTool only when the actual chat-template flag is False.
NO_THINKING_GUIDANCE = r'''
Before the tool call, you can use 1-5 short sentences to analyze the observations
and reason about what to do next.
Then end the reply with exactly one <tool_call> block containing valid JSON and nothing after it.
For Python, copy this structure exactly, changing only the code string:
<tool_call>{"name":"python","arguments":{"code":"print(robot.state())\nrobot.look('agentview')"}}</tool_call>
Use double-quoted JSON keys and strings; escape code newlines as \n and embedded double quotes as \".
Close the code string and both JSON objects with "}} before </tool_call>.
Do not use <function=python>, <parameter>, Markdown fences, or wrap the JSON in a function call.
'''


def check_action(action: Any) -> None:
    if not isinstance(action, dict) or set(action) != {"name", "arguments"}:
        raise InvalidAction("Expected exactly name and arguments")
    args = action["arguments"]
    if not isinstance(args, dict):
        raise InvalidAction("arguments must be an object")
    if action["name"] == "python":
        if set(args) != {"code"} or not isinstance(args["code"], str) or not args["code"].strip():
            raise InvalidAction("python requires a nonempty code string")
        if len(args["code"]) > 65536:
            raise InvalidAction("Python cell exceeds 65536 characters")
    elif action["name"] == "finish":
        if set(args) != {"status", "summary"} or args["status"] not in ("no_budget", "stuck", "keep_partial"):
            raise InvalidAction("finish requires status=no_budget|stuck|keep_partial and summary")
        if not isinstance(args["summary"], str) or not args["summary"].strip():
            raise InvalidAction("finish summary must be nonempty")
    else:
        raise InvalidAction("Only python and finish are available")


def parse_action(text: str) -> dict:
    answer = text.rpartition("</think>")[2].strip()
    # Tokenizer.decode retains Qwen's end-of-message token by default.
    answer = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)\s*$", "", answer).rstrip()
    matches = list(CALL.finditer(answer))
    if (
        len(matches) != 1
        or answer[matches[0].end() :].strip()
        or "<tool_call>" in answer[: matches[0].start()]
        or "</tool_call>" in answer[: matches[0].start()]
    ):
        raise InvalidAction("End the answer with exactly one <tool_call> JSON block")
    try:
        action = json.loads(matches[0][1])
    except ValueError as exc:
        raise InvalidAction(f"Invalid tool-call JSON: {exc}") from exc
    check_action(action)
    return action
