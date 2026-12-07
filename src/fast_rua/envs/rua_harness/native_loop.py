"""Native RuaHarness tool calls on Fast-RUA's stateful simulator and continuous token stream."""

import json
import time

from fast_rua.agent_loop.agent_loop import PearAgentLoop
from fast_rua.agent_loop.episode import EndReason
from fast_rua.agent_loop.protocol import InvalidAction
from verl.experimental.agent_loop.tool_agent_loop import AgentState
from verl.utils.profiler import simple_timer


class NativeRuaHarnessAgentLoop(PearAgentLoop):
    reply_limit = None

    async def _open_episode(self):
        content, result = await super()._open_episode()
        self.tool_parser.set_tools(result["native_tools"])
        self.nudges_left = result["nudges"]
        self.nudge_text = result["nudge_text"]
        self.reply_limit = result.get("reply_limit")
        if self.reply_limit is not None:
            self.deadline = time.monotonic() + result["seconds_remaining"]
        return content, result

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        if self.reply_limit is not None and (
            agent_data.assistant_turns >= self.reply_limit or time.monotonic() >= self.deadline
        ):
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED
        return await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)

    def _prompt_tool_schemas(self, agent_data):
        return self.tool_parser.schemas

    async def _handle_missing_call(self, agent_data):
        if self.nudges_left:
            self.nudges_left -= 1
            return await self._resume_generating(agent_data, {"role": "user", "content": self.nudge_text})
        return await super()._handle_missing_call(agent_data)

    def _build_assistant_message(self, content, agent_data):
        # The calls run sequentially on one robot, including when a reply contains several.
        message = {"role": "assistant", "content": content or ""}
        calls = []
        for index, call in enumerate(agent_data.tool_calls):
            if not call.tool_call_id:
                call.tool_call_id = f"call_{agent_data.assistant_turns}_{index}"
            try:
                arguments = json.loads(call.arguments)
            except ValueError:
                arguments = {}
            calls.append({
                "id": call.tool_call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": arguments if isinstance(arguments, dict) else {}},
            })
        if calls:
            message["tool_calls"] = calls
        return message

    async def _handle_processing_tools_state(self, agent_data):
        feedback = []
        pictures = []
        with simple_timer("tool_calls", agent_data.metrics):
            for call in agent_data.tool_calls:
                try:
                    action = {"name": call.name, "arguments": json.loads(call.arguments)}
                    if self.reply_limit is None:
                        content, result = await self.tool.step(self.episode, action)
                    else:
                        content, result = await self.tool.step(
                            self.episode, action, reply_number=agent_data.assistant_turns
                        )
                except (json.JSONDecodeError, InvalidAction) as exc:
                    text = str(exc)
                else:
                    self.episode.update(result)
                    if self.episode.done:
                        self.end_reason = EndReason.ENV
                        return AgentState.TERMINATED
                    text = content[0]["text"]
                    pictures.extend(content[1:])
                feedback.append({"role": "tool", "tool_call_id": call.tool_call_id, "content": text})
        if pictures:
            # Each simulator picture is a caption/image pair. Match the harness window per reply.
            intro = {"type": "text", "text": "Pictures from robot.look() in this turn:"}
            feedback.append({"role": "user", "content": [intro, *pictures[-16:]]})
        return await self._resume_generating(agent_data, *feedback)
