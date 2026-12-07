import time

from fast_rua.envs.rua_harness.protocol import NO_THINKING_GUIDANCE, check_action
from fast_rua.envs.tool import EnvironmentTool


PUBLIC_REASONING_GUIDANCE = (
    "Before the tool call, you can use 1-5 short sentences to analyze the observations\n"
    "and reason about what to do next.\n"
    "Keep this analysis outside the tool call. Then make exactly one native "
    "python or finish tool call."
)


class RuaHarnessTool(EnvironmentTool):
    """Use the harness's prompt and observations; keep Fast-RUA's client and records."""

    def system_prompt(self, result, *, enable_thinking=None):
        prompt = result["system_prompt"]
        if "native_tools" in result:
            if enable_thinking is False and PUBLIC_REASONING_GUIDANCE not in prompt:
                prompt += "\n\n" + PUBLIC_REASONING_GUIDANCE
            return prompt
        if enable_thinking is False:
            prompt += "\n" + NO_THINKING_GUIDANCE
        return prompt

    def _observation(self, result):
        return result["content"]

    async def step(self, episode, action, *, reply_number=None):
        check_action(action)
        start = time.monotonic()
        payload = action if reply_number is None else {"reply_number": reply_number, "action": action}
        result = await self.client.step(episode.uid, payload)
        self._log_call(episode, len(episode.actions), action, result, time.monotonic() - start)
        return self._observation(result), result
