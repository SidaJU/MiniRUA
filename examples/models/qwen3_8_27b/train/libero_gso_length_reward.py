from fast_rua.envs.rua_harness.native_loop import NativeRuaHarnessAgentLoop


class LengthRewardRuaHarnessAgentLoop(NativeRuaHarnessAgentLoop):
    """Deduct cumulative per-reply overage from the simulator's trajectory reward."""

    def __init__(self, *, free_reply_tokens: int, excess_tokens_per_point: int, **kwargs):
        if free_reply_tokens < 1 or excess_tokens_per_point < 1:
            raise ValueError("Length reward token counts must be positive")
        super().__init__(**kwargs)
        self.free_reply_tokens = free_reply_tokens
        self.excess_tokens_per_point = excess_tokens_per_point

    async def _open_episode(self):
        # A simulator restart discards both the previous attempt and its overage.
        self.excess_reply_tokens = 0
        self.longest_reply_tokens = 0
        return await super()._open_episode()

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        turns_before = agent_data.assistant_turns
        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)
        # The native time/reply budget can end the episode without another generation.
        if agent_data.assistant_turns > turns_before:
            reply_tokens = len(agent_data.response_ids)
            self.excess_reply_tokens += max(0, reply_tokens - self.free_reply_tokens)
            self.longest_reply_tokens = max(self.longest_reply_tokens, reply_tokens)
        return state

    async def run(self, sampling_params, **kwargs):
        output = await super().run(sampling_params, **kwargs)
        penalty = min(output.reward_score, self.excess_reply_tokens / self.excess_tokens_per_point)
        output.reward_score -= penalty
        # Keep the simulator's binary `success` available for DAPO and initial-state sampling.
        output.extra_fields["reward_extra_info"].update(
            length_penalty=penalty,
            excess_reply_tokens=self.excess_reply_tokens,
            longest_reply_tokens=self.longest_reply_tokens,
        )
        return output
