import json

from fast_rua.agent_loop.protocol import InvalidAction
from fast_rua.agent_loop.tool_parser import JsonBlockToolParser, NoToolCall
from fast_rua.envs.rua_harness.protocol import parse_action
from verl.experimental.agent_loop.tool_parser import FunctionCall, ToolParser
from verl.utils.ray_utils import get_event_loop


@ToolParser.register("rua_harness")
class RuaHarnessToolParser(JsonBlockToolParser):
    """Serialize one Python/finish call to the selected Fast-RUA environment tool."""

    async def parse(self, responses_ids, tools):
        text = await get_event_loop().run_in_executor(None, self.tokenizer.decode, responses_ids)
        try:
            action = parse_action(text)
        except InvalidAction as exc:
            raise NoToolCall(str(exc), text, text.rpartition("</think>")[2]) from exc
        return text, [FunctionCall(name=tools[0].function.name, arguments=json.dumps(action))]


@ToolParser.register("rua_harness_native")
class NativeRuaHarnessParser(JsonBlockToolParser):
    """Use the same Qwen XML extractor and function schemas as the native SFT harness."""

    def set_tools(self, schemas):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        self.schemas = schemas
        self.request = ChatCompletionRequest(model="rua_harness", messages=[], tools=schemas)

    def extract_text(self, text):
        from vllm.tool_parsers import ToolParserManager

        if self.tokenizer.eos_token:
            text = text.removesuffix(self.tokenizer.eos_token)
        parser = ToolParserManager.get_tool_parser("qwen3_xml")(self.tokenizer)
        extracted = parser.extract_tool_calls(text, self.request)
        if not extracted.tool_calls:
            raise NoToolCall("No native Qwen XML tool call", extracted.content or "", text)
        calls = [
            FunctionCall(name=call.function.name, arguments=call.function.arguments, tool_call_id=call.id)
            for call in extracted.tool_calls
        ]
        return extracted.content or "", calls

    async def parse(self, responses_ids, tools):
        def decode_and_parse():
            text = self.tokenizer.decode(responses_ids, skip_special_tokens=False)
            return self.extract_text(text)

        return await get_event_loop().run_in_executor(None, decode_and_parse)
