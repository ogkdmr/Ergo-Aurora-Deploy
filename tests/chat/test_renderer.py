"""Chat rendering: messages -> token ids (ported from vLLM PR #71117 tests/renderers/test_ergo.py),
checked against scripts/run_ergo.py:chat_ids and the model's chat_template.jinja."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("vllm", reason="needs vLLM (Aurora frameworks module)")
from conftest import ids_of, need_model_file

from vllm_ergo_xpu.renderer import DEFAULT_SYSTEM_PROMPT, encode_ergo_messages

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "enum": ["a"]}},
                   "required": ["city"]}}}]


# ---- ported upstream tests (tiny tokenizer, no model files) ----

def test_reference_conversation_token_sequence(tiny):
    """Default system prompt, reasoning and two calls in history, tool results in call
    order, an open reasoning block."""
    messages = [
        {"role": "user", "content": "the quick fox"},
        {"role": "assistant", "reasoning_content": "brown", "content": "now", "tool_calls": [
            {"id": "a", "function": {"name": "f", "arguments": '{"x": 1}'}},
            {"id": "b", "function": {"name": "g", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": "sunny"},
        {"role": "tool", "tool_call_id": "a", "content": "21C"},
    ]
    assert encode_ergo_messages(messages, tiny) == ids_of(
        tiny, "System", 0, DEFAULT_SYSTEM_PROMPT, 100,
        "\nUser", 0, "the quick fox", 100,
        "\nAssistant", 0, 1, "brown", 2, "now",
        3, '{"name":"f","arguments":{"x":1}}', 4, 3, '{"name":"g","arguments":{}}', 4, 100,
        "\nCodeExecutor", 0, "21C", 100,
        "\nCodeExecutor", 0, "sunny", 100,
        "\nAssistant", 0, 1)


def test_thinking_off_closes_the_reasoning_block(tiny):
    ids = encode_ergo_messages([{"role": "user", "content": "hi"}], tiny, thinking=False)
    assert tiny.decode(ids).endswith("\nAssistant<ctrl0><ctrl1><ctrl2>")


def test_tools_join_the_first_system_turn(tiny):
    messages = [{"role": "system", "content": "be brief"}, {"role": "system", "content": "second"},
                {"role": "user", "content": "hi"}]
    text = tiny.decode(encode_ergo_messages(messages, tiny, tools=TOOLS))
    block = ('[{"type":"function","function":{"name":"get_weather","description":"Weather for a city.",'
             '"parameters":{"type":"object","properties":{"city":{"type":"string","enum":["a"]}},'
             '"required":["city"]}}}]')
    assert text.startswith("System<ctrl0>be brief\nThe tool definition is:\n\n```json\n"
                           f"{block}\n```<ctrl100>\nSystem<ctrl0>second<ctrl100>")


def _tool_payload(tokenizer, tools) -> str:
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    text = tokenizer.decode(encode_ergo_messages(messages, tokenizer, tools=tools))
    return text.split("```json\n", 1)[1].split("\n```<ctrl100>", 1)[0]


def test_tool_definitions_keep_full_schema_in_client_order(tiny):
    """Nested schemas, `$ref`, client key order and Unicode reach the prompt as compact
    JSON; function-level fields such as `strict` do not."""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam

    schema = {"properties": {"todos": {"type": "array", "items": {"$ref": "#/$defs/todo"}},
                             "status": {"anyOf": [{"enum": ["a"]}, {"const": "b"}]}},
              "type": "object", "$defs": {"todo": {"type": "string"}}}
    tool = ChatCompletionToolsParam.model_validate({"type": "function", "function": {
        "name": "todowrite", "description": "café 列表", "parameters": schema, "strict": True}})
    assert _tool_payload(tiny, [tool.model_dump()]) == (
        '[{"type":"function","function":{"name":"todowrite","description":"café 列表","parameters":'
        '{"properties":{"todos":{"type":"array","items":{"$ref":"#/$defs/todo"}},'
        '"status":{"anyOf":[{"enum":["a"]},{"const":"b"}]}},"type":"object",'
        '"$defs":{"todo":{"type":"string"}}}}}]')


@pytest.mark.parametrize(("params", "expected"), [
    (None, '{"type":"object","properties":{}}'),
    ({"required": []}, '{"type":"object","properties":{},"required":[]}'),
    ({"required": [], "type": "object"}, '{"required":[],"type":"object","properties":{}}'),
])
def test_tool_definitions_add_missing_root_defaults(tiny, params, expected):
    tool = {"type": "function", "function": {"name": "f", "parameters": params}}
    assert _tool_payload(tiny, [tool]) == (
        f'[{{"type":"function","function":{{"name":"f","description":"","parameters":{expected}}}}}]')


@pytest.mark.parametrize("params", [[], "string"])
def test_tool_parameters_must_be_an_object(tiny, params):
    tool = {"type": "function", "function": {"name": "f", "parameters": params}}
    with pytest.raises(ValueError, match="parameters must be a JSON object"):
        encode_ergo_messages([{"role": "user", "content": "hi"}], tiny, tools=[tool])


def test_continue_final_message_leaves_the_turn_open(tiny):
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "the quick"}]
    text = tiny.decode(encode_ergo_messages(messages, tiny, continue_final_message=True))
    assert text.endswith("\nAssistant<ctrl0><ctrl1><ctrl2>the quick")


def test_text_parts_render_as_text(tiny):
    parts = [
        {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "the quick"},
                                          {"type": "refusal", "refusal": " no"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "brown "}, {"type": "text", "text": "fox"}]},
    ]
    plain = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "the quick no"},
             {"role": "user", "content": "brown fox"}]
    assert encode_ergo_messages(parts, tiny) == encode_ergo_messages(plain, tiny)


def test_non_text_parts_are_rejected(tiny):
    image = {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
    with pytest.raises(ValueError, match="only text content parts.*'input_image'"):
        encode_ergo_messages([{"role": "user", "content": [image]}], tiny)


# ---- real tokenizer: scripts/run_ergo.py and chat_template.jinja are the ground truth ----

def _run_ergo():
    spec = importlib.util.spec_from_file_location(
        "run_ergo", Path(__file__).resolve().parents[2] / "scripts" / "run_ergo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_single_user_message_matches_run_ergo_chat_ids(ergo):
    run_ergo = _run_ergo()
    assert run_ergo.SYS == DEFAULT_SYSTEM_PROMPT
    for prompt in run_ergo.PROMPTS:
        assert encode_ergo_messages([{"role": "user", "content": prompt}], ergo) == run_ergo.chat_ids(prompt)


def _jinja_ids(tokenizer, messages, **kwargs) -> list[int]:
    """Render chat_template.jinja to text with transformers' Jinja environment, then
    encode each span between CONTROL pieces and insert the CONTROL ids."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    template = Path(need_model_file("chat_template.jinja")).read_text()
    text = _compile_jinja_template(template).render(messages=messages, add_generation_prompt=True, **kwargs)
    ids: list[int] = []
    for span in re.split(r"(<ctrl\d+>)", text):
        ids += [tokenizer.control_ids[span]] if span in tokenizer.control_ids else tokenizer.encode(span)
    return ids


def _call(id_, name, args):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


CONVERSATIONS = {
    "default_system": [{"role": "user", "content": "Who are you?"}],
    "system_and_history": [
        {"role": "system", "content": "Answer in one word.\n"},
        {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "reasoning_content": "Easy.", "content": "Paris"},
        {"role": "user", "content": [{"type": "text", "text": "And "}, {"type": "text", "text": "Italy?"}]},
    ],
    "developer_role": [{"role": "developer", "content": "Be terse."}, {"role": "user", "content": "hi"}],
    "tool_calls_and_results": [
        {"role": "user", "content": "Weather in a and b?"},
        {"role": "assistant", "reasoning_content": "Two calls.", "content": "",
         "tool_calls": [_call("c1", "get_weather", '{"city":"a"}'),
                        _call("c2", "get_weather", {"city": "b", "note": "café"})]},
        {"role": "tool", "tool_call_id": "zz", "content": "unmatched"},
        {"role": "tool", "tool_call_id": "c2", "content": "rain"},
        {"role": "tool", "tool_call_id": "c1", "content": "sun"},
        {"role": "assistant", "content": "a: sun, b: rain"},
        {"role": "user", "content": "Thanks"},
    ],
    "tool_result_without_call": [
        {"role": "user", "content": "x"}, {"role": "tool", "tool_call_id": "q", "content": "y"}],
}


@pytest.mark.parametrize("tools", [None, TOOLS], ids=["no_tools", "tools"])
@pytest.mark.parametrize("enable_thinking", [None, True, False])
@pytest.mark.parametrize("name", list(CONVERSATIONS))
def test_matches_chat_template_jinja(ergo, name, enable_thinking, tools):
    messages = CONVERSATIONS[name]
    kwargs = {"tools": tools} if tools else {}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    expected = _jinja_ids(ergo, messages, **kwargs)
    assert encode_ergo_messages(messages, ergo, tools=tools, thinking=enable_thinking is not False) == expected


def test_string_arguments_are_compacted(ergo):
    """Deviation from the Jinja template, as upstream: string arguments are re-serialized
    compactly instead of pasted verbatim, matching what the model generates."""
    spaced = [{"role": "user", "content": "x"},
              {"role": "assistant", "tool_calls": [_call("c", "f", '{"x": 1, "y": "é"}')]}]
    compact = [{"role": "user", "content": "x"},
               {"role": "assistant", "tool_calls": [_call("c", "f", json.dumps({"x": 1, "y": "é"},
                                                                                ensure_ascii=False,
                                                                                separators=(",", ":")))]}]
    assert encode_ergo_messages(spaced, ergo) == _jinja_ids(ergo, compact)
