"""Conversion and tool-prefix injection for Harness-R1 agent SFT."""

from __future__ import annotations

from types import SimpleNamespace

from duet.train.agent_sft import (
    already_has_tools_preamble,
    convert_openai_messages,
    infer_benchmark,
    inject_tools,
    to_tool_call,
    tools_for,
)


ALFWORLD_ASSISTANT = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "index": 0,
            "function": {"name": "take_action", "arguments": '{"action": "look"}'},
        }
    ],
}

WEBSHOP_ASSISTANT = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "call_2",
            "type": "function",
            "function": {"name": "search_action", "arguments": {"keywords": "gray shorts"}},
        }
    ],
}


def test_infer_benchmark_from_metadata_and_tools():
    assert infer_benchmark([], {"benchmark": "alfworld"}) == "alfworld"
    assert infer_benchmark([ALFWORLD_ASSISTANT], {}) == "alfworld"
    assert infer_benchmark([WEBSHOP_ASSISTANT], {}) == "webshop"
    assert tools_for([ALFWORLD_ASSISTANT], {})[0]["name"] == "take_action"


def test_convert_wraps_openai_tool_calls():
    messages = convert_openai_messages(
        [
            {"role": "system", "content": "protocol"},
            {"role": "user", "content": "obs"},
            ALFWORLD_ASSISTANT,
            {"role": "tool", "tool_call_id": "call_1", "content": "You see a mug."},
        ]
    )
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "tool"]
    tool_call = messages[2]["tool_calls"][0]
    assert tool_call.function.name == "take_action"
    assert tool_call.function.arguments == '{"action": "look"}'


def test_to_tool_call_accepts_object_arguments():
    tool_call = to_tool_call(WEBSHOP_ASSISTANT["tool_calls"][0])
    assert tool_call.function.name == "search_action"
    assert '"gray shorts"' in tool_call.function.arguments


def test_inject_tools_adds_preamble_once():
    renderer = SimpleNamespace(
        create_conversation_prefix_with_tools=lambda tools, system_prompt="": [
            {"role": "system", "content": f"<tools>{tools[0]['name']}</tools>\n{system_prompt}"}
        ]
    )
    messages = inject_tools(
        [{"role": "system", "content": "protocol"}, {"role": "user", "content": "obs"}],
        tools_for([ALFWORLD_ASSISTANT], {}),
        renderer,
    )
    assert messages[0]["content"].startswith("<tools>take_action</tools>")
    assert "protocol" in messages[0]["content"]
    again = inject_tools(messages, tools_for([ALFWORLD_ASSISTANT], {}), renderer)
    assert again[0]["content"] == messages[0]["content"]
    assert already_has_tools_preamble(again)
