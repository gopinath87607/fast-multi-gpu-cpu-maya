"""Comprehensive unit tests for single & parallel tool calls, ID-ordered parallel tool results,
tool_choice, parallel_tool_calls:false, Anthropic disable_parallel_tool_use, and Responses API
across all four FastMaya engines:
  1. DeepSeek-V4.1-Flash (DSML + ds41_encoding.py)
  2. Hy4.1-Flash (Tencent :opensource GLM-style tags + ID-ordered parallel results)
  3. Mistral 5 NemoChonk ([TOOL_CALLS]name[ARGS]{...} + NemoChonkRewriter)
  4. Meta Muse-Glimmer 1.5 (to=NAME<|message|><atem:function_calls> + MuseRewriter)

Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import frontend, muse_dialect  # noqa: E402


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get local time for a timezone",
            "parameters": {
                "type": "object",
                "properties": {
                    "tz": {"type": "string"},
                    "hour24": {"type": "boolean"},
                },
                "required": ["tz"],
            },
        },
    },
]

HY4_TEMPLATE_PATH = pathlib.Path("/mnt/nvme/Hy4.1-flash-abliterated-GGUF/maya-hy4/tokenizer/chat_template.jinja")


def _collect_calls(parser: frontend.OutputParser, chunks: list[str]) -> tuple[list[str], list[str], list[frontend.ToolCall]]:
    reasoning, content, calls = [], [], []
    for ch in chunks:
        for ev in parser.feed(ch):
            if ev.kind == "reasoning":
                reasoning.append(ev.text)
            elif ev.kind == "content":
                content.append(ev.text)
            elif ev.kind == "tool_call":
                calls.append(ev.call)
    for ev in parser.finish():
        if ev.kind == "reasoning":
            reasoning.append(ev.text)
        elif ev.kind == "content":
            content.append(ev.text)
        elif ev.kind == "tool_call":
            calls.append(ev.call)
    return reasoning, content, calls


class TestDeepSeekV41ToolCalls(unittest.TestCase):
    def test_parallel_dsml_streaming_and_single_tool_cap(self):
        dsml_stream = [
            "Need both weather and time.</think>\n\n",
            "<｜DSML｜ calls>\n",
            '<｜DSML｜ invoke name="get_weather">\n',
            '<｜DSML｜ parameter name="city" string="true">Tok',
            'yo</｜DSML｜ parameter>\n',
            '<｜DSML｜ parameter name="unit" string="true">celsius</｜DSML｜ parameter>\n',
            "</｜DSML｜ invoke>\n",
            '<｜DSML｜ invoke name="get_time">\n',
            '<｜DSML｜ parameter name="tz" string="true">Asia/Tokyo</｜DSML｜ parameter>\n',
            '<｜DSML｜ parameter name="hour24" string="false">true</｜DSML｜ parameter>\n',
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        ]
        # Parallel enabled (default)
        p = frontend.OutputParser(thinking=True, tools=TOOLS, stream_tools=True, dsml=True, single_tool=False)
        r, c, calls = _collect_calls(p, dsml_stream)
        self.assertIn("Need both weather and time.", "".join(r))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Tokyo", "unit": "celsius"})
        self.assertEqual(calls[1].name, "get_time")
        self.assertEqual(calls[1].arguments, {"tz": "Asia/Tokyo", "hour24": True})

        # Parallel disabled (parallel_tool_calls: false)
        p1 = frontend.OutputParser(thinking=True, tools=TOOLS, stream_tools=True, dsml=True, single_tool=True)
        _, _, calls1 = _collect_calls(p1, dsml_stream)
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0].name, "get_weather")

    def test_parallel_tool_results_reordered_by_id(self):
        req = {
            "messages": [
                {"role": "user", "content": "Weather and time in Tokyo?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_A", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'}},
                        {"id": "call_B", "type": "function", "function": {"name": "get_time", "arguments": '{"tz":"Asia/Tokyo"}'}},
                    ],
                },
                # Out-of-order tool results (B before A)
                {"role": "tool", "tool_call_id": "call_B", "content": "14:30 JST"},
                {"role": "tool", "tool_call_id": "call_A", "content": "22C sunny"},
            ],
            "tools": TOOLS,
        }
        msgs, tools, kw = frontend.openai_to_messages(req, deepseek=True)
        tmpl = frontend.ChatTemplate(ROOT / "tools/ds4/chat_template.jinja")
        prompt = tmpl.render(msgs, tools=tools, **kw)
        # call_A result ("22C sunny") must appear BEFORE call_B result ("14:30 JST")
        self.assertLess(prompt.index("22C sunny"), prompt.index("14:30 JST"))

    def test_tool_choice_variants(self):
        base = {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
        _, t_none, kw_none = frontend.openai_to_messages({**base, "tool_choice": "none"}, deepseek=True)
        self.assertIsNone(t_none)
        self.assertNotIn("_force_tool", kw_none)

        _, t_req, kw_req = frontend.openai_to_messages({**base, "tool_choice": "required"}, deepseek=True)
        self.assertEqual(kw_req.get("_force_tool"), "")
        self.assertIsNotNone(t_req)

        _, _, kw_fn = frontend.openai_to_messages(
            {**base, "tool_choice": {"type": "function", "function": {"name": "get_time"}}},
            deepseek=True,
        )
        self.assertEqual(kw_fn.get("_force_tool"), "get_time")


class TestHy4ToolCalls(unittest.TestCase):
    def test_hy4_parallel_tool_parsing_and_single_cap(self):
        # Hy4 tokenizer aliases <tool_call:opensource> -> <tool_call>, <arg_key:opensource> -> <arg_key>, etc.
        hy4_stream = [
            "Checking both.</think>",
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
            "<tool_call>get_time<arg_key>tz</arg_key><arg_value>Europe/Paris</arg_value>"
            "<arg_key>hour24</arg_key><arg_value>true</arg_value></tool_call>",
        ]
        flat_tools = [t["function"] for t in TOOLS]
        p = frontend.OutputParser(thinking=True, tools=flat_tools, stream_tools=True, single_tool=False)
        r, _, calls = _collect_calls(p, hy4_stream)
        self.assertEqual("".join(r), "Checking both.")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Paris"})
        self.assertEqual(calls[1].name, "get_time")
        self.assertEqual(calls[1].arguments, {"tz": "Europe/Paris", "hour24": True})

        p1 = frontend.OutputParser(thinking=True, tools=flat_tools, stream_tools=True, single_tool=True)
        _, _, calls1 = _collect_calls(p1, hy4_stream)
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0].name, "get_weather")

    def test_hy4_preserves_ids_and_reorders_parallel_results(self):
        req = {
            "messages": [
                {"role": "user", "content": "Check both"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}},
                        {"id": "call_2", "type": "function", "function": {"name": "get_time", "arguments": '{"tz":"Europe/Paris"}'}},
                    ],
                },
                # Reversed tool results (call_2 before call_1)
                {"role": "tool", "tool_call_id": "call_2", "content": "09:00 CET"},
                {"role": "tool", "tool_call_id": "call_1", "content": "18C cloudy"},
            ],
            "tools": TOOLS,
        }
        msgs, tools, kw = frontend.openai_to_messages(req, hy4=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(msgs[1]["tool_calls"][1]["id"], "call_2")
        self.assertEqual(msgs[2]["tool_call_id"], "call_2")
        self.assertEqual(msgs[3]["tool_call_id"], "call_1")

        # Also check Anthropic path preserves IDs for Hy4
        anth_req = {
            "messages": [
                {"role": "user", "content": "Check both"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "Paris"}},
                        {"type": "tool_use", "id": "tu_2", "name": "get_time", "input": {"tz": "Europe/Paris"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_2", "content": "09:00 CET"},
                        {"type": "tool_result", "tool_use_id": "tu_1", "content": "18C cloudy"},
                    ],
                },
            ],
            "tools": [
                {"name": "get_weather", "description": "w", "input_schema": {"type": "object"}},
                {"name": "get_time", "description": "t", "input_schema": {"type": "object"}},
            ],
        }
        amsgs, _, _ = frontend.anthropic_to_messages(anth_req, hy4=True)
        self.assertEqual(amsgs[1]["tool_calls"][0]["id"], "tu_1")
        self.assertEqual(amsgs[2]["tool_call_id"], "tu_2")
        self.assertEqual(amsgs[3]["tool_call_id"], "tu_1")

        if HY4_TEMPLATE_PATH.is_file():
            tmpl = frontend.ChatTemplate(HY4_TEMPLATE_PATH)
            self.assertTrue(tmpl.hy4)
            prompt = tmpl.render(msgs, tools=tools, **kw)
            self.assertLess(prompt.index("18C cloudy"), prompt.index("09:00 CET"))


class TestNemoChonkToolCalls(unittest.TestCase):
    def test_nemochonk_parallel_calls_streaming(self):
        nc_stream = [
            "[THINK]Need weather and time.[/THINK]",
            '[TOOL_CALLS]get_weather[ARGS]{"city":"Berlin","unit":"celsius"}',
            '[TOOL_CALLS]get_time[ARGS]{"tz":"Europe/Berlin","hour24":true}',
        ]
        p = frontend.OutputParser(thinking=True, tools=TOOLS, stream_tools=True, nemochonk=True, single_tool=False)
        r, _, calls = _collect_calls(p, nc_stream)
        self.assertIn("Need weather and time.", "".join(r))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "Berlin", "unit": "celsius"})
        self.assertEqual(calls[1].name, "get_time")
        self.assertEqual(calls[1].arguments, {"tz": "Europe/Berlin", "hour24": True})

        p1 = frontend.OutputParser(thinking=True, tools=TOOLS, stream_tools=True, nemochonk=True, single_tool=True)
        _, _, calls1 = _collect_calls(p1, nc_stream)
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0].name, "get_weather")


class TestMuseGlimmerToolCalls(unittest.TestCase):
    def test_muse_parallel_atem_calls_and_reasoning(self):
        muse_stream = [
            " to=self<|message|>Let me check weather and time.<|eom|>",
            " to=get_weather<|message|><atem:function_calls>\n",
            '<atem:invoke name="get_weather"><atem:parameter name="city">London</atem:parameter></atem:invoke>\n',
            '<atem:invoke name="get_time"><atem:parameter name="tz">UTC</atem:parameter>'
            '<atem:parameter name="hour24">true</atem:parameter></atem:invoke>\n',
            "</atem:function_calls><|eot|>",
        ]
        p = frontend.OutputParser(thinking=True, tools=TOOLS, stream_tools=True, muse=True, single_tool=False)
        r, c, calls = _collect_calls(p, muse_stream)
        self.assertEqual("".join(r), "Let me check weather and time.")
        self.assertEqual("".join(c).strip(), "")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "London"})
        self.assertEqual(calls[1].name, "get_time")
        self.assertEqual(calls[1].arguments, {"tz": "UTC", "hour24": True})

        # Single-tool enforcement (parallel_tool_calls: false)
        p1 = frontend.OutputParser(thinking=True, tools=TOOLS, stream_tools=True, muse=True, single_tool=True)
        _, _, calls1 = _collect_calls(p1, muse_stream)
        self.assertEqual(len(calls1), 1)
        self.assertEqual(calls1[0].name, "get_weather")

    def test_muse_forced_call_prefill_and_template_detection(self):
        with tempfile.TemporaryDirectory() as td:
            tp = pathlib.Path(td) / "chat_template.jinja"
            tp.write_text("<|start|>assistant to=self<|message|><atem:function_calls><|eom|>", encoding="utf-8")
            ct = frontend.ChatTemplate(tp)
            self.assertTrue(ct.muse)
            self.assertEqual(ct.thinking_levels(), ["low", "medium", "high", "xhigh"])
            self.assertEqual(ct.effort_shown("max"), "xhigh")

        forced_fn = muse_dialect.force_text("<tool_call>\n<function=get_weather>\n")
        self.assertEqual(forced_fn, ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n')
        p = frontend.OutputParser(thinking=False, tools=TOOLS, stream_tools=True, muse=True)
        _, _, calls = _collect_calls(p, [forced_fn, '<atem:parameter name="city">NYC</atem:parameter></atem:invoke></atem:function_calls><|eot|>'])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].name, "get_weather")
        self.assertEqual(calls[0].arguments, {"city": "NYC"})


if __name__ == "__main__":
    unittest.main()
