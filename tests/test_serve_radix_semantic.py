#!/usr/bin/env python3
"""Unit tests for serve/server.py SemanticToolCallCanon & 1-turn assistant deepseek_restore_points.
Pure CPU, zero GPU usage.
Benchmarks & optimization by Gopi (@gopinath87607) — https://github.com/gopinath87607/fast-multi-gpu-cpu-maya
"""
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("maya_serve_server", ROOT / "serve" / "server.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_semantic_tool_call_canon():
    assert mod.canonical_json_args("") == "{}"
    assert mod.canonical_json_args("   ") == "{}"
    assert mod.canonical_json_args(None) == "{}"
    assert mod.canonical_json_args('{"b": 2, "a": 1}') == '{"a":1,"b":2}'
    assert mod.canonical_json_args('{\n  "a": 1,\n  "b": 2\n}') == '{"a":1,"b":2}'
    assert mod.canonical_json_args("not json") is None

    canon = mod.SemanticToolCallCanon()
    orig_raw = '{"path": "/src/main.cpp", "line": 42}'
    canon.record("read_file", orig_raw)

    # Harness re-orders keys and pretty-prints whitespace
    msgs = [
        {"role": "user", "content": "read main"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{\n  "line": 42,\n  "path": "/src/main.cpp"\n}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "int main(){}"},
    ]
    restored = canon.restore_messages(msgs)
    assert restored[1]["tool_calls"][0]["function"]["arguments"] == orig_raw
    # Original list must not be mutated in place
    assert msgs[1]["tool_calls"][0]["function"]["arguments"] != orig_raw

    # Different tool name must NOT cross-match
    msgs_other = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": '{"line":42,"path":"/src/main.cpp"}'}}
            ],
        }
    ]
    assert canon.restore_messages(msgs_other) is msgs_other
    print("PASS test_semantic_tool_call_canon")


def test_deepseek_restore_points_turn_rewind():
    USER = 100
    SYS = 101
    ASST = 102
    # Build prompt: 300 sys + USER(u1) + 300 tok + ASST(a1) + 300 tok + USER(u2) + 300 tok + ASST(a2) + 300 tok + USER(u3) + 600 tok + ASST(open)
    ids = (
        [1] * 300
        + [USER] + [2] * 300
        + [ASST] + [3] * 300
        + [USER] + [4] * 300
        + [ASST] + [5] * 300
        + [USER] + [6] * 600
        + [ASST]
    )
    pos_u1 = 300
    pos_a2 = 300 + 301 + 301 + 301
    pos_u3 = pos_a2 + 301

    p_slow = mod.deepseek_restore_points(ids, USER, SYS, tail=512, least=256, asst_id=ASST)
    p_fast = mod.deepseek_restore_points_fast(ids, USER, SYS, tail=512, least=256, asst_id=ASST)
    assert p_slow == p_fast, f"Mismatch slow={p_slow} fast={p_fast}"
    assert p_slow["shared"] == pos_u1
    assert p_slow["marks"] == [pos_a2, pos_u3], f"Unexpected marks: {p_slow}"
    assert p_slow["tail"] == len(ids) - 512

    # Without asst_id -> backward-compatible exact old behavior
    p_old_slow = mod.deepseek_restore_points(ids, USER, SYS, tail=512, least=256)
    p_old_fast = mod.deepseek_restore_points_fast(ids, USER, SYS, tail=512, least=256)
    assert p_old_slow == p_old_fast
    assert p_old_slow["marks"] == [pos_u3]
    print("PASS test_deepseek_restore_points_turn_rewind")


if __name__ == "__main__":
    test_semantic_tool_call_canon()
    test_deepseek_restore_points_turn_rewind()
    print("ALL SERVE PYTHON TESTS PASSED!")
