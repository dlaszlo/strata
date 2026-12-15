"""Comet tokenizer, prompt, and native pipe coverage without a running engine."""

import hashlib
import io
import json
import os
from pathlib import Path
import queue
import threading
from types import SimpleNamespace

import pytest

from serve import comet_kind, frontend, server
from strata_tokenizer import BYTE_TO_UNICODE, Tokenizer


ORACLE_FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "comet_llama_vocab.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("pre", ["pixtral", "tekken"])
def test_tekken_split_whole_words_and_specials(pre):
    base = list(BYTE_TO_UNICODE.values())
    words = ["Hello", "ĠWorld"]
    specials = ["<|im_end|>", "<think>"]
    tok = Tokenizer(base + words + specials, [], [1] * 258 + [3, 4], pre)
    assert tok._split("helloWorld 2026?!/\néÉ") == ["hello", "World", " ", "2", "0", "2", "6", "?!/\n", "éÉ"]
    assert tok.encode("Hello World") == [256, 257]
    assert tok.encode("<|im_end|><think>", parse_special=True) == [258, 259]
    assert tok.encode("<|im_end|><think>")[-1:] == [259]
    assert 258 not in tok.encode("<|im_end|>")
    assert tok.decode(tok.encode("中文 e\u0301\n")) == "中文 e\u0301\n"


def test_native_profile_keeps_placement_and_uses_gen_protocol():
    args = ["--model", "comet.gguf", "--ctx", "64", "--cache-mib", "512", "--peer-mib", "256"]
    cfg = {"arch": "comet", "exe": "./strata-comet", "gpu": [1, 0], "args": args}
    assert server.engine_args(cfg) == args
    assert server.engine_args({**cfg, "args": [*args, "--serve"]}) == args
    assert server.ordered_gpus(cfg, scores={1: 100, 0: 1}) == [1, 0]
    assert server.default_model_name(cfg) == "comet-60b-a12b"
    with pytest.raises(ValueError, match="one concurrent request"):
        server.engine_args({**cfg, "parallel": 2})

    engine = server.StrataEngine.__new__(server.StrataEngine)
    engine.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
    engine.lines = queue.Queue()
    engine.comet_engine, engine.can_stop, engine.max_context, engine.silence_s = True, False, 64, 0
    for line in ("PP 2 2 1", "T 1033", "T 11", "DONE 2 2 1 4 eos"):
        engine.lines.put(line)
    sampling = {"temperature": 0.3, "top_p": 0.9, "min_p": 0, "top_k": 0, "seed": 19}
    assert list(engine.generate([10, 11], 4, sampling, threading.Event())) == [None, 1033, 11]
    assert engine.proc.stdin.getvalue() == "GEN 4 temperature=0.3 top_p=0.9 min_p=0 top_k=0 seed=19 10,11\n"
    assert engine.last["finish"] == "eos"
    with pytest.raises(ValueError, match="logprobs"):
        list(engine.generate([10, 11], 4, {"logprobs": True}, threading.Event()))


@pytest.mark.parametrize("ctx", ["0", "1", "131073", "262144", "262145", "1.5"])
def test_comet_context_limit(ctx):
    args = ["--model", "comet.gguf", "--ctx", ctx]
    cfg = {"arch": "comet", "exe": "./strata-comet", "args": args}
    if ctx in ("1", "131073", "262144"):
        assert server.engine_args(cfg) == args
    else:
        with pytest.raises(ValueError, match="--ctx"):
            server.engine_args(cfg)


def test_comet_template_options_and_streaming_tools():
    source = "{{ medium_effort }}|{{ truncate_history_thinking }}|" \
             "{% if enable_thinking is not defined or enable_thinking %}<think>{% else %}<think></think>{% endif %}"
    template = frontend.ChatTemplate(source=source, comet=True)
    messages = [{"role": "user", "content": "Hello."}]
    assert template.render(messages) == "False|False|<think>"
    assert template.render(messages, reasoning_effort="medium") == "True|False|<think>"
    assert template.render(messages, enable_thinking=False, truncate_history_thinking=True) == "False|True|<think></think>"
    previous_family = frontend._FAMILY
    try:
        frontend.use_family("comet")
        rendered, tools, kwargs = frontend.openai_to_messages({
            "messages": messages, "reasoning_effort": "medium",
            "chat_template_kwargs": {"enable_thinking": True, "truncate_history_thinking": True},
        })
        assert template.render(rendered, tools=tools, **kwargs) == "True|True|<think>"
    finally:
        frontend.use_family(previous_family)

    tools = [{"name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
    parser = frontend.parser_for_template(template.source)(thinking=True, tools=tools)
    raw = "Need a lookup.</think>\n<tool_call>\n<function=lookup>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>"
    events = [event for ch in raw for event in parser.feed(ch)] + parser.finish()
    assert "".join(event.text for event in events if event.kind == "reasoning") == "Need a lookup."
    assert [event.call.arguments for event in events if event.kind == "tool_call"] == [{"q": "hello"}]


@pytest.fixture(scope="module")
def local_comet():
    model = os.environ.get("STRATA_TEST_COMET_GGUF")
    if not model:
        pytest.skip("requires the local Comet GGUF")
    tok, template = comet_kind.load_assets(Path(model))
    return tok, template


def test_local_gguf_prompt(local_comet):
    tok, template = local_comet
    svc = server.Service(server.MockEngine(tok, "hello"), tok, template)
    messages = [{"role": "user", "content": "Hello."}]
    assert svc.stop_ids == {2, 11}
    assert template.caps["supports_parallel_tool_calls"]
    assert template.caps["supports_preserve_reasoning"]
    assert svc.encode_prompt(messages, None, {"enable_thinking": False}) == [
        10, 25708, 1010, 11, 1010, 10, 3263, 1010, 22177, 1046, 11, 1010, 10, 1503, 19464, 1010, 12, 13,
    ]


@pytest.mark.parametrize("case", ORACLE_FIXTURE["cases"], ids=lambda case: case["case"])
def test_cpu_llama_vocab_oracle(local_comet, case):
    tok, template = local_comet
    inputs = case["input"]
    if "text" in inputs:
        ids = tok.encode(inputs["text"], parse_special=inputs["special"])
    else:
        request = {
            "messages": [ORACLE_FIXTURE["messages"][key] for key in inputs["messages"]],
            "tools": ORACLE_FIXTURE["tools"] if inputs.get("tools") else None,
            "chat_template_kwargs": {"enable_thinking": inputs.get("thinking", True),
                                     "medium_effort": inputs.get("medium_effort", False)},
        }
        svc = server.Service(server.MockEngine(tok, "hello"), tok, template)
        previous_family = frontend._FAMILY
        try:
            svc.set_family("comet")
            messages, tools, kwargs = frontend.openai_to_messages(request)
            prompt = svc.render_prompt(messages, tools, kwargs)
            ids = svc.encode_prompt(messages, tools, kwargs)
        finally:
            frontend.use_family(previous_family)
        assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == case["prompt_sha256"]
    token_bytes = json.dumps(ids, separators=(",", ":")).encode("ascii")
    assert len(ids) == case["tokens"]
    assert hashlib.sha256(token_bytes).hexdigest() == case["token_sha256"]
