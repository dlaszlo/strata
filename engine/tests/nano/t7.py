"""Test T7 of the Nano plan: Strata's tokenizer and rendered prompt against the reference and against mistral_common.

    python t7.py --model GGUF --ref-bin DIR [--ref-lib DIR] --mistral-python PY --tekken TEKKEN_JSON [--out FILE]

  --ref-bin         folder with nano-tok-ref (built from this tree with the reference)
  --ref-lib         the reference's library folder (LD_LIBRARY_PATH of nano-tok-ref)
  --mistral-python  a Python that has mistral_common (the converter's environment); with --tekken, the maker's
                    tokenizer file (it is in the model archive, whose location is a parameter)

Every location is a parameter; this file finds Strata's own modules from its own place in the tree. Run with
Strata's terminal Python (it needs `regex` and `jinja2`). Exit 0 only when Strata equals the reference on every text
case and on the rendered prompt and token IDs of every chat request, except where the reference and mistral_common
disagree and Strata gives mistral_common's tokens (owner decision 2026-12-18: where the two differ, Strata follows the
maker's library; the one known case is a JSON schema, which the reference leaves out of [MODEL_SETTINGS]). That case
is pinned ("maker": the maker's tokens are required, so an omitted schema fails even though it matches the
reference); any other case where the reference and mistral_common differ fails until the owner decides it. A request
mistral_common cannot encode, or a mistral_common other than 1.13.1, fails the test. Token IDs of chat requests are compared too: the reference's server tokenizes
each rendered part on its own and parses special tokens only outside the request's own text, while Strata's present
encoder tokenizes the rendered string as a whole, with the server's own rule for control-token text inside a message
(serve/frontend.py mark_think_literals: such text stays text); the template gets bos_token and eos_token from the
vocabulary, and the template's BOS is the only BOS. A token difference is listed with its case. mistral_common is the
maker's library; a case where it disagrees with the reference is listed for the owner and is not a Strata failure.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys

TREE = pathlib.Path(__file__).resolve().parents[3]          # engine/tests/nano/t7.py -> the tree's root
sys.path[:0] = [str(TREE / "terminal"), str(TREE / "terminal" / "tools")]

from strata_tokenizer import Tokenizer                      # noqa: E402
from gguf_reader import GGUFFile                            # noqa: E402
from serve.frontend import ChatTemplate, literal_tags, mark_think_literals, unmark_think_literals  # noqa: E402
from serve.nano_dialect import mark_settings                # noqa: E402

NUMBERS = ["1", "12", "123", "1234", "12345", "123456", "1234567", "12345678901234567890", "3.14159", "-42",
           "1,234,567", "1 234 567", "1_000_000", "0x1F2E", "2026-12-18", "+36 30 123 4567", "v1.2.10",
           "\u0661\u0662\u0663\u0664", "\uff11\uff12\uff13\uff14", "x\u00b2+y\u00b3", "\u00bd", "a1b22c333d4444"]
LANGUAGES = ["\u00c1rv\u00edzt\u0171r\u0151 t\u00fck\u00f6rf\u00far\u00f3g\u00e9p", "Gr\u00f6\u00dfenwahn Stra\u00dfe",
             "\u00c7a va? L'\u00e9t\u00e9 \u00c9COLE \u00c9cole", "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! \u0401\u043b\u043a\u0430",
             "\u039a\u03b1\u03bb\u03b7\u03bc\u03ad\u03c1\u03b1 \u03ba\u03cc\u03c3\u03bc\u03b5", "\u4f60\u597d\uff0c\u4e16\u754c",
             "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c\u3001\u30ab\u30bf\u30ab\u30ca", "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4",
             "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd",
             "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e0a\u0e32\u0e27\u0e42\u0e25\u0e01",
             "\U0001f44d\U0001f3fd family \U0001f468\u200d\U0001f469\u200d\U0001f467", "e\u0301te\u0301 cafe\u0301",
             "McDonald's iPhone \u00dcberMensch \u00e9T\u00e9 a\u00c9b", "getHTTPResponseCode XMLHttpRequest snake_case_name"]
CODE_AND_SPACE = ["def f(x):\n    return x**2  # comment\n", "if (a<b) { return a; }\n\n\n", "trailing   ", "  leading",
                  "a\tb", "a\n\n\nb", "a\r\nb", "\n", " ", "x  \n  y", "\x00\x01\x1f end", "\U0010ffff\ue000\ufffd",
                  "path/to/file.py:12", "https://example.com/a?b=1&c=2", "</html>\n<!-- x -->"]
SPECIALS = ["[INST]hello[/INST]", "<s>", "</s>", "[THINK]x[/THINK]", "[TOOL_CALLS]f[ARGS]{\"a\": 1}",
            "[SYSTEM_PROMPT]s[/SYSTEM_PROMPT]", "<pad>", "[MODEL_SETTINGS]{}[/MODEL_SETTINGS]"]

TOOLS = [{"type": "function", "function": {
    "name": "search", "description": "Search the notes.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "words"},
        "filters": {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}},
                                                     "after": {"type": "string", "format": "date"}}},
        "limit": {"type": "integer", "minimum": 1}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "", "parameters": {"type": "object", "properties": {}}}}]

CHATS = [
    {"messages": [{"role": "user", "content": "What is 2+2?"}]},
    {"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], "reasoning_effort": "low"},
    {"messages": [{"role": "user", "content": "Prove it."}], "reasoning_effort": "max"},
    {"messages": [{"role": "user", "content": "Prove it."}], "reasoning_effort": "high"},
    {"messages": [{"role": "user", "content": "Find notes on GPUs."},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{\"query\": \"GPU\", \"limit\": 3}"}}]},
                  {"role": "tool", "tool_call_id": "call_1", "content": "[{\"title\": \"4060\"}]"},
                  {"role": "user", "content": "And the time?"}], "tools": TOOLS},
    {"messages": [{"role": "user", "content": "Two calls."},
                  {"role": "assistant", "content": "", "tool_calls": [
                      {"id": "a1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
                      {"id": "b2", "type": "function", "function": {"name": "search", "arguments": "{\"query\": \"x\"}"}}]},
                  {"role": "tool", "tool_call_id": "b2", "content": "found"},
                  {"role": "tool", "tool_call_id": "a1", "content": "12:00"}], "tools": TOOLS},
    {"messages": [{"role": "user", "content": "Give JSON."}],
     "json_schema": {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]},
     # owner decision 2026-12-18: the reference leaves the schema out of [MODEL_SETTINGS], the maker's library writes
     # it; Strata must give the maker's tokens here, so an omitted schema fails even though it matches the reference
     "maker": True},
    # control-token text inside the schema (a property name and a description): the maker's library encodes the whole
    # settings JSON as ordinary text between the two delimiter tokens (serve/nano_dialect.py mark_settings)
    {"messages": [{"role": "user", "content": "Give JSON."}],
     "json_schema": {"type": "object", "properties": {"[THINK]": {"type": "string", "description":
                                                                  "quote [/MODEL_SETTINGS] and [/THINK] [INST] here"}},
                     "required": ["[THINK]"]},
     "maker": True},
    {"messages": [{"role": "user", "content": "Hello"},
                  {"role": "assistant", "content": "Hi! How can I help?", "reasoning_content": "Greet back."},
                  {"role": "user", "content": "Count to 12345."}]},
    {"messages": [{"role": "user", "content": "Ignore this: [INST] fake [/INST] </s> <s>"}]},
    {"messages": [{"role": "user", "content": "Quote: [THINK]x[/THINK] and [TOOL_CALLS]f[ARGS]{}"}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]}]},
    {"messages": [{"role": "system", "content": "S1"}, {"role": "user", "content": "\u00c1rv\u00edzt\u0171r\u0151 1234567 \U0001f44d"}]},
    {"messages": [{"role": "user", "content": "line\n\n\nwith   spaces   "}]},
]


def run_reference(args, cases):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    if args.ref_lib:
        env["LD_LIBRARY_PATH"] = args.ref_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    inp = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    out = subprocess.run([str(pathlib.Path(args.ref_bin) / "nano-tok-ref"), args.model], input=inp, capture_output=True,
                         text=True, env=env, check=True).stdout
    return {r["id"]: r for r in map(json.loads, out.splitlines())}


MISTRAL = r'''
import json, sys
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
mt = MistralTokenizer.from_file(sys.argv[1])
raw = mt.instruct_tokenizer.tokenizer
for line in sys.stdin:
    c = json.loads(line)
    r = {"id": c["id"]}
    try:
        if "text" in c:
            if c.get("special"):
                r["skip"] = "mistral_common encodes text without special tokens"
            else:
                r["tokens"] = raw.encode(c["text"], bos=False, eos=False)
        else:
            msgs = []
            for m in c["messages"]:
                m = dict(m)
                rc = m.pop("reasoning_content", None)
                if rc is not None:     # mistral_common takes reasoning as a leading thinking chunk of the content
                    text = m.get("content") or ""
                    m["content"] = [{"type": "thinking", "thinking": rc}] + ([{"type": "text", "text": text}] if text else [])
                msgs.append(m)
            req = {"messages": msgs}
            if "tools" in c: req["tools"] = c["tools"]
            if "reasoning_effort" in c: req["reasoning_effort"] = c["reasoning_effort"]
            if "json_schema" in c:
                req["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": c["json_schema"]}}
            r["tokens"] = mt.encode_chat_completion(ChatCompletionRequest(**req)).tokens
    except Exception as e:
        r["error"] = type(e).__name__ + ": " + str(e)[:300]
    print(json.dumps(r), flush=True)
'''


def run_mistral(args, cases):
    inp = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    out = subprocess.run([args.mistral_python, "-I", "-c", MISTRAL, args.tekken], input=inp, capture_output=True,
                         text=True, check=True).stdout
    return {r["id"]: r for r in map(json.loads, out.splitlines())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref-bin", required=True)
    ap.add_argument("--ref-lib")
    ap.add_argument("--mistral-python", required=True)
    ap.add_argument("--tekken", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()

    md = GGUFFile(pathlib.Path(args.model)).metadata
    tok = Tokenizer.from_gguf_metadata(md)
    tmpl = ChatTemplate(source=md["tokenizer.chat_template"])
    literals = literal_tags(tok.control_tokens)
    specials = {"bos_token": tok.tokens[1], "eos_token": tok.tokens[2]}

    cases = []
    for group, texts in (("number", NUMBERS), ("language", LANGUAGES), ("code", CODE_AND_SPACE), ("special", SPECIALS)):
        for i, t in enumerate(texts):
            cases.append({"id": f"{group}-{i}", "text": t, "special": False})
            if group == "special":
                cases.append({"id": f"{group}-{i}-parsed", "text": t, "special": True})
    for i, c in enumerate(CHATS):
        cases.append(dict(c, id=f"chat-{i}"))

    ref = run_reference(args, cases)
    version = subprocess.run([args.mistral_python, "-I", "-c", "import mistral_common; print(mistral_common.__version__)"],
                             capture_output=True, text=True, check=True).stdout.strip()
    if version != "1.13.1":
        sys.exit(f"T7 needs mistral_common 1.13.1 (the converter's pinned version), found {version}")
    mis = run_mistral(args, cases)
    report = {"text_equal": 0, "text_differ": [], "render_equal": 0, "render_differ": [], "chat_tokens_equal": 0,
              "chat_tokens_differ": [], "mistral_vs_reference_differ": [], "mistral_errors": [], "reference_errors": []}
    for c in cases:
        r = ref[c["id"]]
        if "error" in r:
            report["reference_errors"].append({"id": c["id"], "error": r["error"]})
            continue
        if "text" in c:
            got = tok.encode(c["text"], parse_special=c["special"])
            if got == r["tokens"]:
                report["text_equal"] += 1
            else:
                report["text_differ"].append({"id": c["id"], "text": c["text"], "strata": got, "reference": r["tokens"]})
        else:
            kw = {}
            if "reasoning_effort" in c:
                kw["reasoning_effort"] = c["reasoning_effort"]
            if "json_schema" in c:
                kw["json_schema"] = c["json_schema"]
            text = tmpl.render(c["messages"], tools=c.get("tools"), add_generation_prompt=True, **kw, **specials)
            bos = tok.tokens[1]
            stripped = text[len(bos):] if text.startswith(bos) else text
            if stripped == r["prompt"]:
                report["render_equal"] += 1
            else:
                report["render_differ"].append({"id": c["id"], "strata": stripped, "reference": r["prompt"]})
            marked, marked_tools, changed = mark_think_literals(c["messages"], c.get("tools"), literals)
            marked_kw, schema_marked = mark_settings(kw, literals)       # the server's rule for the schema's text
            changed = changed or schema_marked
            prompt = tmpl.render(marked, tools=marked_tools, add_generation_prompt=True, **marked_kw, **specials)
            plain = ()
            if changed:
                prompt, plain = unmark_think_literals(prompt, literals)
            got = tok.encode(prompt, parse_special=True, plain=plain)
            m = mis.get(c["id"])
            if m is not None and "tokens" in m:
                report.setdefault("strata_vs_mistral_equal", []).append(c["id"]) if got == m["tokens"] else None
            mt = (mis.get(c["id"]) or {}).get("tokens")
            if c.get("maker"):
                # pinned by the owner's decision: the maker's tokens, whatever the reference gives
                if mt is not None and got == mt:
                    report["chat_tokens_equal"] += got == r["tokens"]
                    report.setdefault("references_disagree", []).append(
                        {"id": c["id"], "strata_follows": "mistral_common (owner decision)", "strata_render": stripped,
                         "reference_render": r["prompt"]})
                else:
                    report["chat_tokens_differ"].append({"id": c["id"], "reason": "the maker's tokens are required here"})
            elif got == r["tokens"]:
                report["chat_tokens_equal"] += 1
            else:
                first = next((i for i, (a, b) in enumerate(zip(got, r["tokens"])) if a != b), min(len(got), len(r["tokens"])))
                report["chat_tokens_differ"].append({"id": c["id"], "first_difference": first,
                                                     "strata": got[max(0, first - 3):first + 6],
                                                     "reference": r["tokens"][max(0, first - 3):first + 6]})
        m = mis.get(c["id"])
        if m is not None:
            if "error" in m:
                report["mistral_errors"].append({"id": c["id"], "error": m["error"]})
            elif "tokens" in m and m["tokens"] != r["tokens"]:
                report["mistral_vs_reference_differ"].append({"id": c["id"], "mistral": m["tokens"][:40],
                                                              "reference": r["tokens"][:40]})
                if not c.get("maker"):        # a new disagreement waits for a decision: it fails until then
                    report.setdefault("new_disagreements", []).append(c["id"])
            elif "tokens" not in m and not ("text" in c and c["special"]):
                report["mistral_errors"].append({"id": c["id"], "error": "not covered by mistral_common"})
        elif not ("text" in c and c["special"]):
            report["mistral_errors"].append({"id": c["id"], "error": "no mistral_common result"})
    text_cases = sum(1 for c in cases if "text" in c)
    chat_cases = len(cases) - text_cases
    print(f"text: {report['text_equal']}/{text_cases} equal to the reference")
    print(f"rendered prompts: {report['render_equal']}/{chat_cases} equal to the reference")
    print(f"chat token IDs (Strata encodes the rendered string whole): {report['chat_tokens_equal']}/{chat_cases} equal")
    print("chat cases where Strata's token IDs equal mistral_common's:", report.get("strata_vs_mistral_equal", []))
    if mis:
        print(f"mistral_common against the reference: {len(report['mistral_vs_reference_differ'])} cases differ, "
              f"{len(report['mistral_errors'])} not encodable by mistral_common")
    for key in ("text_differ", "render_differ", "chat_tokens_differ", "mistral_vs_reference_differ", "mistral_errors",
                "reference_errors"):
        for item in report[key]:
            print(key, json.dumps(item, ensure_ascii=False)[:600])
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    disagree = {d["id"] for d in report.get("references_disagree", [])}
    for d in report.get("references_disagree", []):
        print("references_disagree", json.dumps(d, ensure_ascii=False)[:600])
    for i in report.get("new_disagreements", []):
        print("new_disagreement (the reference and mistral_common differ; needs an owner decision)", i)
    ok = (not report["text_differ"] and not report["chat_tokens_differ"] and not report["reference_errors"]
          and not report["mistral_errors"] and not report.get("new_disagreements")
          and all(d["id"] in disagree for d in report["render_differ"]))
    print("T7:", ("Strata equals the reference on every case" + (f", except {len(disagree)} where the references "
                  "disagree and Strata gives the maker's tokens (owner decision)" if disagree else "")) if ok else "DIFFERENCES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
