"""A system or developer message after the first turn. Where the model's template takes a system message only first, the
server sends a later one as a user turn in its place, and the prompt before it is unchanged; where the template takes a
system turn anywhere (the models Emerald serves), it stays one."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.responses import input_messages  # noqa: E402
from serve.frontend import ChatTemplate, TemplateRequestError, anthropic_to_messages, openai_to_messages  # noqa: E402
from serve.models.mistral5 import Mistral5  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.models.museglimmer import MuseGlimmer  # noqa: E402
from serve.models.qwen import Qwen  # noqa: E402
from serve.router import Router  # noqa: E402
from serve.tests.test_schema_shown import service  # noqa: E402

TEMPLATE = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
MUSE = Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja"
HISTORY = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"},
           {"role": "assistant", "content": "4"}]
LATE = {"role": "developer", "content": "Start every answer with OK."}


class LateSystem(unittest.TestCase):
    def test_the_template_refuses_a_late_system_message(self):
        with self.assertRaises(TemplateRequestError):
            TEMPLATE.render(HISTORY + [{"role": "system", "content": "x"}, {"role": "user", "content": "3+3?"}])

    def test_chat_sends_it_as_a_user_turn_in_place(self):
        messages, tools, kw = openai_to_messages({"messages": HISTORY + [LATE, {"role": "user", "content": "3+3?"}]})
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user", "user"])
        self.assertEqual(messages[3]["content"], LATE["content"])
        before = TEMPLATE.render(openai_to_messages({"messages": HISTORY})[0], add_generation_prompt=False)
        prompt = TEMPLATE.render(messages, tools, **kw)
        self.assertTrue(prompt.startswith(before))
        self.assertIn("<|im_start|>user\nStart every answer with OK.<|im_end|>\n<|im_start|>user\n3+3?", prompt)

    def test_responses_sends_it_as_a_user_turn_in_place(self):
        msgs = input_messages({"instructions": "Be brief.", "input": [
            {"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}, LATE,
            {"role": "user", "content": "3+3?"}]})
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user", "user"])
        self.assertEqual(msgs[3]["content"], LATE["content"])


class SystemTurnAnywhere(unittest.TestCase):
    """Muse Glimmer's template writes a system turn wherever the conversation holds one, so a later one keeps its role."""
    LATER = "<|eot|><|start|>system<|message|>Start every answer with OK.<|eot|><|start|>user<|message|>3+3?<|eot|>"

    def setUp(self):
        self.dialect = MuseGlimmer()
        self.template = self.dialect.template(MUSE.read_text(encoding="utf-8"))

    def prompt(self, messages):
        return self.template.render(messages, current_date="2026-01-02")

    def test_every_api_keeps_the_role(self):
        turns = [*HISTORY[1:], LATE, {"role": "user", "content": "3+3?"}]
        for messages in (openai_to_messages({"messages": [HISTORY[0], *turns]}, self.dialect.late_system)[0],
                         anthropic_to_messages({"system": "Be brief.", "messages": [dict(m, role="system") if m is LATE else m for m in turns]},
                                               late_system=self.dialect.late_system)[0],
                         input_messages({"instructions": "Be brief.", "input": turns}, self.dialect.late_system)):
            self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "system", "user"])
            self.assertIn(self.LATER, self.prompt(messages))

    def test_a_second_system_message_at_the_start_is_a_system_turn(self):
        messages = openai_to_messages({"messages": [HISTORY[0], LATE, HISTORY[1]]}, self.dialect.late_system)[0]
        self.assertIn("<|eot|><|start|>system<|message|>Start every answer with OK.<|eot|><|start|>user<|message|>What is 2+2?",
                      self.prompt(messages))

    def test_one_that_holds_a_picture_is_the_users(self):
        # the server refuses a picture in the system prompt, and took one in a later system message
        late = {"role": "system", "content": [{"type": "text", "text": "The screen now:"},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}
        messages = openai_to_messages({"messages": [*HISTORY, late]}, self.dialect.late_system)[0]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])


class SystemTurnWhereTheTemplateRefusesOne(unittest.TestCase):
    """Qwen3.8-27B: its template refuses a system message after the first. The server writes the turn in the model's own form
    in its place, and changes nothing else of the prompt."""
    SOURCES = (TEMPLATE.source, (Path(__file__).resolve().parent / "fixtures" / "qwen35_chat_template.jinja").read_text(encoding="utf-8"))
    TOOL = {"name": "f", "description": "d", "parameters": {}}
    CALL = {"role": "assistant", "content": "", "reasoning_content": "r1", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]}

    def test_a_conversation_without_a_later_one_is_the_templates_own(self):
        result = {"role": "tool", "content": "R"}
        for source in self.SOURCES:
            ours, own = Qwen().template(source), ChatTemplate(source)
            self.assertEqual(ours.source, source)
            for messages, tools in ((HISTORY + [{"role": "user", "content": "3+3?"}], None), ([HISTORY[1], self.CALL, result], [self.TOOL])):
                for kw in ({}, {"enable_thinking": False}, {"reasoning_effort": "low"}, {"preserve_thinking": False}):
                    wrapped = [{"type": "function", "function": t} for t in tools] if tools else None
                    self.assertEqual(ours.render(messages, tools=tools, **kw), own.render(messages, tools=wrapped, **kw))

    def test_one_after_a_tools_result_leaves_the_thinking_of_the_turn(self):
        # as a user message it was a new question, and the thinking of the calls before it was dropped
        messages = [HISTORY[1], self.CALL, {"role": "tool", "content": "R"}, {"role": "system", "content": " Now OK. "}]
        for source in self.SOURCES:
            prompt = Qwen().template(source).render(messages, tools=[self.TOOL], preserve_thinking=False)
            self.assertIn("r1", prompt)
            self.assertIn("\n</tool_response><|im_end|>\n<|im_start|>system\nNow OK.<|im_end|>\n<|im_start|>assistant\n", prompt)

    def test_where_it_cannot_be_one_it_is_the_users(self):
        late = {"role": "system", "content": "S2"}
        for source in self.SOURCES:                         # no user message: the template asks for one
            self.assertIn("<|im_start|>user\nS2<|im_end|>", Qwen().template(source).render([HISTORY[0], late]))
        silent = "{%- for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"      # a template that says nothing about it
        self.assertEqual(Qwen().template(silent).render([HISTORY[0], HISTORY[1], late]), "system:Be brief.;user:What is 2+2?;user:S2;")


class SystemPromptAnywhere(unittest.TestCase):
    """Mistral 5's instruct tokenizer writes a system prompt wherever the conversation holds one, so a later one keeps its
    role. Left a user message, it was one turn with the user's own message beside it."""
    HEAD = "<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT]"
    SETTINGS = '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]'
    S1, S2 = {"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}

    def setUp(self):
        self.dialect = Mistral5()

    def prompt(self, *messages):
        messages, tools, kw = openai_to_messages({"messages": list(messages)}, self.dialect.late_system)
        return self.dialect.template("").render(messages, tools, **kw)

    def test_where_the_instruct_tokenizer_takes_one(self):
        # each prompt is mistral_common 1.13.1's for the same messages
        user = lambda text: {"role": "user", "content": text}
        later = "[SYSTEM_PROMPT]S2[/SYSTEM_PROMPT]"
        self.assertEqual(self.prompt(self.S1, self.S2, user("hi")), self.HEAD + later + self.SETTINGS + "[INST]hi[/INST]")
        self.assertEqual(self.prompt(self.S1, user("u1"), self.S2, user("u2")),
                         self.HEAD + self.SETTINGS + "[INST]u1[/INST]" + later + "[INST]u2[/INST]")
        self.assertEqual(self.prompt(self.S1, user("q"), self.S2), self.HEAD + self.SETTINGS + "[INST]q[/INST]" + later)

    def test_without_a_user_message_the_later_one_is_the_turn(self):
        # the tools and the settings are written ahead of the first user turn, so there has to be one
        tools = [{"name": "f", "description": "d", "parameters": {}}]
        prompt = self.dialect.template("").render([self.S1, self.S2], tools, reasoning_effort="low")
        self.assertIn("[AVAILABLE_TOOLS]", prompt)
        self.assertTrue(prompt.endswith('[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]S2[/INST]'), prompt)

    def test_after_a_reply_or_a_result(self):
        # the instruct tokenizer refuses a system message here; the server takes it, and it is not the user's
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
        call = {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
        turns = [self.S1, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"},
                 {"role": "developer", "content": "S2"}, {"role": "user", "content": "q"}]
        self.assertTrue(self.prompt(*turns).endswith("[INST]hi[/INST]yo</s>[SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][INST]q[/INST]"))
        turns = [self.S1, {"role": "user", "content": "hi"}, call, {"role": "tool", "tool_call_id": "a", "content": "R"}, self.S2]
        messages = openai_to_messages({"messages": turns, "tools": tools}, self.dialect.late_system)[0]
        self.assertTrue(self.dialect.template("").render(messages, [t["function"] for t in tools]).endswith(
            "[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]R[/TOOL_RESULTS][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT]"))

    def test_the_other_apis_keep_the_role_too(self):
        turns = [{"role": "user", "content": "u1"}, self.S2, {"role": "user", "content": "u2"}]
        for messages in (anthropic_to_messages({"system": "S1", "messages": turns}, late_system=self.dialect.late_system)[0],
                         input_messages({"instructions": "S1", "input": turns}, self.dialect.late_system)):
            self.assertEqual([m["role"] for m in messages], ["system", "user", "system", "user"])


class EveryModelAndRoute(unittest.TestCase):
    """The prompt the engine is sent, for each model Emerald serves and through every chat API: the later instruction stands
    between the reply before it and the question after it as a system turn, and what comes before it is as without it."""
    OK, Q = "Start every answer with OK.", "3+3?"
    TURN = {"museglimmer": "<|start|>system<|message|>" + OK + "<|eot|><|start|>user<|message|>" + Q + "<|eot|>",
            "qwen4": "<|im_start|>system\n" + OK + "<|im_end|>\n<|im_start|>user\n" + Q + "<|im_end|>",
            "nemotronh": "<|im_start|>system\n" + OK + "<|im_end|>\n<|im_start|>user\n" + Q + "<|im_end|>",
            "qwen35": "<|im_start|>system\n" + OK + "<|im_end|>\n<|im_start|>user\n" + Q + "<|im_end|>",
            "mistral5": "[SYSTEM_PROMPT]" + OK + "[/SYSTEM_PROMPT][INST]" + Q + "[/INST]"}
    USERS = {"museglimmer": "<|start|>user<|message|>", "qwen4": "<|im_start|>user\n", "nemotronh": "<|im_start|>user\n",
             "qwen35": "<|im_start|>user\n", "mistral5": "[INST]"}

    @contextlib.contextmanager
    def serving(self, name):
        svc = service(name)
        with contextlib.redirect_stdout(io.StringIO()):
            httpd = serve(Router([svc]), port=0)

            def post(path, **body):
                q = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}", json.dumps({"model": "M", **body}).encode(),
                                           {"Content-Type": "application/json"})
                with urllib.request.urlopen(q, timeout=60) as r:
                    return json.loads(r.read())
            try:
                yield svc, post
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_the_later_instruction_is_a_system_turn_in_its_place(self):
        ask = {"role": "user", "content": self.Q}
        for name, turn in self.TURN.items():
            with self.serving(name) as (svc, post):
                for role in ("system", "developer"):
                    for content in (self.OK, [{"type": "text", "text": self.OK}]):
                        late = {"role": role, "content": content}
                        for path, body in (("/v1/chat/completions", dict(messages=[*HISTORY, late, ask], max_tokens=4)),
                                           ("/v1/messages", dict(system="Be brief.", messages=[*HISTORY[1:], late, ask], max_tokens=4)),
                                           ("/v1/responses", dict(instructions="Be brief.", input=[*HISTORY[1:], late, ask], max_output_tokens=4))):
                            with self.subTest(model=name, path=path, role=role, parts=isinstance(content, list)):
                                post(path, **body)
                                prompt = svc.tok.decode(svc.engine.sent)
                                self.assertIn(turn, prompt)
                                self.assertEqual(prompt.count(self.USERS[name]), 2)
                prompt = post("/apply-template", messages=[*HISTORY, LATE, ask])["prompt"]
                self.assertIn(turn, prompt)
                before = prompt[:prompt.index(turn)]                       # what the prompt cache holds stays as it was
                self.assertTrue(post("/apply-template", messages=[*HISTORY, ask])["prompt"].startswith(before))

    def test_one_after_the_question_ends_the_prompt(self):
        # where Anthropic's API wants it: after the user's message (or a tool's results), before the reply
        for name, turn in self.TURN.items():
            mine = turn[:turn.index(self.OK)] + self.OK
            with self.serving(name) as (svc, post):
                post("/v1/messages", system="Be brief.", max_tokens=4,
                     messages=[{"role": "user", "content": self.Q}, {"role": "system", "content": self.OK}])
                prompt = svc.tok.decode(svc.engine.sent)
                self.assertIn(mine, prompt)
                self.assertLess(prompt.index(self.Q), prompt.index(mine))


class AnthropicShapes(unittest.TestCase):
    """The Messages API's own forms of a system message among the messages."""
    USER, REPLY = {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}

    def roles(self, *messages):
        out = anthropic_to_messages({"system": "S", "messages": list(messages)}, late_system=True)[0]
        return [(m["role"], m["content"]) for m in out[1:]]

    def test_one_for_a_single_turn_is_gone_at_the_next_user_message(self):
        once = {"role": "system", "content": "Now short.", "clear_at": "next_user_message"}
        self.assertEqual(self.roles(self.USER, once), [("user", "u1"), ("system", "Now short.")])
        self.assertEqual(self.roles(self.USER, once, self.REPLY), [("user", "u1"), ("system", "Now short."), ("assistant", "a1")])
        self.assertEqual(self.roles(self.USER, once, self.REPLY, self.USER), [("user", "u1"), ("assistant", "a1"), ("user", "u1")])
        result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "R"}]}
        self.assertEqual(self.roles(self.USER, once, self.REPLY, result, once),
                         [("user", "u1"), ("assistant", "a1"), ("tool", "R"), ("system", "Now short.")])
        always = dict(once, clear_at="never")
        self.assertEqual(self.roles(self.USER, always, self.REPLY, self.USER)[1], ("system", "Now short."))

    def test_one_without_text_is_no_turn(self):
        for empty in ("", [], None):
            effort = {"role": "system", "content": empty, "output_config": {"effort": "low"}}
            self.assertEqual(self.roles(self.USER, effort), [("user", "u1")])


if __name__ == "__main__":
    unittest.main()
