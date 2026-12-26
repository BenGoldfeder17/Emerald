"""An earlier turn's thinking is read from a message's "reasoning_content" or "reasoning". No engine, no pack."""
from __future__ import annotations

import unittest

from serve.frontend import openai_to_messages
from serve.tests.test_odd_input import CHAT, MODELS, Server


def replayed(**fields) -> dict:
    messages, _, _ = openai_to_messages(chat(**fields))
    return messages[1]


def chat(**fields) -> dict:
    return {"model": "m", "messages": [
        {"role": "user", "content": "Pick a number."},
        {"role": "assistant", "content": "21", **fields},
        {"role": "user", "content": "Double it."}]}


class ReplayedReasoning(unittest.TestCase):
    def test_either_name_gives_the_same_message(self):
        want = replayed(reasoning_content="odd, small")
        self.assertEqual(want["reasoning_content"], "odd, small")
        self.assertEqual(replayed(reasoning="odd, small"), want)

    def test_reasoning_content_wins_over_reasoning(self):
        self.assertEqual(replayed(reasoning_content="a", reasoning="b")["reasoning_content"], "a")

    def test_null_reasoning_content_falls_to_reasoning(self):
        self.assertEqual(replayed(reasoning_content=None, reasoning="b")["reasoning_content"], "b")

    def test_no_thinking_adds_no_field(self):
        for fields in ({}, {"reasoning": None}, {"reasoning": ""}, {"reasoning_content": ""}):
            self.assertNotIn("reasoning_content", replayed(**fields), fields)

    def test_a_reasoning_content_that_is_no_text_is_refused(self):
        with self.assertRaisesRegex(ValueError, "^reasoning_content must be a string"):
            replayed(reasoning_content={"text": "odd"})

    def test_a_reasoning_that_is_no_text_is_left_out_as_before(self):
        # a client may keep another thing under this name: such a chat was answered before the name was read
        for value in ({"text": "odd"}, ["odd"], 3, True):
            self.assertNotIn("reasoning_content", replayed(reasoning=value), value)

    def test_every_model_reads_the_same_prompt(self):
        for name in MODELS:
            server, prompts = Server(self, name), []
            for fields in ({"reasoning_content": "odd, small"}, {"reasoning": "odd, small"}):
                status, reply = server.post(CHAT, {**chat(**fields), "chat_template_kwargs": {"preserve_reasoning": True}})
                self.assertEqual(status, 200, reply[:300])
                prompts.append(server.prompt)
            self.assertIn("odd, small", prompts[0], name)
            self.assertEqual(prompts[0], prompts[1], name)


if __name__ == "__main__":
    unittest.main()
