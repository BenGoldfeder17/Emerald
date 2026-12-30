"use strict";
/* The chat as a Markdown file (chat-save.js): what goes in, and that every message stays between its own headings. */
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const web = f => fs.readFileSync(path.join(__dirname, "../web", f), "utf8");
const words = (() => { const c = { window: {} }; vm.runInNewContext(web("i18n-en.js"), c); return c.window.BASALT_LOCALES.en.strings; })();
const ctx = { console };
for (const f of ["marked.js", "chat.js", "chat-save.js"]) vm.runInNewContext(web(f), ctx);
const { chatMarkdown, chatFileName, marked } = vm.runInNewContext("({ chatMarkdown, chatFileName, marked })", ctx);
const t = k => { assert.ok(words[k], k); return words[k]; };
const saved = (msgs, opts = {}) => chatMarkdown(msgs, { t, tool: (c, res) => `${c.function.name}: ${c.function.arguments} -> ${res.content.length}`, version: "0.11.0", date: "28 December 2026", ...opts });
const TICK = "```";

/* ---- the whole file: a question, thinking, a tool round, code ---- */
const code = `Here:\n\n${TICK}py\nx = 1  \n\n\tif x:\n${TICK}\n\nand one that holds backticks:\n\n${TICK}${TICK[0]}md\n${TICK}sh\nls\n${TICK}\n${TICK}${TICK[0]}`;
const call = (id, name, args) => ({ id, type: "function", function: { name, arguments: args } });
const chat = () => [
  { role: "user", content: "How?\n\nTwo lines" },
  { role: "assistant", content: code, reasoning: "first\n\nsecond", model: "Muse", stats: { tokens: 1 } },
  { role: "user", content: "And now?" },
  { role: "assistant", content: "I look.", reasoning: "plan", model: "Muse", tool_calls: [call("a", "search_docs", "kv"), call("b", "read_doc", "running.md\n`x`")] },
  { role: "tool", tool_call_id: "a", content: "SECRET RESULT" }, { role: "tool", tool_call_id: "b", content: "page" },
  { role: "assistant", content: "<think>more</think>\n\nDone.", model: "Muse", cut: true }];
assert.equal(saved(chat()), `# Chat

Emerald (Basalt 0.11.0) · \`Muse\` · 28 December 2026

## User

How?

Two lines

## Assistant

${code}

## User

And now?

## Assistant

I look.

\`search_docs: kv -> 13\`

\`\`read_doc: running.md \`x\` -> 4\`\`

Done.

*${words["chat.cut"]}*
`);

/* ---- thinking goes in where its row can be seen open ---- */
{
  const m = chat();
  m[1].open = true;
  assert.ok(saved(m).includes("## Assistant\n\n> **Thinking**\n>\n> first\n>\n> second\n\nHere:"), saved(m));
  m[3].open = m[6].open = true;
  assert.ok(!/> plan|> more/.test(saved(m)), "a row inside a Worked block that is shut is not seen");
  m[3].wopen = true;
  assert.ok(/> plan\n\nI look\./.test(saved(m)) && /> more\n\nDone\./.test(saved(m)));
}

/* ---- the models: each reply names its own once there are two; none is made up ---- */
{
  const m = [{ role: "user", content: "a" }, { role: "assistant", content: "b", model: "One" }, { role: "user", content: "c" }, { role: "assistant", content: "d", model: "Two" }];
  assert.ok(saved(m).includes("`One` · `Two`") && saved(m).includes("## Assistant (`One`)\n\nb") && saved(m).includes("## Assistant (`Two`)\n\nd"));
  assert.ok(saved([{ role: "user", content: "a" }, { role: "assistant", content: "b" }], { version: "" }).startsWith("# Chat\n\n28 December 2026\n\n## User"));
}

/* ---- a turn that failed or was stopped says so ---- */
{
  const s = saved([{ role: "user", content: "a" }, { role: "assistant", content: "", error: "Request failed:\n too *long*", failed: true }, { role: "user", content: "b" }, { role: "assistant", content: "half", stopped: true }]);
  assert.ok(s.includes("## User\n\na\n\n## Assistant\n\n`Request failed: too *long*`\n\n## User\n\nb\n\n## Assistant\n\nhalf\n\n*Stopped*\n"), s);
}

/* ---- whatever a message leaves open, the next heading is still a heading, and nothing is lost ---- */
const headings = s => new marked.Lexer({ gfm: true }).lex(s).filter(x => x.type === "heading" && /^## (User|Assistant)$/.test(x.raw.trim())).length;
const deep = ">".repeat(20000) + " x";
for (const text of [`a\n${TICK}py\nx = 1`, `~~~~\nx\n~~~`, ` ${TICK}\n  x\n${TICK.slice(1)}`, `- a\n  ${TICK}\n  x`, `1. a\n   ${TICK}\n   x`, `> ${TICK}\n> x`, "<!-- hi", "<script>\nlet a", "<pre>\nx", "<style>x", "<textarea>",
  "<?php\necho", "<![CDATA[ x", "<!DOCTYPE html", "- a\n<!-- x", "<div>\nx", "    indented", "| a |\n|---|\n| 1 |", "a\n-", `${TICK}\nwhole\n${TICK}`, "\\", deep]) {
  const s = saved([{ role: "user", content: text }, { role: "assistant", content: text }, { role: "user", content: "end" }]);
  assert.ok(text === deep || headings(s) === 3, `${headings(s)} headings:\n${s}`);
  assert.equal(s.split(`\n${text}\n`).length - 1, 2, `as it was written: ${s.slice(0, 300)}`);
}
assert.ok(saved([{ role: "assistant", content: `${TICK}\nx` }]).endsWith(`${TICK}\nx\n${TICK}\n`), "an open block is closed");
assert.ok(saved([{ role: "assistant", content: `${TICK}\r\nx\r\ny` }]).endsWith(`${TICK}\nx\ny\n${TICK}\n`));

/* ---- a long chat takes no time to speak of ---- */
{
  const t0 = performance.now(), n = 40;
  saved(Array.from({ length: n }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: "x".repeat(1e5) + "\n\n" + code.repeat(20) })));
  saved([{ role: "user", content: "ab_".repeat(33000) + " ".repeat(2e5) + "x" }]);
  assert.ok(performance.now() - t0 < 3000, `${Math.round(performance.now() - t0)} ms`);
}

/* ---- the name of the file: the time and nothing of the chat ---- */
assert.equal(chatFileName(new Date(2026, 11, 8, 9, 5, 3)), "emerald-chat-2026-12-08-0905.md");
console.log("ok");
