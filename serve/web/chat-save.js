"use strict";
/* The chat drawer's Save button (chat.js): the conversation as a Markdown file, made here in the page. The file says what the drawer
   shows: a message as it was written, thinking where its row is open, one line for each tool call, and why a reply stops. */

const chatTicks = s => (s.match(/`+/g) || []).reduce((n, x) => Math.max(n, x.length), 0);
// any text as one line of code, so that nothing in it is read as Markdown
function chatLine(s) {
  s = String(s).replace(/\s+/g, " ").trim();
  const f = "`".repeat(chatTicks(s) + 1), pad = /^`|`$/.test(s) ? " " : "";
  return s && f + pad + s + pad + f;
}
// a message that ends where it ends: a code block, comment or HTML tag it left open (a reply that was cut off) would take in every
// turn after it, so it is closed; one the reader gives up on (chatRender) goes into a code block whole
const CHAT_ENDS = ["-->", "</script>", "</style>", "</pre>", "</textarea>", "?>", "]]>", ">"];
const CHAT_LEAD = [[/^<!--/, "-->"], [/^<script\b/i, "</script>"], [/^<style\b/i, "</style>"], [/^<pre\b/i, "</pre>"], [/^<textarea\b/i, "</textarea>"], [/^<\?/, "?>"], [/^<!\[CDATA\[/, "]]>"], [/^</, ">"]];
function chatShut(src) {
  const text = String(src ?? "").replace(/\r\n?/g, "\n").replace(/^\s*\n/, "").trimEnd();
  // what a heading after the text would become a part of, or null
  const open = s => { const last = new marked.Lexer({ gfm: true }).blockTokens(`${s}\n\n# x\n`, []).at(-1); return last.type === "heading" ? null : last; };
  try {
    const last = open(text);
    if (!last) return text;
    const raw = last.raw || "";
    const fence = /^ {0,3}(`{3,}|~{3,})/.exec(raw);
    const trimmed = raw.trimStart();
    const hint = fence ? [fence[1]] : CHAT_LEAD.find(([re]) => re.test(trimmed))?.[1];
    const order = fence ? [fence[1]] : hint ? [hint, ...CHAT_ENDS.filter(e => e !== hint)] : CHAT_ENDS;
    for (const end of order) if (!open(`${raw}\n${end}`) && !open(`${text}\n${end}`)) return `${text}\n${end}`;
  } catch (_) { /* nested too deeply */ }
  const f = "`".repeat(Math.max(3, chatTicks(text) + 1));
  return `${f}\n${text}\n${f}`;
}
// `t`: the page's words; `tool(call, result)`: a call as the drawer names it; `version` (the engine's, which is Basalt's) and `date` as text
function chatMarkdown(msgs, { t, tool, version, date }) {
  const models = [...new Set(msgs.map(m => m.model).filter(Boolean))];
  const out = [`# ${t("chat.title")}`, [version && `Emerald (Basalt ${version})`, ...models.map(chatLine), date].filter(Boolean).join(" · ")];
  let first = null, folded = false;            // the turn's first reply, and whether its steps lie in a Worked block that is shut
  msgs.forEach((m, i) => {
    if (m.role === "user") { first = null; out.push(`## ${t("roles.user")}`, chatShut(m.content)); }
    if (m.role !== "assistant") return;
    if (!first) {
      first = m;
      const next = msgs.findIndex((x, j) => j > i && x.role === "user");
      folded = !m.wopen && msgs.slice(i, next < 0 ? undefined : next).some(x => (x.tool_calls || []).length);
      out.push(`## ${t("roles.assistant")}${models.length > 1 && m.model ? ` (${chatLine(m.model)})` : ""}`);
    }
    const { think, body } = chatSplit(m);
    if (think && m.open && !folded) out.push(`**${t("chat.thinking")}**\n\n${chatShut(think)}`.replace(/^(?=.)/gm, "> ").replace(/^$/gm, ">"));
    if (body) out.push(chatShut(body));
    for (const c of m.tool_calls || []) out.push(chatLine(tool(c, msgs.find((x, j) => j > i && x.role === "tool" && x.tool_call_id === c.id))));
    if (m.error) out.push(chatLine(m.error));
    else if (m.stopped || m.cut) out.push(`*${t(m.stopped ? "chat.stopped" : "chat.cut")}*`);
  });
  return `${out.filter(Boolean).join("\n\n")}\n`;
}
// the file's name: the local time, and nothing of the chat
function chatFileName(d) {
  const p = x => String(x).padStart(2, "0");
  return `emerald-chat-${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}.md`;
}
function chatDownload(name, text) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/markdown;charset=utf-8" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
