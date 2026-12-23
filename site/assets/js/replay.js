// The speed replay: two streams of text, each at the rate that was measured. Nothing here runs a model.
//
// The rates are read from the table of the home page (data-model on a row, data-rate on a cell), so a new measurement is entered there once.
// How a rate is kept: nothing is added up from frame to frame. Every frame asks the clock how long the stream has run and shows
// floor(seconds x rate) tokens, so a slow frame or a hidden tab cannot make a stream late or early.
// The recordings have no token borders: a token is an equal share of the text (its characters divided by Qwen4's token count for it).

// Emerald 1.0.0 returned the edited files at 345 to 357 tok/s (Qwen4, 22 December 2026). The replay takes the better end.
const OLD = { python: 357, cpp: 357 };
const NOTES = {
  old: "Emerald 1.0.0 returned these files at 345 to 357 tok/s. The replay takes 357.",
  cascade3: "In the test, Cascade-3 did not return the edited files exactly. The text here is the correct file.",
};
const PER_BLOCK = 10;                                          // tokens a block

const count = (n) => n.toLocaleString("en-US");
const less = matchMedia("(prefers-reduced-motion: reduce)"), narrow = matchMedia("(max-width: 639px)");

/** Splits code into pieces with a class each, for colors. Good enough for the three texts; not a parser. */
function pieces(text, changed, task) {
  const words = task === "cpp"
    ? "namespace|return|if|else|for|while|const|constexpr|void|bool|int|size_t|int32_t|uint32_t|uint64_t|auto|static|true|false|this|nullptr|std"
    : "def|class|return|if|elif|else|for|while|in|not|is|and|or|import|from|as|try|except|raise|with|None|True|False";
  const remark = task === "cpp" ? "\\/\\/[^\\n]*|#\\w+" : "#[^\\n]*";
  const rule = new RegExp(`("""[\\s\\S]*?"""|[rf]?"(?:\\\\.|[^"\\\\\\n])*"|[rf]?'(?:\\\\.|[^'\\\\\\n])*')|(${remark})|\\b(${words})\\b`, "g");
  const list = []; let line = 1, at = 0;
  const add = (s, kind) => {
    // A piece never crosses a line end, so that a changed line can be marked whole.
    for (const part of s.split(/(?<=\n)/)) {
      if (part) list.push({ text: part, kind: [kind, changed.includes(line) && part !== "\n" ? "changed" : ""].join(" ").trim() });
      if (part.endsWith("\n")) line++;
    }
  };
  for (const m of text.matchAll(rule)) {
    add(text.slice(at, m.index), "");
    add(m[0], m[1] ? "str" : m[2] ? "rem" : "key");
    at = m.index + m[0].length;
  }
  add(text.slice(at), "");
  return list;
}

class Lane {
  constructor(root) {
    for (const part of ["model", "task", "rate", "tokens", "total", "time", "blocks", "text", "note"]) this[part] = root.querySelector(`[data-${part}]`);
  }
  /** Reads the two lists and shows the finished answer: that is the state at rest. */
  load(rates, texts) {
    const old = this.model.value === "old";
    // 1.0.0 is here for the edited files only.
    const code = this.task.querySelector("[value=code]");
    code.disabled = old;
    if (old && this.task.value === "code") this.task.value = "cpp";
    const task = this.task.value, t = texts[task];
    this.perSecond = rates[this.model.value][task]; this.all = t.tokens; this.list = t.pieces; this.length = t.text.length;
    this.rate.textContent = this.perSecond; this.total.textContent = count(this.all);
    this.note.textContent = (task !== "code" && NOTES[this.model.value]) || ""; this.note.hidden = !this.note.textContent;
    this.blocks.replaceChildren(...Array.from({ length: Math.ceil(this.all / PER_BLOCK) }, () => document.createElement("i")));
    for (const n of t.edits) this.blocks.children[n].classList.add("edit");
    this.clear(); this.show(this.all);
    this.text.parentElement.scrollTop = 0;
  }
  clear() {
    this.text.textContent = ""; this.piece = this.inPiece = this.written = this.lit = this.elapsed = 0; this.node = null; this.done = false;
    for (const b of this.blocks.children) b.classList.remove("on");
  }
  /** Shows the first `n` tokens. Only what is new is touched. */
  show(n) {
    const until = Math.round(this.length * n / this.all);
    while (this.written < until) {
      const { text, kind } = this.list[this.piece];
      if (!this.node) {
        this.node = document.createTextNode("");
        if (kind) { const s = document.createElement("span"); s.className = kind; s.append(this.node); this.text.append(s); } else this.text.append(this.node);
      }
      const take = Math.min(until - this.written, text.length - this.inPiece);
      this.node.appendData(text.slice(this.inPiece, this.inPiece + take));
      this.written += take; this.inPiece += take;
      if (this.inPiece === text.length) { this.piece++; this.inPiece = 0; this.node = null; }
    }
    this.shown = n; this.done = n === this.all;
    for (const lit = this.done ? this.blocks.children.length : Math.floor(n / PER_BLOCK); this.lit < lit; this.lit++) this.blocks.children[this.lit].classList.add("on");
    const pane = this.text.parentElement;
    pane.scrollTop = pane.scrollHeight;
    this.tokens.textContent = count(n);
    this.time.textContent = (this.done ? this.all / this.perSecond : this.elapsed).toFixed(2);
  }
  /** `elapsed` seconds after the start a stream has written rate x elapsed whole tokens. */
  tick(elapsed) { if (!this.done) { this.elapsed = elapsed; this.show(Math.min(this.all, Math.floor(elapsed * this.perSecond))); } }
}

/** Makes the replay work and returns play([model, task, model, task]). */
export async function mountReplay(root) {
  const texts = await (await fetch(new URL("../replay-texts.json", import.meta.url))).json();
  for (const task of ["code", "python", "cpp"]) {
    const t = texts[task], lines = t.text.split("\n");
    t.pieces = pieces(t.text, t.changed, task);
    // The blocks in which the edited lines lie.
    t.edits = t.changed.map((line) => Math.floor(lines.slice(0, line - 1).join("\n").length / t.text.length * t.tokens / PER_BLOCK));
  }
  const rates = { old: OLD };
  for (const row of document.querySelectorAll("[data-model]")) if (row.matches("tr")) {
    rates[row.dataset.model] = Object.fromEntries([...row.querySelectorAll("[data-rate]")].map((c) => [c.dataset.rate, Number(c.textContent)]));
  }

  const lanes = [...root.querySelectorAll("[data-lane]")].map((el) => new Lane(el));
  const button = root.querySelector("[data-play]"), label = button.querySelector("span"), status = root.querySelector("[data-status]");
  let frame = 0, timer = 0, start = 0, painted = 0;                // at most one of frame and timer is set

  const result = () => {
    const [a, b] = lanes.map((l) => `${count(l.all)} tokens in ${(l.all / l.perSecond).toFixed(2)} s`);
    return `First stream: ${a}. Second: ${b}.`;
  };
  const halt = (words) => { cancelAnimationFrame(frame); clearTimeout(timer); frame = timer = 0; button.classList.remove("is-running"); label.textContent = words; };
  const rest = () => { halt("Start both"); lanes.forEach((l) => l.load(rates, texts)); status.textContent = result(); };
  const stop = () => {
    if (timer) { halt("Start both"); return; }                 // it had not begun
    if (!frame) return;
    halt("Start again");
    status.textContent = `Stopped. First stream: ${count(lanes[0].shown)} tokens. Second: ${count(lanes[1].shown)}.`;
  };
  const step = (now) => {
    // Without motion the figures stay true, but the text moves twice a second instead of with every frame.
    if (!less.matches || now - painted >= 500) {
      painted = now;
      const elapsed = Math.max(0, now - start) / 1000;
      lanes.forEach((l) => l.tick(elapsed));
    }
    if (lanes.some((l) => !l.done)) { frame = requestAnimationFrame(step); return; }
    halt("Start again");
    status.textContent = result();
  };
  const run = () => {
    halt("Stop");
    lanes.forEach((l) => { l.clear(); l.show(0); });
    status.textContent = "Running. The button or the Escape key stops it.";
    button.classList.add("is-running");
    start = painted = performance.now(); frame = requestAnimationFrame(step);
  };

  // Starts when the page has arrived at the replay.
  const soon = () => { halt("Stop"); button.classList.add("is-running"); timer = setTimeout(run, 500); };

  button.addEventListener("click", () => {
    if (frame || timer) return stop();
    if (!narrow.matches) return run();
    // On a phone both streams fit on the screen only when the replay begins under the header.
    root.scrollIntoView({ behavior: less.matches ? "instant" : "smooth" }); soon();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") stop(); });
  root.addEventListener("change", rest);
  rest();                                                      // also puts right what a browser restored into the lists after a reload
  return ([a, at, b, bt]) => {
    lanes[0].model.value = a; lanes[0].task.value = at; lanes[1].model.value = b; lanes[1].task.value = bt;
    rest(); soon();
  };
}
