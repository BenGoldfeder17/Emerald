// Every page of the site loads this: the phone's menu, copy buttons and the line at the foot that measures the page.
// Without it the pages keep all their words, links and figures.

// The menu of the phone closes when a link in it is used, with Escape, and with a tap beside it.
const menu = document.querySelector(".menu");
menu?.addEventListener("click", (e) => { if (e.target.closest("a")) menu.open = false; });
menu?.addEventListener("keydown", (e) => { if (e.key === "Escape") { menu.open = false; menu.querySelector("summary").focus(); } });
document.addEventListener("click", (e) => { if (menu?.open && !menu.contains(e.target)) menu.open = false; });

/** A button that copies `text()` and says so for two seconds. `what` is for screen readers. */
function copyButton(label, what, text) {
  const button = document.createElement("button");
  button.type = "button"; button.className = "copy";
  const reset = () => button.replaceChildren(label, Object.assign(document.createElement("span"), { textContent: what, className: "vh" }));
  reset();
  button.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(text()); button.textContent = "Copied"; }
    catch { button.textContent = "Select it and copy it by hand"; }
    setTimeout(reset, 2000);
  });
  return button;
}
// <p data-copy-link="address"> gets one at its end.
for (const p of document.querySelectorAll("[data-copy-link]")) p.append(" ", copyButton("Copy the link", "", () => p.dataset.copyLink));

// <figure class="screen" data-copy="curl example"> gets a button that copies its code.
for (const block of document.querySelectorAll("[data-copy]")) {
  block.querySelector("figcaption").append(copyButton("Copy", ` the ${block.dataset.copy}`, () => block.querySelector("pre").textContent));
}

// A page about measurements measures itself. The figures are the browser's own list of what it loaded for this page.
const self = document.querySelector("[data-self]");
function measure() {
  const page = performance.getEntriesByType("navigation")[0];
  if (!self || !page?.loadEventEnd) return;
  // A file can be in the list twice, as the mark is (in the header and on the tab): each address counts once.
  const files = [...new Map(performance.getEntriesByType("resource").filter((f) => /^https?:/.test(f.name)).map((f) => [f.name, f])).values()];
  const size = page.encodedBodySize + files.reduce((sum, f) => sum + f.encodedBodySize, 0);
  const others = files.filter((f) => new URL(f.name).origin !== location.origin).length;
  if (!size) return;
  const b = (text) => Object.assign(document.createElement("b"), { textContent: text });
  self.replaceChildren("This page, measured in your browser just now: ", b(`${Math.round(size / 1000)} kB`), " in ", b(`${files.length + 1} files`), ", ",
    b(others ? String(others) : "none"), " of them from other hosts, loaded in ", b(`${(page.loadEventEnd / 1000).toFixed(2)} s`), ".");
  self.hidden = false;
}
// A moment after the load event, so that files a script asked for are in the list.
if (document.readyState === "complete") setTimeout(measure, 800); else addEventListener("load", () => setTimeout(measure, 800));
