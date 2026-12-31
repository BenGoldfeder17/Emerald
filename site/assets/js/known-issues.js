// The filter of the known issues. It reads the items as tools/site_known_issues.py wrote them and keeps no list of its own:
// a new item finds its place by the words after "Affects". Without this file the page shows every item.

const MODELS = { "Qwen4": /\bQwen4\b/, "Muse": /\bMuse\b/, "Mistral 5": /\bMistral 5\b/, "Cascade-3": /\bCascade-3\b/ };
const EVERY_MODEL = /\b(all|every|any)\b[^,;.]{0,20}\bmodels?\b|^models with\b/i;
const IMAGE_ONLY = /\b(?:all|every|any)\b[^,;.]{0,20}\bmodels?\s+that\s+reads?\s+images\b|\bDeskDive\b/i;
const EXCEPT = /\b(except|but not|other than|but(?= (?:Qwen4|Muse|Mistral|Cascade)))\b[^;.]*/i;
const REST = "Everything else";

const list = document.querySelector("[data-list]"), pick = document.querySelector("[data-pick]");
const bar = document.querySelector(".tocbar"), rail = document.querySelector(".ki-rail"), showing = bar.querySelector("[data-showing]"), here = bar.querySelector("[data-here]");
const items = [...list.querySelectorAll(".ki")].map((el) => ({ el, topics: topicsOf(el) }));
const topics = [...Object.keys(MODELS), "Installer", "Laptop, network", "Agents, API", REST].filter((t) => items.some((i) => i.topics.has(t)));
const key = (topic) => topic.toLowerCase().replace(/[^a-z0-9]+/g, "-");

function topicsOf(el) {
  const affects = el.querySelector("dd").textContent, title = el.querySelector("h3").textContent, found = new Set();
  const without = affects.match(EXCEPT)?.[0] ?? "", rest = affects.replace(without, ""), every = EVERY_MODEL.test(rest), visionOnly = IMAGE_ONLY.test(rest);
  for (const [name, word] of Object.entries(MODELS)) if (word.test(rest) || (every && !word.test(without) && !(visionOnly && name === "Cascade-3"))) found.add(name);
  const named = Object.values(MODELS).some((word) => word.test(rest));
  // The title counts here as well: "Installing can fail behind a proxy" affects "company networks".
  if (/\b(un)?install(er|ing)\b/i.test(`${title} ${rest}`)) found.add("Installer");
  if (!named && /\b(laptops?|computers?|company|networks?|driver|folder|page file)\b/i.test(rest)) found.add("Laptop, network");
  if (/\b(agents?|JSON|tools?|requests?|reply|replies|API|servers|conversations at once)\b|_/i.test(rest)) found.add("Agents, API");
  return found.size ? found : found.add(REST);
}

const make = (tag, props = {}, ...children) => { const el = Object.assign(document.createElement(tag), props); el.append(...children); return el; };

// The three groups: how many of their issues are shown, and a block for each issue.
const groups = [...document.querySelectorAll(".ki-jump a")].filter((link) => document.querySelector(link.hash)).map((link) => {
  const section = document.querySelector(link.hash), own = items.filter((i) => section.contains(i.el));
  const count = make("b"), cells = make("span", { className: "cells", ariaHidden: "true" }, ...own.map(() => make("i")));
  const none = make("p", { className: "ki-none", hidden: true });
  link.append(count, cells); section.append(none);
  return { link, section, own, count, cells, none };
});

// The filter.
const fits = (topic) => (i) => !topic || i.topics.has(topic);
const field = make("fieldset", { className: "switch" }), status = make("p", { className: "vh" }), radios = new Map();
field.append(make("legend", { textContent: "Show issues about" }));
for (const topic of ["", ...topics]) {
  const radio = make("input", { type: "radio", name: "topic", value: topic && key(topic), autocomplete: "off" });
  radio.addEventListener("change", () => { show(topic); remember(topic); });
  // A choice with the mouse or a finger shows its result; the arrow keys leave the bar open.
  radio.addEventListener("click", (e) => { if (e.detail) bar.open = false; });
  radios.set(topic, radio);
  field.append(make("label", {}, radio, make("span", {}, topic || "All issues", make("b", { textContent: items.filter(fits(topic)).length }))));
}
status.setAttribute("role", "status");
pick.append(make("p", { textContent: "Show issues about", ariaHidden: "true" }), field, make("p", { className: "small", textContent: "A model shows what names it and what affects all models." }));
list.before(status);

function show(topic) {
  radios.get(topic).checked = true;
  const fit = fits(topic);
  for (const i of items) i.el.hidden = !fit(i);
  for (const g of groups) {
    const shown = g.own.filter(fit).length;
    g.count.textContent = shown;
    [...g.cells.children].forEach((cell, n) => cell.classList.toggle("on", fit(g.own[n])));
    g.none.hidden = shown > 0;
    g.none.textContent = topic === REST ? "Nothing else in this group." : `Nothing in this group is about ${topic}.`;
  }
  showing.textContent = `${topic || "All issues"}, ${items.filter(fit).length}`;
  status.textContent = topic ? `${items.filter(fit).length} of ${items.length} issues shown` : `All ${items.length} issues shown`;
  // The list got shorter or longer above the reader: start at its top again.
  if (list.getBoundingClientRect().top < 0) list.scrollIntoView();
}

// The choice stays in the address, so that a filtered list can be sent to somebody.
function remember(topic) {
  const url = new URL(location.href);
  url.hash = "";
  if (topic) url.searchParams.set("about", key(topic)); else url.searchParams.delete("about");
  history.replaceState(null, "", url);
}

// The title of an item is the link to it.
for (const { el } of items) {
  const title = el.querySelector("h3"), link = make("a", { href: `#${el.id}` });
  if (!title.querySelector("a")) { link.append(...title.childNodes); title.append(link); }
}

// A setting or option is not broken at its hyphens. Longer commands still wrap, or a phone would have to scroll sideways.
for (const code of list.querySelectorAll("code")) if (code.textContent.length <= 30) code.className = "whole";

// Below 1100 px the filter and the groups are in the bar under the header.
const narrow = matchMedia("(max-width: 1099px)");
const place = () => { bar.open = false; if (narrow.matches) bar.querySelector("[data-panel]").append(rail); else bar.after(rail); };
narrow.addEventListener("change", place);
place();

// A link to an item wins over the filter.
function open() {
  const target = location.hash.length > 1 && document.getElementById(location.hash.slice(1));
  if (!target || !list.contains(target)) return;
  if (target.hidden) { show(""); const url = new URL(location.href); url.searchParams.delete("about"); history.replaceState(null, "", url); }
  target.scrollIntoView();
}
const asked = new URLSearchParams(location.search).get("about");
show(topics.find((t) => key(t) === asked) ?? "");
open();
addEventListener("hashchange", open);

// The rail marks the group that is being read.
const seen = new IntersectionObserver((entries) => {
  for (const e of entries) {
    const { link } = groups.find((g) => g.section === e.target);
    if (e.isIntersecting) { link.setAttribute("aria-current", "true"); here.textContent = link.querySelector("span").textContent; } else link.removeAttribute("aria-current");
  }
}, { rootMargin: "-25% 0px -74% 0px" });
groups.forEach((g) => seen.observe(g.section));
