// The cards, drawn on a small stand-in for Obsidian's elements.
const test = require("node:test"), assert = require("node:assert"), fs = require("node:fs"), path = require("node:path");
const read = (n) => fs.readFileSync(path.join(__dirname, "../../obsidian", n), "utf8");
class El {
  constructor(tag, o = {}) { this.tag = tag; this.own = o.text ?? ""; this.cls = o.cls ?? ""; this.kids = []; this.value = ""; }
  createEl(tag, o) { const e = new El(tag, o); this.kids.push(e); return e; }
  createDiv(o) { return this.createEl("div", o); }
  createSpan(o) { return this.createEl("span", o); }
  setText(t) { this.own = t; }
  empty() { this.kids = []; }
  focus() {}
  get text() { return this.own + this.kids.map((k) => k.text).join(this.tag === "root" || /section/.test(this.cls) ? "\n" : ""); }
  all(tag) { return this.kids.flatMap((k) => [...(k.tag === tag ? [k] : []), ...k.all(tag)]); }
}
class TFile { constructor(p) { this.path = p; this.basename = p.split("/").pop().replace(/\.md$/, ""); } }
const notices = [], opened = [];
const obsidian = { TFile, normalizePath: (p) => p, Notice: class { constructor(t) { notices.push(t); } },
  Modal: class { constructor(app) { this.app = app; this.titleEl = new El("h2"); this.contentEl = new El("root"); } open() { opened.push(this); this.onOpen(); } close() { this.closed = true; } } };
const V = new Function("import_obsidian6", "firstName", "window", read("reputation.js") + read("reputation-view.js") + "; return {repSection, repUndo};")(
  obsidian, (n) => n.split(" ")[0], { setTimeout() {} });
const NOTE = "# Reputation #dm-only\n\n## Harbor Guard\n- [[Bram Holloway|Bram]]: -3 Wary\n\t- [Session 14] -3 (0 to -3): refused the toll.\n" +
  "\t- Not known yet: [Session 16] -4: wore a stolen uniform. #dm-only\n\n## Bakers\n- [[Bram Holloway]]: 0 Neutral\n\t- [Session 2] x: typo\n\n" +
  "## Members\n- [[Captain Oda]]: Harbor Guard\n- [[Finch]]: Harbor Guard #dm-only\n- [[Finch]]: Smugglers\n";
function world(text = NOTE, safe = false) {
  const note = new TFile("Screen/Reputation.md"), w = { text, done: [] };
  const app = { vault: { getAbstractFileByPath: (p) => p === note.path && w.text !== null ? note : null, cachedRead: async () => w.text, process: async (_f, fn) => { w.text = fn(w.text); } } };
  w.plugin = { app, settings: { tableSafe: safe, reputationPath: note.path }, currentSession: () => 18, remember: (i) => w.done.push(i),
    partyFiles: () => [new TFile("P/Bram Holloway.md"), new TFile("P/Thistle Reed.md")] };
  w.draw = async (name, type) => { const card = new El("root"); await V.repSection({ plugin: w.plugin, app }, card, new TFile(`W/${name}.md`), { type }); return card; };
  return w;
}

test("an NPC's card shows how their faction sees everyone", async () => {
  const t = (await world().draw("Captain Oda", "npc")).text;
  assert.match(t, /Harbor Guard · how they see the party/);
  assert.match(t, /Bram: -3 Wary · S14 -3 refused the toll\./);
  assert.match(t, /0 Neutral: Thistle/);
  assert.match(t, /Bram, not known yet: S16 -4 wore a stolen uniform\. Found out/);
});
test("an NPC with two factions, one secret", async () => {
  const t = (await world().draw("finch", "npc")).text;
  assert.match(t, /Harbor Guard \(secret\)/);
  assert.match(t, /Smugglers · how they see the party\n0 Neutral: Bram, Thistle/);
});
test("a character's card and a faction's card, with an unreadable line", async () => {
  const t = (await world().draw("Bram Holloway", "pc")).text;
  assert.match(t, /Harbor Guard: -3 Wary/);
  assert.match(t, /Bakers: Line 10 in the Reputation note can't be read\./);
  assert.match((await world().draw("Bakers", "faction")).text, /Line 10/);
  assert.equal((await world().draw("Nobody", "npc")).text, "");
});
test("a note that links a character by first name", async () => {
  const w = world(NOTE.replaceAll("[[Bram Holloway|Bram]]", "[[Bram]]"));
  assert.match((await w.draw("Captain Oda", "npc")).text, /Bram: -3 Wary/);
  assert.match((await w.draw("Bram Holloway", "pc")).text, /Harbor Guard: -3 Wary/);
});
test("nothing is drawn while secrets are hidden, or without a note", async () => {
  for (const [n, k] of [["Captain Oda", "npc"], ["Bram Holloway", "pc"], ["Harbor Guard", "faction"]]) {
    assert.equal((await world(NOTE, true).draw(n, k)).kids.length, 0);
    assert.equal((await world(null).draw(n, k)).kids.length, 0);
  }
});
test("found out writes the note, and undo puts it back", async () => {
  const w = world();
  (await w.draw("Captain Oda", "npc")).all("button")[0].onclick();
  const modal = opened.at(-1), form = modal.contentEl.kids[0], ev = { preventDefault() {} };
  const [session, points] = form.all("input"), why = form.all("textarea")[0];
  assert.deepEqual([session.value, points.value], ["18", "-4"]);
  why.value = " "; await form.onsubmit(ev);
  assert.equal(form.all("div")[0].text, "Say why."); assert.equal(w.text, NOTE);
  why.value = "saw the uniform"; await form.onsubmit(ev);
  assert.ok(modal.closed && w.text.includes("- [Session 18] -4 (-3 to -7): saw the uniform (Session 16)"));
  assert.equal(await V.repUndo(w.plugin, w.done[0]), true); assert.equal(w.text, NOTE);
  assert.equal(await V.repUndo(w.plugin, w.done[0]), false); assert.match(notices.at(-1), /changed in the note/);
});
