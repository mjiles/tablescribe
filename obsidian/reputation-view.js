var RepFoundModal = class extends import_obsidian6.Modal {
  constructor(app, plugin, faction, who, deed) {
    super(app);
    Object.assign(this, { plugin, faction, who, deed });
  }
  onOpen() {
    this.titleEl.setText(`${this.faction} found out`);
    const el = this.contentEl.createEl("form", { cls: "dm-focus-rep-form" });
    const field = (text, tag, value) => {
      const l = el.createEl("label", { text });
      const box = l.createEl(tag);
      box.value = value;
      return box;
    };
    const session = field("Session", "input", String(this.plugin.currentSession() || ""));
    const points = field("Points", "input", repSign(this.deed.points));
    const why = field("What happened, and why they care", "textarea", `Found out: ${this.deed.text}`);
    why.rows = 4;
    const error = el.createDiv({ cls: "dm-focus-rep-error", attr: { role: "alert" } });
    const go = el.createEl("button", { cls: "mod-cta", text: "They know now", attr: { type: "submit" } });
    el.onsubmit = async (ev) => {
      ev.preventDefault();
      if (go.disabled) return;
      const s = session.value.trim(), n = points.value.trim();
      if (!/^\d+$/.test(s)) return error.setText("Give the number of the session.");
      if (!/^[+-]?\d+$/.test(n) || Math.abs(Number(n)) > 20) return error.setText("Give the points as a whole number, like -2.");
      go.disabled = true;
      try {
        await repFound(this.plugin, this.faction, this.who, this.deed, Number(s), Number(n), why.value);
        this.close();
      } catch (e) {
        error.setText(e.message);
        go.disabled = false;
      }
    };
    window.setTimeout(() => why.focus(), 0);
  }
  onClose() {
    this.contentEl.empty();
  }
};
function repFile(plugin) {
  const f = plugin.app.vault.getAbstractFileByPath((0, import_obsidian6.normalizePath)(plugin.settings.reputationPath || ""));
  return f instanceof import_obsidian6.TFile ? f : null;
}
/** What each character is called -> the name of their note. A name two of them share is left out. */
function repNames(plugin) {
  const names = new Map(), twice = new Set(), party = plugin.partyFiles();
  for (const f of party) {
    const aliases = plugin.app.metadataCache?.getFileCache(f)?.frontmatter?.aliases ?? [];
    for (const n of new Set([firstName(f.basename), ...[aliases].flat()].map((x) => String(x).toLowerCase()))) {
      if (names.has(n)) twice.add(n);
      names.set(n, f.basename);
    }
  }
  for (const n of twice) names.delete(n);
  for (const f of party) names.set(f.basename.toLowerCase(), f.basename);
  return names;
}
async function repFound(plugin, faction, who, deed, session, points, why) {
  const f = repFile(plugin);
  if (!f) throw new Error("The reputation note is not there.");
  let line = "";
  await plugin.app.vault.process(f, (text) => {
    const got = repFindOut(text, faction, who, deed.raw, session, points, why, repNames(plugin));
    line = got.line;
    return got.text;
  });
  plugin.remember({ kind: "rep", path: f.path, faction, who, line, putBack: deed.raw, label: `${faction} found out about ${firstName(who)}` });
}
async function repUndo(plugin, item) {
  const f = plugin.app.vault.getAbstractFileByPath(item.path);
  try {
    if (!(f instanceof import_obsidian6.TFile)) throw new Error("The reputation note is not there.");
    await plugin.app.vault.process(f, (text) => repTakeBack(text, item.faction, item.who, item.line, item.putBack, repNames(plugin)));
    return true;
  } catch (e) {
    new import_obsidian6.Notice(e.message);
    return false;
  }
}
/** How factions see the characters: for an NPC, a character or a faction. Nothing while secrets are hidden. */
async function repSection(view, card, file, fm) {
  const p = view.plugin, note = repFile(p);
  if (p.settings.tableSafe || !note || file === note) return;
  const book = repParse(await view.app.vault.cachedRead(note), repNames(p));
  const party = p.partyFiles().map((f) => f.basename), name = file.basename;
  const deedsOf = (faction, who) => {
    const people = book.factions.get(repSame(book.factions.keys(), faction));
    return people?.get(repSame(people.keys(), who)) ?? [];
  };
  const brokenAt = (faction) => book.broken.find((b) => b.faction.toLowerCase() === faction.toLowerCase());
  const section = (title) => {
    const box = card.createDiv({ cls: "dm-focus-section" });
    box.createDiv({ cls: "dm-focus-label", text: title });
    return box;
  };
  const unreadable = (box, bad, lead = "") => box.createDiv({ cls: "dm-focus-rep dm-focus-muted", text: `${lead}Line ${bad.line} in the Reputation note can't be read.` });
  const row = (box, label, deeds) => {
    const n = repTotal(deeds), known = deeds.filter((d) => d.known), last = known[known.length - 1];
    const r = box.createDiv({ cls: "dm-focus-rep" });
    r.createEl("b", { text: `${label}: ${repSign(n)} ${repStanding(n)}` });
    if (last) r.createSpan({ cls: "dm-focus-rep-why", text: ` \xB7 ${last.session === null ? "" : `S${last.session} `}${repSign(last.points)} ${last.text}` });
  };
  const secrets = (box, faction, who, deeds, lead) => {
    for (const d of deeds.filter((x) => !x.known)) {
      const r = box.createDiv({ cls: "dm-focus-rep dm-focus-rep-secret" });
      r.createSpan({ cls: "dm-focus-badge", text: "DM" });
      r.createSpan({ text: ` ${lead}, not known yet: ${d.session === null ? "" : `S${d.session} `}${repSign(d.points)} ${d.text} ` });
      if (brokenAt(faction)) continue;
      const b = r.createEl("button", { cls: "dm-focus-link", text: "Found out" });
      b.onclick = () => new RepFoundModal(view.app, p, faction, who, { ...d, raw: book.raw[d.line].replace(/\r$/, "") }).open();
    }
  };
  const everyone = (faction, title) => {
    const box = section(title), bad = brokenAt(faction);
    if (bad) return unreadable(box, bad);
    const seen = party.filter((who) => deedsOf(faction, who).length), rest = party.filter((who) => !seen.includes(who));
    for (const who of seen) if (deedsOf(faction, who).some((d) => d.known)) row(box, firstName(who), deedsOf(faction, who));
    else rest.push(who);
    if (rest.length) box.createDiv({ cls: "dm-focus-rep dm-focus-muted", text: `0 Neutral: ${rest.map(firstName).join(", ")}` });
    for (const who of seen) secrets(box, faction, who, deedsOf(faction, who), firstName(who));
  };
  if (String(fm.type ?? "").toLowerCase() === "faction") return everyone(name, "How they see the party");
  if (party.includes(name)) {
    const with_ = [...book.factions.keys()].filter((f) => brokenAt(f) || deedsOf(f, name).length);
    if (!with_.length) return;
    const box = section("Standing with factions");
    for (const f of with_) {
      if (brokenAt(f)) unreadable(box, brokenAt(f), `${f}: `);
      else if (deedsOf(f, name).some((d) => d.known)) row(box, f, deedsOf(f, name));
    }
    for (const f of with_) secrets(box, f, name, deedsOf(f, name), f);
    return;
  }
  const npc = repSame(book.members.keys(), name);
  for (const m of npc ? book.members.get(npc) : []) everyone(m.faction, `${m.faction}${m.secret ? " (secret)" : ""} \xB7 how they see the party`);
}
