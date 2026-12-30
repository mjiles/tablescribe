// Reputation: reads and edits the text of the note by the same rules as tablescribe's
// reputation.py. tests/fixtures/reputation_cases.json holds the cases both must agree on.
var REP_HEAD = /^(#{1,6})\s+(.*?)\s*$/;
var REP_WHO = /^[-*+]\s+\[\[([^\]|#]+)(?:[|#]([^\]]*))?\]\]\s*:?\s*(.*)$/;
var REP_BULLET = /^(\s+)[-*+]\s+(.*)$/;
var REP_SECRET = /^not known yet\s*:\s*/i;
var REP_DEED = /^(?:\[Session\s+(\d+)\]\s*)?([+\-\u2212\u2013]?\d+)(?![\w.])(?:\s*\([+-]?\d+ to [+-]?\d+\))?\s*:?\s*(.*)$/i;
var REP_TAG = /\s*#dm-only\b/gi;
var REP_AT = /\s*\((Session \d+(?:, \d+:\d\d:\d\d)?|\d+:\d\d:\d\d)\)$/;
var REP_TOTALS = /^\s*\([+-]?\d+ to [+-]?\d+\)/;
var REP_POINTS = /^\s*[-*+]\s+(?:not known yet\s*:\s*)?(?:\[Session\s+\d+\]\s*)?[+\-\u2212\u2013]?\d+/i;
var REP_LOOSE = /^\s*[-*+]?\s*(?:not known yet\s*:\s*)?\[Session\s+\d+\]\s*[+\-\u2212\u2013]\d/i;
var REP_STANDING = /^[+\-\u2212\u2013]?\d+(?![\w.])(?:\s+(?:Hostile|Wary|Neutral|Liked|Trusted)\b)?/i;
var REP_GONE = "That line has changed in the note, so it was left alone.";
var REP_TANGLED = "Your own lines are too close to that one to change it safely. Change it in Obsidian.";
function repStanding(n) {
  return n <= -7 ? "Hostile" : n <= -3 ? "Wary" : n <= 2 ? "Neutral" : n <= 6 ? "Liked" : "Trusted";
}
function repSign(n) {
  return n > 0 ? `+${n}` : String(n);
}
function repHold(n) {
  return Math.max(-10, Math.min(10, n));
}
function repTotal(deeds) {
  return deeds.reduce((n, d) => d.known ? repHold(n + d.points) : n, 0);
}
function repSame(names, name) {
  for (const n of names) if (n.toLowerCase() === name.toLowerCase()) return n;
  return null;
}
function repLead(line) {
  return line.match(/^\s*/)[0];
}
function repWidth(line) {
  let n = 0;
  for (const c of repLead(line).replace(/\r$/, "")) n += c === "\t" ? 4 - n % 4 : 1;
  return n;
}
function repLinked(target) {
  return target.trim().split("/").pop().trim();
}
function repFull(name, names) {
  return names?.get(name.toLowerCase()) ?? name;
}
function repDeed(body, line) {
  const secret = REP_SECRET.test(body);
  const m = body.replace(REP_SECRET, "").replace(REP_TAG, "").trim().match(REP_DEED);
  if (!m) return null;
  const at = m[3].match(REP_AT);
  return { session: m[1] ? Number(m[1]) : null, points: Number(m[2].replace(/[\u2212\u2013]/, "-")), text: (at ? m[3].slice(0, at.index) : m[3]).trim(), at: at ? at[1] : "", known: !secret, line };
}
/** `names`: a Map from what a character is called, in small letters, to the name of their note. */
function repParse(text, names) {
  const book = { factions: new Map(), members: new Map(), broken: [], who: [], raw: text.split("\n") };
  let faction = null, who = null, indent = 0;
  book.raw.forEach((raw, i) => {
    const line = raw.replace(/\r$/, "").replace(/^\ufeff/, "");
    const head = line.match(REP_HEAD);
    if (head) {
      who = null;
      if (head[1].length <= 2) {
        const name = head[2].replace(REP_TAG, "").trim();
        faction = head[1].length === 1 || !name ? null : name;
        if (faction && faction.toLowerCase() !== "members") {
          faction = repSame(book.factions.keys(), faction) ?? faction;
          if (!book.factions.has(faction)) book.factions.set(faction, new Map());
        }
      }
      return;
    }
    if (!faction) return;
    const m = line.match(REP_WHO);
    if (faction.toLowerCase() === "members") {
      const to = m && m[3].replace(REP_TAG, "").trim().replace(/^\[+|\]+$/g, "").split("|")[0].trim();
      if (!to) return;
      const npc = repSame(book.members.keys(), repLinked(m[1])) ?? repLinked(m[1]);
      if (!book.members.has(npc)) book.members.set(npc, []);
      book.members.get(npc).push({ faction: to, secret: /#dm-only\b/i.test(m[3]) });
      return;
    }
    const people = book.factions.get(faction);
    if (m) {
      who = repFull(repLinked(m[1]), names);
      who = repSame(people.keys(), who) ?? who;
      if (!people.has(who)) people.set(who, []);
      book.who.push({ faction, who, line: i });
      indent = 0;
      return;
    }
    if (line.trim() && !/^\s/.test(line)) who = null;
    const b = line.match(REP_BULLET);
    if (!who || !b) {
      if (REP_LOOSE.test(line)) book.broken.push({ line: i + 1, faction });
      return;
    }
    indent = indent || repWidth(line);
    if (repWidth(line) > indent) return;
    const deed = repDeed(b[2], i);
    if (deed) people.get(who).push(deed);
    else book.broken.push({ line: i + 1, faction });
  });
  return book;
}
function repRetotal(text, faction, only, names) {
  const book = repParse(text, names), lines = book.raw;
  for (const [who, deeds] of book.factions.get(faction)) {
    if (!deeds.length && who !== only) continue;
    let n = 0;
    for (const d of deeds) {
      if (!d.known) continue;
      const was = n;
      n = repHold(n + d.points);
      const head = lines[d.line].match(REP_POINTS)?.[0];
      if (!head) continue;
      const rest = lines[d.line].slice(head.length).replace(REP_TOTALS, "");
      lines[d.line] = `${head} (${repSign(was)} to ${repSign(n)})${rest}`;
    }
    for (const w of book.who) if (w.faction === faction && w.who === who) {
      const end = lines[w.line].endsWith("\r") ? "\r" : "";
      const said = lines[w.line].replace(/\r$/, "").replace(/^\ufeff/, "").match(REP_WHO)[3];
      const rest = REP_STANDING.test(said) ? said.replace(REP_STANDING, "") : said ? ` ${said}` : "";
      lines[w.line] = `${lines[w.line].slice(0, lines[w.line].indexOf("]]") + 2)}: ${repSign(n)} ${repStanding(n)}${rest}${end}`;
    }
  }
  return lines.join("\n");
}
function repSameLine(a, b) {
  const bare = (line) => {
    const head = line.match(REP_POINTS)?.[0] ?? line;
    return (head + line.slice(head.length).replace(REP_TOTALS, "")).trim();
  };
  return bare(a) === bare(b);
}
function repLocate(text, faction, character, line, names) {
  const book = repParse(text, names);
  const name = repSame(book.factions.keys(), faction);
  if (!name) throw new Error(REP_GONE);
  const bad = book.broken.find((b) => b.faction === name);
  if (bad) throw new Error(`${name} cannot be changed until line ${bad.line} of the note is fixed.`);
  const who = repSame(book.factions.get(name).keys(), repFull(character, names));
  const found = (book.factions.get(name).get(who) ?? []).filter((d) => repSameLine(book.raw[d.line], line));
  if (!found.length) throw new Error(REP_GONE);
  return { faction: name, who, deed: found[found.length - 1] };
}
/** Just after the host's own words under the deed on line `at`. */
function repBelow(lines, at) {
  let end = at + 1;
  while (end < lines.length && lines[end].trim() && repWidth(lines[end]) > repWidth(lines[at])) end++;
  return end;
}
/** The new text, if nothing but these deeds changed in it: [faction, character, deed]. */
function repChecked(old, text, names, minus, plus) {
  const key = (f, who, d) => JSON.stringify([f, who, { ...d, line: 0 }]);
  const deeds = (t) => [...repParse(t, names).factions].flatMap(([f, of]) => [...of].flatMap(([who, ds]) => ds.map((d) => key(f, who, d))));
  const want = deeds(old);
  want.splice(want.indexOf(key(...minus)), 1);
  if (plus) want.push(key(...plus));
  if (deeds(text).sort().join("\n") !== want.sort().join("\n") || repParse(text, names).broken.length !== repParse(old, names).broken.length) throw new Error(REP_TANGLED);
  return text;
}
function repPut(text, faction, who, bullet, session, names, words) {
  const book = repParse(text, names), lines = book.raw, deeds = book.factions.get(faction).get(who);
  const dated = deeds.filter((d) => d.session !== null);
  const before = session === null ? deeds : dated.filter((d) => d.session <= session);
  let at, near = null;
  if (dated.length && !before.length) at = near = dated[0].line;
  else if (deeds.length) {
    near = (before.length ? before : deeds).at(-1).line;
    at = repBelow(lines, near);
  } else at = book.who.filter((w) => w.faction === faction && w.who === who).at(-1).line + 1;
  if (near !== null) bullet = repLead(lines[near]) + bullet.trimStart();
  const cr = text.includes("\r\n") ? "\r" : "", add = [bullet, ...words].map((l) => l + cr);
  if (at >= lines.length) {
    lines[lines.length - 1] = lines[lines.length - 1].replace(/\r+$/, "") + cr;
    lines.push(...add, "");
  } else lines.splice(at, 0, ...add);
  const out = repRetotal(lines.join("\n"), faction, who, names);
  return { text: out, line: out.split("\n")[at].replace(/\r$/, "") };
}
/** Without the lines from `at` to just before `end`. */
function repDrop(text, at, end) {
  const lines = text.split("\n");
  lines.splice(at, end - at);
  return lines.join("\n").replace(/\r+$/, "");
}
/** One bullet for another. What the host wrote under the old one moves along. */
function repSwap(text, got, bullet, names) {
  const lines = text.split("\n"), end = repBelow(lines, got.deed.line);
  const words = lines.slice(got.deed.line + 1, end).map((l) => l.replace(/\r$/, ""));
  const deed = repDeed(bullet.match(REP_BULLET)[2], 0);
  const out = repPut(repDrop(text, got.deed.line, end), got.faction, got.who, bullet, deed.session, names, words);
  repChecked(text, out.text, names, [got.faction, got.who, got.deed], [got.faction, got.who, deed]);
  return out;
}
function repFindOut(text, faction, character, line, session, points, reason, names) {
  const got = repLocate(text, faction, character, line, names), old = got.deed;
  const why = reason.replace(REP_TAG, "").split(/\s+/).filter(Boolean).join(" ");
  if (!why) throw new Error("Say why.");
  if (old.known) throw new Error("The faction already knows about that.");
  const at = [old.session === null ? "" : `Session ${old.session}`, old.at].filter(Boolean).join(", ");
  const lead = repLead(text.split("\n")[old.line]);
  return repSwap(text, got, `${lead}- [Session ${session}] ${repSign(points)}: ${why}${at ? ` (${at})` : ""}`, names);
}
function repTakeBack(text, faction, character, line, putBack, names) {
  const got = repLocate(text, faction, character, line, names);
  if (putBack) return repSwap(text, got, putBack, names).text;
  const lines = text.split("\n");
  if (repBelow(lines, got.deed.line) > got.deed.line + 1) throw new Error("You have written under that line, so it was left alone. Take it out in Obsidian.");
  return repChecked(text, repRetotal(repDrop(text, got.deed.line, got.deed.line + 1), got.faction, got.who, names), names, [got.faction, got.who, got.deed]);
}
