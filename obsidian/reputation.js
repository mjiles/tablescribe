// Reputation: reads and edits the text of the note by the same rules as tablescribe's
// reputation.py. tests/fixtures/reputation_cases.json holds the cases both must agree on.
var REP_HEAD = /^(#{1,6})\s+(.*?)\s*$/;
var REP_WHO = /^[-*+]\s+\[\[([^\]|#]+)(?:[|#]([^\]]*))?\]\]\s*:?\s*(.*)$/;
var REP_BULLET = /^(\s+)[-*+]\s+(.*)$/;
var REP_SECRET = /^not known yet\s*:\s*/i;
var REP_DEED = /^(?:\[Session\s+(\d+)\]\s*)?([+\-\u2212\u2013]?\d+)(?![\w.])(?:\s*\([+-]?\d+ to [+-]?\d+\))?\s*:?\s*(.*)$/i;
var REP_TAG = /\s*#dm-only\b/gi;
var REP_AT = /\s*\((Session \d+(?:, \d+:\d\d:\d\d)?|\d+:\d\d:\d\d)\)$/;
var REP_TOTALS = /\s*\([+-]?\d+ to [+-]?\d+\)/;
var REP_STANDING = /^[+\-\u2212\u2013]?\d+(?:\s+(?:Hostile|Wary|Neutral|Liked|Trusted)\b)?/i;
var REP_GONE = "That line has changed in the note, so it was left alone.";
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
function repWidth(line) {
  return line.replace(/\t/g, "    ").match(/^\s*/)[0].length;
}
function repDeed(body, line) {
  const secret = REP_SECRET.test(body);
  const m = body.replace(REP_SECRET, "").replace(REP_TAG, "").trim().match(REP_DEED);
  if (!m) return null;
  const at = m[3].match(REP_AT);
  return { session: m[1] ? Number(m[1]) : null, points: Number(m[2].replace(/[\u2212\u2013]/, "-")), text: (at ? m[3].slice(0, at.index) : m[3]).trim(), at: at ? at[1] : "", known: !secret, line };
}
function repParse(text) {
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
      const npc = repSame(book.members.keys(), m[1].trim()) ?? m[1].trim();
      if (!book.members.has(npc)) book.members.set(npc, []);
      book.members.get(npc).push({ faction: to, secret: /#dm-only\b/i.test(m[3]) });
      return;
    }
    const people = book.factions.get(faction);
    if (m) {
      who = repSame(people.keys(), m[1].trim()) ?? m[1].trim();
      if (!people.has(who)) people.set(who, []);
      book.who.push({ faction, who, line: i });
      indent = 0;
      return;
    }
    if (line.trim() && !/^\s/.test(line)) who = null;
    const b = line.match(REP_BULLET);
    if (!who || !b) return;
    indent = indent || repWidth(line);
    if (repWidth(line) > indent) return;
    const deed = repDeed(b[2], i);
    if (deed) people.get(who).push(deed);
    else book.broken.push({ line: i + 1, faction });
  });
  return book;
}
function repRetotal(text, faction) {
  const book = repParse(text), lines = book.raw;
  for (const [who, deeds] of book.factions.get(faction)) {
    let n = 0;
    for (const d of deeds) {
      if (!d.known) continue;
      const was = n;
      n = repHold(n + d.points);
      const head = lines[d.line].match(/^\s*[-*+]\s+(?:\[Session\s+\d+\]\s*)?[+\-\u2212\u2013]?\d+/i)[0];
      const rest = lines[d.line].slice(head.length).replace(/^\s*\([+-]?\d+ to [+-]?\d+\)/, "");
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
  return a.replace(REP_TOTALS, "").trim() === b.replace(REP_TOTALS, "").trim();
}
function repLocate(text, faction, character, line) {
  const book = repParse(text);
  const name = repSame(book.factions.keys(), faction);
  if (!name) throw new Error(REP_GONE);
  const bad = book.broken.find((b) => b.faction === name);
  if (bad) throw new Error(`${name} cannot be changed until line ${bad.line} of the note is fixed.`);
  const who = repSame(book.factions.get(name).keys(), character);
  const found = (book.factions.get(name).get(who) ?? []).filter((d) => repSameLine(book.raw[d.line], line));
  if (!found.length) throw new Error(REP_GONE);
  return { faction: name, who, deed: found[found.length - 1] };
}
function repDrop(text, at) {
  const lines = text.split("\n");
  lines.splice(at, 1);
  return lines.join("\n");
}
function repPut(text, faction, who, bullet, session) {
  const book = repParse(text), lines = book.raw, deeds = book.factions.get(faction).get(who);
  const dated = deeds.filter((d) => d.session !== null);
  const before = session === null ? deeds : dated.filter((d) => d.session <= session);
  let at;
  if (dated.length && !before.length) at = dated[0].line;
  else {
    const heads = book.who.filter((w) => w.faction === faction && w.who === who);
    const last = before.length ? before[before.length - 1] : deeds[deeds.length - 1];
    at = last ? last.line : heads[heads.length - 1].line;
    const deep = repWidth(lines[at]);
    at++;
    while (last && at < lines.length && lines[at].trim() && repWidth(lines[at]) > deep) at++;
  }
  const cr = text.includes("\r\n") ? "\r" : "";
  if (at >= lines.length) {
    lines[lines.length - 1] += cr;
    lines.push(bullet + cr, "");
  } else lines.splice(at, 0, bullet + cr);
  const out = repRetotal(lines.join("\n"), faction);
  return { text: out, line: out.split("\n")[at].replace(/\r$/, "") };
}
function repFindOut(text, faction, character, line, session, points, reason) {
  const got = repLocate(text, faction, character, line), old = got.deed;
  const why = reason.replace(REP_TAG, "").split(/\s+/).filter(Boolean).join(" ");
  if (!why) throw new Error("Say why.");
  if (old.known) throw new Error("The faction already knows about that.");
  const at = [old.session === null ? "" : `Session ${old.session}`, old.at].filter(Boolean).join(", ");
  const bullet = `	- [Session ${session}] ${repSign(points)}: ${why}${at ? ` (${at})` : ""}`;
  return repPut(repDrop(text, old.line), got.faction, got.who, bullet, session);
}
function repTakeBack(text, faction, character, line, putBack) {
  const got = repLocate(text, faction, character, line);
  const out = repDrop(text, got.deed.line);
  if (!putBack) return repRetotal(out, got.faction);
  return repPut(out, got.faction, got.who, putBack, repDeed(putBack.match(REP_BULLET)[2], 0).session).text;
}
