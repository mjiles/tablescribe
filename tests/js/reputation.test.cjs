const test = require("node:test"), assert = require("node:assert"), fs = require("node:fs"), path = require("node:path");
const src = fs.readFileSync(path.join(__dirname, "../../obsidian/reputation.js"), "utf8");
const R = new Function(src + "; return {repParse, repTotal, repStanding, repFindOut, repTakeBack};")();
const cases = JSON.parse(fs.readFileSync(path.join(__dirname, "../fixtures/reputation_cases.json"), "utf8"));
const NOTE = "# Reputation #dm-only\n\n## Harbor Guard\nMy own words.\n- [[Bram]]: -3 Wary\n" +
  "\t- [Session 12] -1 (0 to -1): argued with a guard. (0:41:10)\n" +
  "\t- [Session 14] -2 (-1 to -3): refused the toll. (1:12:30)\n" +
  "\t- Not known yet: [Session 16] -4: wore a stolen uniform. (2:05:44) #dm-only\n\n" +
  "## Members\n- [[Captain Oda]]: Harbor Guard\n- [[Finch]]: Smugglers #dm-only\n";
const SECRET = NOTE.split("\n").find((l) => l.includes("Not known"));

for (const c of cases) test("shared: " + c.name, () => {
  const book = R.repParse(c.text), got = {};
  for (const [f, who] of book.factions) {
    got[f] = {};
    for (const [n, deeds] of who) got[f][n] = { total: R.repTotal(deeds), standing: R.repStanding(R.repTotal(deeds)), secret: deeds.filter((d) => !d.known).length };
  }
  assert.deepStrictEqual(got, c.factions);
  assert.deepStrictEqual(Object.fromEntries([...book.members].map(([n, m]) => [n, m.map((x) => [x.faction, x.secret])])), c.members);
  assert.deepStrictEqual(book.broken.map((b) => [b.faction, b.line]), c.broken);
});

for (const [name, nl] of [["unix", "\n"], ["windows", "\r\n"]]) test("found out and taken back, " + name, () => {
  const note = NOTE.replaceAll("\n", nl);
  const got = R.repFindOut(note, "Harbor Guard", "Bram", SECRET, 18, -4, "found out about the uniform");
  assert.equal(got.line, "\t- [Session 18] -4 (-3 to -7): found out about the uniform (Session 16, 2:05:44)");
  assert.ok(!got.text.includes("Not known yet") && got.text.includes("- [[Bram]]: -7 Hostile" + nl));
  assert.equal(R.repTakeBack(got.text, "Harbor Guard", "Bram", got.line, SECRET), note);
});

test("later totals follow when it is dated earlier", () => {
  const got = R.repFindOut(NOTE, "Harbor Guard", "Bram", SECRET, 13, 2, "they were amused");
  assert.ok(got.line.startsWith("\t- [Session 13] +2 (-1 to +1): they were amused"));
  assert.ok(got.text.includes("[Session 14] -2 (+1 to -1): refused the toll."));
});

test("refused: no reason, a known deed, a changed line, an unreadable faction", () => {
  const known = NOTE.split("\n").find((l) => l.includes("refused"));
  assert.throws(() => R.repFindOut(NOTE, "Harbor Guard", "Bram", SECRET, 18, -4, " "), /Say why/);
  assert.throws(() => R.repFindOut(NOTE, "Harbor Guard", "Bram", known, 18, -4, "x"), /already knows/);
  assert.throws(() => R.repTakeBack(NOTE, "Harbor Guard", "Bram", "\t- [Session 3] +1: nope", ""), /changed in the note/);
  assert.throws(() => R.repFindOut(NOTE.replace("-2 (-1 to -3)", "-x"), "Harbor Guard", "Bram", SECRET, 18, -4, "x"), /line 7/);
});

test("two spaces: the new line counts, and undo works", () => {
  const note = "## G\n- [[Bram]]: -1 Neutral\n  - [Session 1] -1 (0 to -1): argued\n  - Not known yet: [Session 2] -4: a uniform #dm-only\n";
  const secret = note.split("\n")[3], got = R.repFindOut(note, "G", "Bram", secret, 5, -4, "saw it");
  assert.equal(R.repTotal(R.repParse(got.text).factions.get("G").get("Bram")), -5);
  assert.equal(R.repTakeBack(got.text, "G", "Bram", got.line, secret), note);
});
test("the host's own lines stay as they are, and go with their deed", () => {
  const mine = "- [[Oda]] runs the docks\n- [[Pell]]: 2nd in command\n";
  const note = "## G\n" + mine + "- [[Bram]]: 0 Neutral\n\t- Not known yet: [Session 1] -4: a uniform #dm-only\n\t\t- 3 guards saw it\n\t- [Session 2] +1 (0 to +1): a fine\n";
  const got = R.repFindOut(note, "G", "Bram", note.split("\n")[4], 3, -4, "told");
  assert.ok(got.text.includes(mine) && got.text.endsWith(got.line + "\n\t\t- 3 guards saw it\n"));
  assert.throws(() => R.repTakeBack(got.text, "G", "Bram", got.line, ""), /written under/);
  assert.throws(() => R.repFindOut(note.replace("#dm-only\n", "#dm-only\n\n"), "G", "Bram", note.split("\n")[4], 3, -4, "told"), /Obsidian/);
});
test("a short name is the same character", () => {
  const names = new Map([["bram", "Bram Holloway"], ["bram holloway", "Bram Holloway"]]);
  const got = R.repFindOut(NOTE, "Harbor Guard", "Bram Holloway", SECRET, 18, -4, "x", names);
  assert.ok(got.text.includes("- [[Bram]]: -7 Hostile"));
  assert.equal(R.repTakeBack(got.text, "Harbor Guard", "Bram Holloway", got.line, SECRET, names), NOTE);
});
test("a Windows note without a last newline keeps clean line ends", () => {
  const note = "## G\r\n- [[Bram]]: 0 Neutral\r\n\t- [Session 1] +1: x\r\n\t- Not known yet: [Session 2] -4: a uniform #dm-only";
  const secret = note.split("\r\n")[3], got = R.repFindOut(note, "G", "Bram", secret, 5, -4, "saw it");
  for (const t of [got.text, R.repTakeBack(got.text, "G", "Bram", got.line, secret), R.repTakeBack(got.text, "G", "Bram", got.line, "")]) assert.ok(!t.includes("\r\r") && !t.endsWith("\r"));
});
