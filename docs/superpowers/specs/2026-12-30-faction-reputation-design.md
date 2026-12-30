# Faction reputation: design

Status: approved 2026-12-30. Names in examples are invented.

## Why

Many NPCs belong to a faction. When a character walks up to one, the DM should see at once how that faction regards that character, and why. Today this lives in the DM's memory.

## Goals

- Track each player character's standing with each faction.
- After a session, suggest changes from the transcript. The DM decides every one.
- Show standings in DM Focus, on a single Reputation note, and on each faction's own note.
- Keep what a faction knows apart from what a character did.
- Let the DM audit every change: what moved, by how much, and why.

## Not goals

- An NPC's personal feelings where they differ from the faction's.
- What factions think of each other.
- One standing for the party as a whole.
- Dice modifiers. The points describe standing and do not change rolls.

It has failed if a standing changes without the DM's say, if a secret shows while secrets are hidden, or if it damages a handwritten note.

## Approaches

1. **One Reputation note is the record (chosen by the DM).** Editable in Obsidian during play. It needs a steady layout.
2. **Standings on each character's note.** Edits handwritten notes, and comparing the party means opening every one.
3. **Kept inside tablescribe, copied to the vault.** Safe from stray edits, but cannot be changed from Obsidian at the table.

The DM also wants standings on each faction's note. These are live views of the Reputation note, not copies, so the two cannot disagree.

## Rules

- **Scale:** points from -10 to +10, each range with a name. No entry means 0, Neutral.

  | Points | Standing |
  |---|---|
  | -10 to -7 | Hostile |
  | -6 to -3 | Wary |
  | -2 to +2 | Neutral |
  | +3 to +6 | Liked |
  | +7 to +10 | Trusted |

- **Size of a deed:** small 1, notable 2, major 4, up or down. The DM can type any other number.
- **The total is added up from the known deeds**, in the order listed, and never passes -10 or +10 on the way.
- **Only what the faction knows counts.** A secret deed is "not known yet". It carries its points, but they do not count.
- **Known is per faction.** One deed can be known to one faction and not to another.
- **In doubt, it is not known yet.**
- **Found out:** the DM marks the deed as known, and can change its points first. They count from then on, in a new bullet dated to the current session.
- **Every change is its own bullet**, with the points, the total before and after, and the rationale: what happened and why this faction cares. This holds for accepted suggestions, deeds found out and corrections.
- **Old bullets are not rewritten.** A later correction is a new bullet that says what it corrects. The one exception is undo, which takes back the last action and its bullet.
- **No rationale, no change.** tablescribe and DM Focus do not save points without one.
- **Suggestions** come with a size. The DM can change the number before accepting.

## The Reputation note

`Reputation.md`, in the vault's DM Screen folder. This is outside the folders the continuity check reads.

```markdown
## Harbor Guard
- [[Bram]]: -3 Wary
	- [Session 12] -1 (0 to -1): argued with a guard at the gate. They expect respect for the uniform. (0:41:10)
	- [Session 14] -2 (-1 to -3): refused the toll in front of the captain, who lost face. (1:12:30)
	- Not known yet: [Session 16] -4: wore a stolen uniform. They treat that as spying. (2:05:44) #dm-only

## Members
- [[Captain Oda]]: Harbor Guard
- [[Finch]]: Smugglers #dm-only
```

- When that last deed is found out in Session 18, its line is replaced by `- [Session 18] -4 (-3 to -7): found out about the uniform stolen in Session 16. They treat that as spying. (Session 16, 2:05:44)`.
- The time at the end is where to find it in the transcript. Lines added by hand do not need one.
- The before and after totals are for reading. They are filled in or put right the next time the note is written, and only the points are added up. That is the only part of an old bullet that can change.
- The lines under a character are what counts. The total and name on the character's line are worked out from them, so adding a line by hand is enough. DM Focus adds them up itself, and tablescribe corrects the character's line the next time it writes.
- To start someone off or put a total right, add a line with a number and a reason, such as `- [Session 1] +3: grew up in the barracks`. A hand-written line without a reason still counts, and is listed on the page as missing one.
- An NPC can have several factions. `#dm-only` marks a secret allegiance.
- A faction can have a section without having a note of its own. This covers smaller groups.
- Text tablescribe does not understand is kept as it is. A deed line without a readable number is reported with its line number, and that faction is not written to until it is fixed.

## On each faction's note

Added once to the end of each faction note:

```markdown
## Reputation #dm-only
![[Reputation#Harbor Guard]]
```

The page lists the notes it will change and waits for a yes. Each is backed up first. A note that already has this section is skipped. After that, faction notes are not touched again.

The tag matters: DM Focus hides the section with the other secrets, and the continuity check never sends it.

## In tablescribe

A **Reputation** page, for games only:

1. **To decide:** suggestions, grouped by session. Each shows the character, the faction, the points, known or "not known yet", the total it would lead to, a reason, and the lines to play. Actions: accept, change, reject, undo.
2. **Standings:** characters across, factions down, with the total and its name. A cell opens its bullets, newest first, each with a link to play its lines, and its secret deeds.
3. **Members:** each NPC's faction, first guessed on this computer from the note's tags, for the DM to confirm once.

Suggestions become a step in the update that runs after a session's review. A button runs every past recording once, in order. Sessions with no recording are filled in by hand.

How suggestions are made:

- Claude reads the transcript text through the same locked-down call as the brief. It is given faction names, their public summaries and openly known members. Secret allegiances and "not known yet" deeds are never sent.
- Each suggestion must point at a real line, a known player character and a known faction. Otherwise it is dropped.
- Suggestions and decisions are kept in `data/reputation.json`. A decided one does not come back unless its transcript changes, and then what was already decided is left out.

Writing to the vault:

- The note is read again just before each write, so changes made in Obsidian win.
- The old version goes to `data/obsidian-backups`, and the new file replaces it in one step.
- If the write fails, the suggestion stays undecided and the page says why.

## In DM Focus

- **NPC card:** their faction, and how it regards each player character: the name, the total and the latest reason.
- **Character card:** their standing with every faction where they have a history, plus any secret deeds.
- **Faction card:** every player character.
- **Found out:** a button beside a secret deed. It shows the points, which can be changed, updates the note, and can be undone like other table actions.
- With secrets hidden, all of this is hidden.

Only the built plugin was found, not its source. The change is a small, marked addition to the built file, with the current version backed up first. Rebuilding from the original source later would drop it unless it is added there too.

## Testing

- Reading and writing the note: a round trip changes nothing, unknown text survives, a broken line is reported, and an edit made meanwhile is kept.
- Points: every boundary between names, the limits at -10 and +10, secret deeds left out until found out, and the same total in tablescribe and DM Focus.
- Audit: accepting, finding out and correcting each leave one bullet with the right before and after, earlier points and reasons are unchanged, and undo removes only the last one.
- Suggestions: made-up lines, characters and factions are dropped, and no secret is in what is sent.
- Faction notes: the section is added once, and the rest of the file is byte for byte the same.
- Everything is tried on a copy of the vault before the real one.
- By eye in Obsidian: cards, found out, undo, and secrets hidden, including the embedded section in reading view and live preview. If a secret shows there, that is fixed before release.

## Left to the builder

File and function names, the wording on the page, and the order suggestions are listed in.
