# Evaluation

Status: **First real run measured** on one 85-minute session, including the summary comparison.

## What is measured

`tablescribe eval <session> --gold <file>` scores a session against hand-labeled lines. Each predicted segment counts once, scored against the gold line it overlaps most in time.

- Person accuracy: correct person labels over all scored segments. "Unclear" counts as not correct.
- Role accuracy: correct roles over scored segments that have a gold role.
- Wrong rate: segments labeled confidently but wrongly. This is the number that matters most, because a wrong label misleads and an "unclear" does not.
- Unclear rate: segments left as unknown, crosstalk or unclear.
- Lines answered in review are human answers, not "unclear". A line answered as several people (crosstalk-confirmed) is correct when the gold person is `crosstalk` or one of the people named, otherwise wrong. A line answered as a guest is correct when the gold person is `guest`, otherwise wrong.
- Name fixes: glossary names present in the gold text that also appear in the output.

Gold lines come from `tablescribe gold`: I labeled every line of a 6-minute stretch by ear, blind. It shows only the words, never the tool's guess, so the answer key is not anchored on the output being scored. Each line gets a person (or crosstalk, guest, nobody, or "?" for can't tell) and a role. Lines marked "?" are not scored. `review.json` is not used as gold, because review only visits lines the tool flagged and shows its guess first.

## Method

1. Run `tablescribe batch` overnight on the old recordings.
2. Name voices once with `tablescribe name` until every table member has at least 5 clips and unknown speech is 20% or less.
3. Label one stretch of that session blind with `tablescribe gold`.
4. Score that session with `tablescribe eval`.
5. Summary comparison: run my session-summary skill on one old session twice, once on the plain transcript and once on the labeled one, and count the "Needs your call" questions about who said something.

## Results

| Measure | Result |
|---|---|
| Sessions processed | 1 (85 minutes, 7 people, one phone mid-table) |
| Total run time | About 2.5 h for the 85-minute recording |
| Person accuracy | 46% (36 of 78 lines); 39% (41 of 104) before the split-word fix |
| Role accuracy | 58% of lines with a gold role (53% before the split-word fix, 51% before the role-prompt fix) |
| Wrong rate | 8% (6 of 78); 9% (9 of 104) before |
| Unclear rate | 46% (36 of 78); 52% (54 of 104) before |
| One-speaker speech, by time | 92% right, 4% wrong, 4% no name (before: 89%, 3%, 8%) |
| Name fixes | 3 (4 before; fewer, longer lines are counted) |
| Attribution questions, summary without labels | 5 of 18 questions; none points to a line |
| Attribution questions, summary with labels | 5 of 15 questions; all 5 point to a timestamped line |
| Confident wrong attributions in the summary | Without labels: 1. With labels: 0 (of the 4 cases where the two disagreed) |

Gold stretch: 104 lines, of which 22 were two or more people talking at once. The fix joins split lines, so the same stretch is now 78 scored lines; the by-time row compares the two directly.

### The split-word bug

The tool gave each word to whoever was speaking at the word's midpoint. The transcriber often starts the first word after a pause too early, so that midpoint fell in the silence, and the word became its own line with no speaker. Now such a word goes to the turn it overlaps most, or to one within 0.3 s.

| | Session A | Session B (scored above) |
|---|---|---|
| Lines | 2,214 to 1,491 | 1,867 to 1,297 |
| Lines with no name | 921 to 330 | 579 to 199 |
| Unknown speech, by time | 16.6% to 8.0% | 9.0% to 4.0% |

I had blamed these lines on short interjections. That was mostly wrong: many were the first word or two of a normal sentence. I found it only because by-ear review showed the same words on neighboring lines.

### What the numbers said before that fix

These points describe the first scoring run. Since the fix, the tool names one person on 42 lines and is right on 36 (86%). Of the 36 unclear lines, 24 carry a crosstalk flag (14 of those really were crosstalk), so overlapping speech is now the main gap.

- **When the tool names a speaker, it is usually right.** It named one person on 50 lines and was right on 41 (82%). Of the 9 misses, 5 were crosstalk lines where it named one of the people talking; 4 named the wrong person.
- **Most lost accuracy is the tool declining to guess, not guessing wrong.** Of the 54 unclear lines, 27 had no matched voice at all (25 of them were one clear speaker), and 27 carried a crosstalk flag (15 of those really were crosstalk).
- **Short lines were the main gap, not the voice library** (later traced largely to the split-word bug)**.** I expected more named clips to fix the unmatched lines, so I ran another naming round (24 clips; every person reached at least 8) and re-scored the same stretch. It changed 61 lines elsewhere in the session and none of the scores: 22 of the 25 unmatched one-speaker lines in the stretch are under 1.5 seconds, too short to get a voiceprint, and most have no speaker turn from the separation step either. Lines of 1.5 s or longer: 55% right, 7% wrong, 37% unclear. Shorter lines: 20% right, 10% wrong, 68% unclear. Naming rounds never offer lines from the answer key, so a re-score is not graded on its own training.
- **Guessing short lines from their neighbors was tested and rejected.** Taking the nearest neighbor's speaker would get about 13 of those 25 lines right and 8 wrong. Short lines are often one person interjecting between two lines of someone else, so the guess raises the wrong rate, which is the number that matters most.
- **Roles follow speakers.** A line with no matched voice gets no role, so most role misses (17 in-character lines with no role) are the same unmatched-voice lines. The other common miss was DM narration labeled out of character (7 lines).
- A scoring bug was found on this run and fixed: a line flagged as unsure of its *role* was counted as unsure of its *person*. Fixing it raised person accuracy from 34% to 39% and the wrong rate from 5% to 9%, because it exposed calls the bug had hidden. The numbers above are after the fix.

### Summary comparison

I ran my session-summary skill twice on the same session, with the same model and the same locked-down headless call (no tools, no vault). The only differences were the transcript (plain timestamps and words, or the labeled output) and, for the labeled run, the skill's short section on how to read the labels.

- **Same number of "who said this?" questions (5 each), but different questions.** Without labels, the summary asked things the labels answer: who examined an NPC, who opened a door, who caught whom. With labels, it asked about specific lines where the label looked wrong, each with a timestamp to check by ear. Two of those five were real label errors I had already noticed.
- **The two summaries disagreed on who did something in 4 places.** I judged each one:
  - With labels, the summary was right on 3. The plain summary had asked about 2 of those and got 1 wrong outright: it credited an item to the wrong character, stated as fact.
  - The plain summary was right on the 4th. There, the label was wrong, and the labeled summary flagged it as a question instead of repeating it.
- **So the labels did not cut the number of questions. They cut wrong facts, and they turned vague questions into checkable ones.** That matters more for notes I keep, because a confident wrong fact is the error I would not catch.
- This is one session and four disagreements, so it is a direction, not a rate.

## Earlier evidence

The spike results (91% on 35 single-speaker clips; 31 of 31 confident calls right) are in `docs/decisions.md`. They come from 48 clips of a 20-minute excerpt, not from full sessions, so they are a reason to build this and not a result for the finished tool.

## Second session, and cutting lines

A second 6-minute stretch, from a different session, was labeled by ear after lines were cut where the voice changes. None of the cutting settings came from this session. Of its 117 clips, 56 had several people, 54 had one person, and 7 could not be told.

| Same 54 one-person clips | Before cutting | After cutting |
|---|---|---|
| Right name | 28 (52%) | 37 (69%) |
| Right name and not flagged | 15 | 25 |

Nine clips went from wrong to right and none the other way. Of the 15 cut lines in the stretch, 14 really were shared.

The clips were the lines as cut, which favors the cut version a little. Scored per line, as above, the cut version is right on 23% of lines, wrong on 21% and unclear on 56%. A clip with several people can never count as right, so this session's ceiling is low. When the tool named one person it was right 52% of the time, against 86% in the first session: most of the misses are lines where a second person was also talking and nothing flagged it.

## Settling open lines from the conversation

The voices left about a third of the lines open. A last step reads the conversation together with how well each voice fits, and names a line only when it is sure enough. Averages of three runs on the same two stretches:

| Lines | First session, before | After | Second session, before | After |
|---|---|---|---|---|
| Right person | 65% | 80% | 55% | 65% |
| Left unsure | 31% | 15% | 35% | 22% |
| Wrong person | 4% | 6% | 9% | 12% |

It names more lines and gets a few more wrong. The rules were chosen on these same lines, so this is a best case until a third session is scored. What was tried and dropped is in [decisions.md](decisions.md).
