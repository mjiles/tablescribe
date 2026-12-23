# Spike: more accuracy without more labeling

Question: what can the information already on disk add, with nobody labeling anything new? The three ideas marked "Build" are now built; the last section has the finished result.

Tested on the two answer keys (214 clips that could be told, 136 with one person). Neither key ever taught a voice. Anything with a setting to fit was fitted on one key and scored on the other.

## Where the errors are

For a clip with one person and at least a second of sound, the voice match is already right 91% of the time (100 of 110). The losses are elsewhere: lines where a second person also talks, and lines under a second, which today borrow a neighbor's name.

## What was tried

| Idea | Result | Verdict |
|---|---|---|
| Learn each session's voices from its own clear lines | 91% to 93% at best | Within noise (2 clips) |
| Learn from the other 21 recordings | 91% to 89-90% | No |
| Remove how voices vary by session | 89-92% | No |
| Match very short lines by their own sound, with 0.2 s of padding | 7 of 26 to 18 of 26 | Build |
| Measure how long a second voice is active, instead of a yes/no flag | ranking score 0.70-0.72 to 0.81-0.84 | Build, with the next one |
| Ask Claude, from the text, which lines hold several people | catches 45-55%, false alarms 2-4% (the flag: 66-73%, 26-28%) | Build |
| Ask Claude, from the text alone, who is speaking | 53% right | No, except as a check: when it also saw the voice match and was at least 80 sure, it was right on 76 of 76 |

Short clips were also checked on 260 pieces cut from clear lines in other recordings: 85% right with 0.7 s of sound, 64% with 0.4 s, and 95% with 0.7 s when one voice led clearly.

## Together

Each clip counts as right (one name, correct, or correctly called several people), wrong, or left unsure.

| | Right | Wrong | Unsure |
|---|---|---|---|
| Harder session, today | 23% | 21% | 56% |
| Harder session, combined | 57% | 18% | 25% |
| Easier session, today | 47% | 7% | 46% |
| Easier session, combined | 70% | 13% | 16% |

Part of the gain is that today's flag only says "unsure", while the combined version says "several people". Wrong labels rose on the easier session, so the cutoffs need care. Two sessions of six minutes each are a small test.

## As built

The finished version is more cautious than the spike and asks Claude once per line, not twice. A line is called "several people" at a 70% chance or more and marked "maybe" from 30%. Very short lines are named only when one voice is clearly ahead; otherwise nobody is named.

| | Right | Wrong | Unsure |
|---|---|---|---|
| Harder session, before | 23% | 21% | 56% |
| Harder session, built | 55% | 11% | 35% |
| Easier session, before | 47% | 7% | 46% |
| Easier session, built | 63% | 8% | 29% |

On the easier session wrong clips went from 7 to 8 of 104. Counted per line, as in evaluation.md, wrong went from 8% to 5% there. The final weights were fitted on both keys and the cutoffs were picked by looking at both, so expect somewhat less on a new session. Fitted on one key and scored on the other, with the same cutoffs, the results were 49% right and 17% wrong on the harder session, and 63% right and 8% wrong on the easier one.
