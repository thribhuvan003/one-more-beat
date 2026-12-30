# Model card

**What it does.** Every 20 ms it says whether an English caller is speaking and whether they have finished, with or without the bot's last question.

**Size.** 954,370 weights in the audio part. 1.8 MB with the question part and 12,000 word vectors, in 8 bits.

**Learned from.** 64,191 English clips from Pipecat's Smart Turn v3.2 training set (CC BY 4.0), with 1,576 more held out. The question part also learned from 1,239 answers by Harper Valley training callers (CC BY 4.0). Trained on four processor cores.

**Tested on**

| Test | Result |
| --- | --- |
| Held-out Pipecat clips, finished ranked above unfinished | 0.953 wideband, 0.947 phone line |
| LiveKit eot-bench, English, run once | 22.8% of pauses cut into at 600 ms, 50.4% at 300 ms |
| Difference from Smart Turn v3.2 there, 95% range | -1.9 to 1.7 points at 600 ms, -0.2 to 7.1 at 300 ms |
| Smart Turn's own 7,819 English test clips | 84.5% right, against 93.1% for Smart Turn v3.2 int8 |
| Harper Valley development calls | [practice-arms.txt](evaluation/practice-arms.txt), [practice-page.txt](evaluation/practice-page.txt). Provisional: the pause labels did not pass a listening check (of 40, 24 right, 4 wrong, 12 unsure) |

**Not tested.** Harper Valley test calls are still sealed. Other languages, noisy rooms and real customers are untested.

**Please don't** use it to identify speakers or as the only judge in calls where being cut off could harm someone.
