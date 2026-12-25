# R5: phrase bank

Code: `voicegate/eval/rev_r5_phrases.py`.

## What was run

Question: how hard is the phrase to guess, and how much can an observer learn?

There are two banks, analysed separately.
- **Corpus bank.** `data/processed/phrases.jsonl`: 30 phrases per owner, cut from the owner's held-out read speech. It is
  used in all experiments, and it is the only bank with owner recordings. It has 70 test owners (2,100 phrases) and 40 dev
  owners (1,200).
- **Generated bank.** `data/processed/phrases_generated.json`: 200 dev and 200 test phrases written by the LLM.

Text is normalised with `data/textnorm.normalize`, and content scores come from `gate/content.content_score`, the gate's
own function.

The parts:
- **a.** Bank statistics.
- **b.** Overlap between phrases of one owner (or within one generated split).
- **c.** Guessing odds in closed form.
- **d.** End to end with the frozen gate, on all 11,200 T2 and T3 attack trials, 5 seeds:
  - the clone replies with a random **other** phrase of the owner (this is R3b);
  - the clone replies with a **uniform guess** from the owner's 30 phrases (correct with probability 1/30);
  - each at 0 s and at the clone's E3 delay (ASR plus measured synthesis time).
- **e.** An observer who heard k earlier challenges: Monte Carlo, seed 0, 14,000 draws per k and mode.
- **f.** Bank lifetime.

**Measured:** text statistics, content scores of text pairs, and the gate outcomes from cached scores. **Assumed:** the
attacker knows the bank, uniform guessing, and tasks per day. **Simulated:** the observer draws.

## a. Bank statistics

| Bank | Phrases | Unique texts | Words per phrase (mean, min to max) | Vocabulary | Repeats within owner | Texts shared between owners |
|---|---|---|---|---|---|---|
| Corpus, test | 2,100 | 2,036 | 6.57, 4 to 11 | 3,270 | 0 | 53 |
| Corpus, test, LibriSpeech | 1,200 | 1,200 | 6.65, 4 to 11 | 2,429 | 0 | 0 |
| Corpus, test, VCTK | 900 | 836 | 6.47, 4 to 10 | 1,455 | 0 | 53 |
| Corpus, dev | 1,200 | 1,175 | 6.54, 4 to 10 | 2,198 | 0 | 23 |
| Generated, dev | 200 | 200 | 5.50, 5 to 7 | 586 | 0 | n/a |
| Generated, test | 200 | 200 | 5.52, 5 to 7 | 585 | 0 | n/a |

VCTK speakers read the same prompt texts, so 53 VCTK phrase texts occur for more than one test owner. A recording of one
VCTK owner can therefore hold the text of a challenge phrase of another owner.

## b. Overlap within an owner

| Bank | Pairs with a common word | Mean Jaccard (word sets) | Wrong phrase content score >= 0.5 / 0.7 / 0.9 |
|---|---|---|---|
| Corpus, test (60,900 ordered pairs) | 34.8% | 0.035 | 0.033% (20) / 0 / 0 |
| Corpus, dev (34,800) | 35.0% | 0.035 | 0.032% (11) / 0 / 0 |
| Generated, dev (39,800) | 17.5% | 0.019 | 0.106% (42) / 0.010% (4) / 0 |
| Generated, test (39,800) | 17.2% | 0.018 | 0.050% (20) / 0.015% (6) / 0 |

The content score is computed on text: the other phrase is used as the reply to the challenge phrase. A wrong phrase almost
never reaches a high content score. Every pair is in `pairs.csv.gz`.

## c. Guessing odds when the attacker knows the bank

Uniform choice from N phrases (`table_guessing.csv`). The policy allows 2 attempts at T2 and T3, and needs 2 passes in at
most 3 attempts at T3+.

| N | Bits (log2 N) | 1 try | 2 tries | 3 tries | T3+ (2 correct of 3) |
|---|---|---|---|---|---|
| 30 | 4.91 | 3.33% | 6.67% (used removed) / 6.56% (reuse) | 10.0% / 9.67% | 0.33% |
| 200 | 7.64 | 0.50% | 1.00% / 0.997% | 1.50% / 1.49% | 0.0075% |
| 1,000 | 9.97 | 0.10% | 0.20% | 0.30% | 0.0003% |
| 10,000 | 13.29 | 0.010% | 0.020% | 0.030% | 3e-8 |

These bits describe a uniform choice from a bank of size N. The word-level entropy of English sentences is a different
quantity, and it does not describe the security of a small bank.

## d. End to end (frozen gate, seed 0, k/n, mean over 5 seeds in brackets)

| Reply | T2 | T3 |
|---|---|---|
| Other phrase, 0 s | 0.55% 31/5,600 (0.54%) | 0.00% 0/5,600 (0.007%) |
| Other phrase, E3 delay | 0.46% 26/5,600 (0.46%) | 0.00% 0/5,600 (0.00%) |
| Guess 1 in 30, 0 s | 2.68% 150/5,600 (2.66%) | 0.66% 37/5,600 (0.54%) |
| Guess 1 in 30, E3 delay | 0.52% 29/5,600 (0.50%) | 0.00% 0/5,600 (0.00%) |

For comparison, the correct phrase at 0 s (R3a) gives 42.0% at T2 and 22.9% at T3. Per cloner, per effective tier and with
intervals, see `table.csv`. With a 30-phrase bank, guessing raises the T3 success of a 0 s attacker from 0 to 0.66%. That
is above the 0.1% target.

## e. Observer who heard k earlier challenges of this owner (corpus test bank, 30 per owner)

| k heard | Next phrase already heard: reuse | Next already heard: no reuse | Share of next phrase's words already heard: reuse | No reuse |
|---|---|---|---|---|
| 1 | 3.2% (closed form 3.3%) | 0 | 9.5% | 6.6% |
| 5 | 15.7% (closed form 15.6%) | 0 | 32.9% | 21.4% |
| 10 | 28.8% | 0 | 49.1% | 30.6% |
| 20 | 49.2% | 0 | 67.2% | 40.2% |
| 29 | 62.7% | 0 | 77.2% | 45.4% |

"Reuse" means the next challenge is drawn from all 30 phrases again. "No reuse" means phrases are never repeated for this
owner. Without reuse, an observer still knows almost half the words of the next phrase after 29 challenges. Several phrases
are cut from the same held-out utterance, and common words recur.

## f. Bank lifetime

days = N / (challenges per task x tasks per day). The rates are measured on the corpus protocol:

| Rate source | Challenges per task |
|---|---|
| E3, all tasks | 0.941 |
| R2, no window, T2 tasks | 1.077 |
| R2, 300 s window, T2 tasks | 0.451 |
| R2, 300 s window with trustfar 0.1, T2 tasks | 0.681 |

| N | 10 tasks/day | 20 tasks/day | 50 tasks/day |
|---|---|---|---|
| 30 (E3 rate) | 3.2 days | 1.6 days | 0.64 days |
| 200 (E3 rate) | 21 days | 11 days | 4.3 days |

The full table is in `table_lifetime.csv`.

The current code raises `RuntimeError("phrase bank exhausted for <owner>")` in `gate/challenge.py` (`PhraseBank.sample`)
when an owner's bank is used up. In the experiments, each trial forks its own sampler, so exhaustion never occurs there. A
deployed gate with one long-lived sampler would stop issuing challenges after the days above. Because the gate fails
closed, the owner would then be denied above T1.
