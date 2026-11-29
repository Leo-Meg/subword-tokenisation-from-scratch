# Subword tokenisation, written by hand

Byte Pair Encoding and WordPiece implemented from scratch, with no dependencies, then put to the test.

**Léo Mégret**  
MSc Computational Linguistics, Université Paris Cité

> **Repository status** — step 3 of 4.

---

## Why this repository

A language model does not receive text, it receives a sequence of integers.
Whatever the tokeniser throws away, the model cannot recover afterwards.

This is the part of the processing chain I learned the most from in my first
Master's year, and I take it up here by writing it by hand. A tokeniser called
from a library is not a tokeniser you understand.

The question I am really after, behind the algorithm, is a linguist's one. Does
this system treat all languages equally.

---

## Steps

| | Step | Modules | Tests | Detailed note (French) |
|---|---|---|---:|---|
| **1** | Byte Pair Encoding written by hand | `src/bpe.py` | 15 | [`byte-pair-encoding`](notes/byte-pair-encoding.md) |
| **2** | WordPiece, and why the merge criterion changes everything | `src/wordpiece.py` | 12 | [`wordpiece`](notes/wordpiece.md) |
| **3** | Measuring a tokeniser: fertility, compression, cost | `src/evaluation.py` | 13 | [`evaluer-un-tokeniseur`](notes/evaluer-un-tokeniseur.md) |

**40** tests in total.

---

## What each step found

**1. Byte Pair Encoding written by hand**  
With no dictionary and no annotation, BPE recovers morphemes. The first merges learned on a French corpus are the plural `s`, then `e`, `es`, `en`, `ent`.

**2. WordPiece, and why the merge criterion changes everything**  
Same corpus, same vocabulary size, one line of difference in the criterion: the Jaccard overlap between the two vocabularies is 0.18.

**3. Measuring a tokeniser: fertility, compression, cost**  
The gain per added token falls as the vocabulary grows — 0.0085 then 0.0061 — so vocabulary size is an economic decision, not a technical one.

---

## Running it

```bash
python -m src.evaluation

python -m tests.test_bpe
python -m tests.test_wordpiece
python -m tests.test_evaluation
```

---

## How I work

**Nothing to download.** The corpus is written into the code. All of my
Master's notebooks began with a `wget` to a university server or a Google Drive
mount. Two years later, half of them no longer run.

**Nothing is claimed without a measurement.** Every figure in this file
corresponds to a command you can re-run.

**Mistakes in my coursework are quoted, not erased.** Where a result I handed in
was wrong or incomplete, I say so and give the correct one.

**Negative results stay.** When an experiment shows the opposite of what I
expected, I write down what I found.

**The code is commented in French**, because that is the language I thought it
out in. The documentation is in English and in French.

---

*Français : [README_FR.md](README_FR.md)*
