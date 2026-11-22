# Declaration of AI-assistant use — template

Owner: Hamza to assemble · **Everyone fills in their own row and paragraph** ·
Draft v2, 22 Nov 2026 — Hamza's row partial (report drafting still to be described); five rows outstanding

This becomes section 10 of the report, about 0.25 pages. Fill it in at the 22 Nov
review, when the work is done and we can describe it accurately.

> **Fill this in honestly and specifically.** The professor knows the course involved
> Claude Code — it's in the project plan. A vague declaration reads worse than a
> detailed one, and the Q&A is where a mismatch would show: anyone who can't explain
> their own code has a problem the declaration cannot fix. Specific and verifiable beats
> minimal.

---

## Draft text for the report

*Replace the bracketed parts. Keep it to two short paragraphs plus the table.*

We used AI assistants throughout this project, primarily **Claude Code** for
implementation and **[other tools used]** for **[what]**. A shared `CLAUDE.md` in the
repository set common rules for every team member's sessions, covering file ownership,
the no-leakage data rules, the results format and the requirement that no result or
citation be invented.

Every member wrote or directed the code for their own files, read the diff before
committing it, and can explain it. All numerical results come from code we ran
ourselves; no figure in this report was produced by an assistant without being computed
from `results/`. External sources were opened and checked by a member of the team before
being cited, and claims we could not verify are marked as assumptions or omitted. The
table below records what each of us used an assistant for.

| Member | Used an assistant for | Verified how |
|---|---|---|
| Santiago Landínez | *[e.g. repo skeleton, frame extraction and feature caching, cluster job scripts, Streamlit app]* | *[e.g. ran pytest, inspected outputs, reproduced from fresh clone]* |
| Federico Mendez | *[e.g. splits, metrics module, baseline model]* | *[e.g. unit tests with synthetic data, checked a perfect scorer gives AUC 1.0]* |
| Massimo Vitale | *[e.g. dataset classes, CNN training loop]* | *[e.g. verified shapes and labels, checked no test videos in train]* |
| Sofia Paparo | *[e.g. CNN-LSTM and 3D CNN implementations]* | *[e.g. overfit test on tiny data, checked loss decreases]* |
| Carla Palmes | *[e.g. face-blur utility, plotting style, EDA, error analysis]* | *[e.g. tested blurring on synthetic images, read every figure against the data]* |
| Hamza Almadi | Market and competitor research for the business case; checking EU AI Act, GDPR and Spanish LOPDGDD article numbers against the official texts; generating the results figure; building the slide deck with `pptxgenjs`; cross-checking every number in my sections against `results/*/metrics.json` and `comparison_table.csv`. **Report drafting: still to be described — see note.** | Opened and read every cited source myself, and dropped the "95 % after 22 minutes" statistic when it could not be traced. Took every model number from `results/` rather than from the assistant. Found and corrected two errors it introduced: reporting the model with the best *test* score rather than the one our protocol selects on validation, and conflating the binary model's 76 % recall on Shoplifting with the 14-class model's F1 of 0.000 on the same class |

---

## Notes for whoever assembles this

**What to include.** Which assistant, what it was used for, and how the output was
checked. One line each is enough.

**What not to do.** Don't understate it — "we used AI for minor assistance" when the
repository contains a `CLAUDE.md` written for six people is worse than saying nothing.
Don't overstate it either; claiming you wrote something you didn't is the version that
actually costs marks in Q&A.

**Two things worth mentioning if they're true**, because they show judgement rather than
just usage:

- The shared `CLAUDE.md` instructed assistants never to invent results, numbers or
  citations, and to say when something had not been run.
- We dropped a widely cited industry statistic (CCTV operators "missing 95 % of activity
  after 22 minutes") because we traced it and could not verify the original source, and
  replaced it with a peer-reviewed study. Similarly, three figures in the business case
  are marked "no source found" rather than estimated.

Those two points are the difference between a declaration that reads as a disclosure and
one that reads as part of the methodology.

---

## Outstanding

**Hamza — report drafting.** The row above covers research, legal checking, figures and the
deck. It does not yet describe how sections 1, 2, 7, 8 and 9 were drafted, because those
sections are being revised before submission. Complete that cell once they are final, and
state the split accurately: what the assistant drafted, and what was rewritten.
