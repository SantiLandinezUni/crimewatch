# CrimeWatch — Report outline and page budget

Owner: Hamza Almadi · Draft v1, 3 Nov 2026 · Branch `hamza/business`

The course guidelines require a PDF of **10–15 pages** with a fixed section list.
This outline budgets **14.0 pages**, leaving roughly one page of slack for figures
that grow during layout. Every section names its owner, the rubric criterion it
protects, and the figures or tables it needs from `results/`.

If a section runs long, cut from Methodology before cutting from Problem/Business
or Evaluation: those two carry 3.0 of the 10 rubric points between them.

---

## Page budget at a glance

| # | Section | Pages | Owner | Rubric criterion (points) |
|---|---------|------:|-------|---------------------------|
| — | Title page + contents | 0.5 | Hamza | — |
| 1 | Executive summary | 0.5 | Hamza | 7 Report (0.5) |
| 2 | Problem, users and business value | 2.5 | Hamza | **1 Business (1.5)**, 2 Originality (0.5) |
| 3 | Data | 1.75 | Carla | **3 Data (1.5)** |
| 4 | Methodology | 2.5 | Fede / Massimo / Sofia | **4 Methodology (2.0)** |
| 5 | Experiments and results | 2.25 | Fede + Carla | **5 Evaluation (1.5)** |
| 6 | Prototype | 1.0 | Santi | **6 Prototype & code (1.5)** |
| 7 | Responsible AI | 1.25 | Hamza | 1 Business (1.5) |
| 8 | Conclusions and next steps | 0.5 | Hamza | 7 Report (0.5) |
| 9 | Contribution table | 0.5 | Hamza | Rules (individual grade adjustment) |
| 10 | Declaration of AI-assistant use | 0.25 | All | Rules |
| — | References | 0.5 | Hamza | 4 Methodology (citations) |
| | **Total** | **14.0** | | |

---

## 1. Executive summary — 0.5 pages · Hamza

Written **last**, after the results freeze on 19 Nov.

- One paragraph on the problem and the user.
- One paragraph on what we built: a baseline plus N deep models on UCF-Crime, and a
  Streamlit dashboard that ranks clips for review.
- One paragraph with the headline numbers (best model, test ROC-AUC with its 95 % CI,
  recall on the crime class at the chosen operating point).
- One sentence on the main limitation.

No figures. No number appears here that is not also in section 5.

## 2. Problem, users and business value — 2.5 pages · Hamza

Drawn from `docs/business_case.md`. The longest non-technical section, because it is
worth 1.5 points on its own and the guidelines say the business side is
"equally important" to the technical part.

**2.1 The operator problem (0.5 p).** Control rooms have more cameras than attention.
Peer-reviewed evidence on how much CCTV operators actually catch. Why this is a
*triage* problem, not a detection-accuracy problem.

**2.2 Who the user is (0.25 p).** Shopping-centre security operators and the centre
manager who signs the contract. What their day looks like; what "good" means to them.

**2.3 Market and impact (0.75 p).** Cost of retail crime in Europe; size and growth of
the video-analytics market; the Spanish shopping-centre estate as our beachhead.
Every figure carries a source and a year.

**2.4 Competitive landscape and what is ours (0.5 p).** Incumbent VMS analytics vs the
new AI entrants (Veesion and similar). Our differentiation: multi-class event
detection rather than shoplifting gestures only, ranked review rather than real-time
alerting, face blurring by default, frame-level evaluation.
*This subsection carries criterion 2 (Originality), so it must be explicit about what
we claim as ours.*

**2.5 Business model (0.5 p).** Annual licence per site, tiered by camera count.
Pricing hypothesis benchmarked against published VMS list prices, unit economics,
go-to-market via a pilot with one centre group, and the KPIs the pilot would report.

**Figures/tables needed:** one market-size chart (optional, can be a table),
one competitor comparison table. Both can be built before any model result exists.

## 3. Data — 1.75 pages · Carla

From `docs/data_section.md` and `notebooks/01_eda.ipynb`.

- Source, licence and citation for UCF-Crime; why not a Kaggle copy (guideline rule).
- Size, classes, counts per split, class balance for both tasks.
- Duration, resolution and fps distributions.
- **The crime-coverage figure**: what fraction of each annotated test video is actually
  the crime. This quantifies the weak-label problem and justifies the MIL framing, so
  it earns its space.
- Lighting and quality proxies.
- Preprocessing: 2 fps, 224×224, 16-frame segments, ImageNet normalisation, and why.
- Known issues and how they limit conclusions.

**Figures:** class counts, duration distribution, crime-coverage histogram, UMAP of
mean features. Any frame shown goes through `blur_faces(strict=True)`.

## 4. Methodology — 2.5 pages · Fede, Massimo, Sofia

Roughly 0.8 pages each. Criterion 4 asks explicitly for a **justified** choice of
architecture, loss, optimiser and hyperparameters, so each model gets the same
four-part treatment rather than a prose description.

- **Splits and evaluation protocol (Fede, 0.4 p).** Validation carved from official
  train, stratified, split by video, seed 42. The rule that test is touched once.
- **Baseline (Fede, 0.4 p).** Frozen ResNet-18 features + logistic regression, and why
  a frozen-feature baseline is the fair reference point.
- **Frame-level CNN (Massimo, 0.6 p).** Backbone, transfer-learning schedule, loss with
  `pos_weight`, optimiser, augmentation choices justified for CCTV. The noisy-label
  problem and how aggregation addresses it.
- **Temporal models (Sofia, 0.6 p).** CNN-LSTM over cached features; R(2+1)D-18 if the
  cluster allows. Why motion should beat single frames.
- **MIL (Fede, 0.5 p, stretch).** Bags of 32 segments, ranking loss, why it fits weak
  labels. Cut this subsection if MIL does not produce a validation result by 16 Nov.

**Figure:** one pipeline diagram covering all models. Worth making well — it carries
the reader through the whole technical story.

## 5. Experiments and results — 2.25 pages · Fede (results) + Carla (error analysis)

- Validation strategy restated in two sentences; the no-leakage argument.
- **The comparison table** from `results/comparison_table.csv`: every model, video-level
  ROC-AUC with bootstrap 95 % CI, PR-AUC, F1, recall on crime, frame-level AUC.
  Macro-F1 column for 14-class models.
- Operating-point discussion: why we pick a recall-weighted threshold on validation
  rather than max accuracy, in the client's terms.
- Error analysis: which crime classes are missed, what triggers false positives on
  normal videos, whether errors correlate with duration or brightness.
- Honest limitations: 290 test videos, weak labels, class imbalance.

**Figures:** overlaid ROC curves, AUC bar chart with CIs, per-class recall,
2–3 segment-timeline plots against ground-truth intervals.

## 6. Prototype — 1.0 page · Santi

What the dashboard does, who uses it and how, with 2–3 blurred screenshots from
`results/figures/app_*.png`. One short paragraph on the architecture (features →
model → segment scores → ranking) and the runtime on a laptop. One paragraph on how
to run it from a fresh clone, pointing at the README.

## 7. Responsible AI — 1.25 pages · Hamza

From `docs/responsible_ai.md` (Prompt 2, week 2).

- Regulatory position: EU AI Act, why we do no biometric identification or emotion
  recognition, and an honest reading of where retail security event detection sits.
- GDPR and Spanish CCTV rules; how face blurring, no identity and human review support
  data minimisation.
- Dataset bias: where UCF-Crime footage comes from and what that means for a Spanish
  centre.
- Risks and mitigations: false positives, automation bias, misuse, drift.
- Evaluation limitations, cross-referenced to section 5 rather than repeated.

## 8. Conclusions and next steps — 0.5 pages · Hamza

What we set out to do, what the numbers support, what they do not. Three or four
concrete next steps, each tied to something we actually hit: more data for the weak
classes, temporal annotations for training, a real pilot to measure review time.

## 9. Contribution table — 0.5 pages · Hamza

Member, what they built, which files and PRs. Generated from `git log` plus the
ownership list in `CLAUDE.md`, then confirmed by each person before submission.
The guidelines say the professor may adjust individual grades using this table,
so it must be accurate rather than generous.

## 10. Declaration of AI-assistant use — 0.25 pages · All

Written together at the end: which assistants, for what (code generation, drafting,
research), what we verified ourselves, and the statement that every member can
explain their own code.

## References — 0.5 pages

Sultani et al. 2018 (dataset), torchvision pretrained weights, RTFM features if used,
OpenCV YuNet model, every market and legal source cited in sections 2 and 7.

---

## Writing rules for everyone

1. **Numbers come from files, not memory.** Any figure in the text must match
   `results/<model>/metrics.json`. Hamza checks every one during assembly (Prompt 3).
2. **Every external source gets a link and a year.** If a claim cannot be sourced, it
   is cut or labelled an assumption. Invented statistics are the fastest way to lose
   credibility in Q&A.
3. **Figures carry titles, axis labels and captions**, and are referenced by number in
   the text. Produced through `crimewatch.viz` at dpi 150.
4. **No raw footage anywhere** — frames pass through `blur_faces` first.
5. **Write your own subsection.** You present it and you answer questions on it.
6. Draft in markdown in `docs/`, assembled into the Google Doc on 19–23 Nov.

## Deadlines

| Date | What |
|------|------|
| Mon 9 Nov | Foundations merged; business case and outline done |
| Mon 16 Nov | Go/no-go on MIL, 14-class, 3D CNN |
| Thu 19 Nov | **Results freeze** — no new experiments; report assembly starts |
| Sun 22 Nov | Full report and slides review by the whole team |
| Tue 24 Nov | Report PDF + slides + code ZIP on Blackboard |
| 30 Nov / 3 Dec | Presentations, 10 min + 2 min Q&A |
