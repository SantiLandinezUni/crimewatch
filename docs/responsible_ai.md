<!--
Draft v2, Hamza, 18 Nov 2026. Branch hamza/responsible-ai.
Report Section 7 "Responsible AI" (1.25 pages, docs/report_outline.md).
Legal citations checked against the official text or the regulator's own guidance, not paraphrased.
Dataset statistics cross-referenced to Carla's docs/data_section.md and notebooks/01_eda.ipynb.
Model numbers from results/cnn_resnet18_binary/metrics.json and results/cnn_efficientnet_b0_binary/metrics.json.
Items marked [PENDING] wait on Carla's error analysis (branch carla/error-analysis).
-->

# 7. Responsible AI

> **We are not lawyers.** This section states our design decisions and the rules we
> believe apply to them. It is not a legal opinion.

## 7.1 Where CrimeWatch sits under the EU AI Act

**What we do not do.** Regulation (EU) 2024/1689 prohibits a specific list of practices
in Article 5. Four are worth naming because a CCTV product could plausibly drift into
each, and our design rules them out.

| Prohibited practice (Art. 5) | Our position |
|---|---|
| Real-time remote biometric identification in publicly accessible spaces for law enforcement, with narrow exceptions | We never identify anyone. No face recognition, no templates, no watchlists. |
| Emotion recognition in workplace and education settings | We classify events, not affective states. |
| Biometric categorisation inferring sensitive attributes | We output one score per 8-second segment. We infer no attribute of any person. |
| Assessing the risk of an individual committing a criminal offence based solely on profiling or personality traits | We score **footage**, never a person. The system has no concept of an individual, no identity and no linkage across clips. |

Article 5 has applied since 2 February 2025.
([European Commission AI Act Service Desk](https://ai-act-service-desk.ec.europa.eu/en/ai-act/faq/what-systems-are-prohibited-under-article-5-ai-act-eg-social-scoring-emotion-recognition);
[Bundesnetzagentur](https://www.bundesnetzagentur.de/EN/Areas/Digitalisation/AI/08_ProhibitedPractices/start.html))

The fourth row is the distinction worth making out loud. "Predictive policing" means
predicting that a *person* will offend. We detect that an *event* resembling a crime
appears in a *recording*, and hand it to a human. Those are different systems with
different legal treatment, and conflating them is the most common mistake in this
product category.

**Would it be high-risk?** Annex III lists the high-risk domains. Two could be read onto
a CCTV product: point 1 (biometrics), which we avoid entirely, and point 6 (law
enforcement), covering individual risk assessment, evaluating evidence, profiling in
criminal investigations and crime prediction for geographic areas. As built, CrimeWatch
is a private retail tool and does none of those five things. Article 6(3) further exempts
an Annex III system that performs a narrow procedural task, improves the result of a
completed human activity, detects patterns or deviations **without replacing or
influencing** a human assessment, or performs a preparatory task — and a ranked review
queue fits the last two closely.

Two cautions we state rather than gloss:

1. **The Art. 6(3) exemption never applies to profiling of natural persons.** Our defence
   is factual rather than interpretive: we hold no identity and build no per-person
   record. A future version that tracked individuals across clips would lose this.
2. **"Without influencing" is doing real work.** If operators learn to trust the queue and
   stop looking at anything we did not flag, the system influences the decision in
   practice whatever the architecture says. That is the automation-bias risk in 7.4.

**Timing.** Regulation (EU) 2026/1744, the Digital Omnibus on AI, was published in the
Official Journal on 24 July 2026 and entered into force on 27 July 2026. It moves the
application date for **Annex III high-risk obligations from 2 August 2026 to 2 December
2027**, and Annex I obligations to 2 August 2028. Article 5 prohibitions are unaffected.
([regulation-ai.eu](https://www.regulation-ai.eu/en/omnibus/);
[Gibson Dunn](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/))

**Why we dropped police alerting.** Our approved proposal said the system could "report
the crime in real-time to the police or authorities." We decided against it, and the
reasoning belongs in the report because it is a design decision rather than a feature we
failed to build. Automated alerting moves the product toward the Annex III point 6
law-enforcement domain, weakens the preparatory-task argument because the output stops
being preparatory to a human review, and transfers risk onto whoever the alert brings
attention to. A false positive inside a control room costs an operator ninety seconds; a
false positive that summons police to a shopper costs that person considerably more.

## 7.2 GDPR and Spanish CCTV rules

**Our processing is not special-category data.** Under EDPB Guidelines 3/2019 on video
devices, footage of a person is **not** Article 9 biometric data merely because a face is
visible. It becomes biometric data only when subjected to specific technical processing
**for the purpose of uniquely identifying** someone (paras. 74–76). Categorising without
identifying falls outside Article 9 (para. 80); storing templates to recognise returning
individuals falls inside it (para. 82). CrimeWatch performs no identification step and
stores no templates, so the footage remains ordinary personal data under the centre's
existing lawful basis for video surveillance.

**How the design supports data minimisation.** These are implemented, not aspirational:

| Design choice | What it maps to |
|---|---|
| `blur_faces` runs in strict mode on every frame rendered anywhere — app, notebooks, figures, slides. Any frame whose short side is under 480 px is pixelated **entirely**, which includes every UCF-Crime frame at 320×240 | EDPB paras. 27, 94, 101: irrelevant areas may be blocked or pixelated. Blurring that cannot be reversed **counts as erasure** (para. 103). |
| The detector locates faces **only to hide them**; nothing recognises or identifies | Paras. 74–76: identification purpose is what triggers Art. 9. |
| Each clip is processed in a temporary folder deleted immediately after scoring; only scores and blurred frames persist, for that session | Paras. 120–121: data kept no longer than necessary. Our retention period is one scoring run. |
| The operator sees scores and a timeline, and footage only for the flagged segment | Para. 24: data limited to what is necessary. We reduce how much footage a human views at all. |
| Clips over 10 minutes are refused before any processing; Streamlit usage statistics are off | Para. 129: deactivate unnecessary functions; prefer privacy-friendly defaults. |
| We process the centre's existing feeds and add no cameras | Paras. 24–25: consider less intrusive alternatives before adding surveillance. |

([EDPB Guidelines 3/2019](https://www.edpb.europa.eu/sites/default/files/files/file1/edpb_guidelines_201903_video_devices_en_0.pdf))

**Triage is itself data minimisation.** An operator scrubbing three hours of footage to
find one incident has viewed three hours of other people going about their day. A queue
that surfaces four minutes means fewer people's images are looked at by a human at all.
That is a privacy argument for the product, not merely a defence of it.

**Spain.** Article 22 of Ley Orgánica 3/2018 (LOPDGDD) is stricter than the GDPR
baseline. Images must be deleted within a **maximum of one month** of capture, except
where kept to evidence acts against persons, property or installations, in which case
they must be given to the competent authority within **72 hours** (Art. 22.3). The
Article 12 information duty is met by visible signage identifying the processing and the
controller (Art. 22.4), and all of this applies without prejudice to Ley 5/2014 on
Private Security (Art. 22.7). The EDPB default is stricter still: retention beyond
**72 hours** requires justification of purpose and necessity (paras. 120–121).

**Implication:** CrimeWatch must not become a reason to keep footage longer. Our cached
features are derived data computed from frames the centre already holds, and the system
should inherit the centre's retention policy rather than extend it. Whether derived
feature vectors must be deleted on the same schedule is a question for the centre's DPO
— we found no source resolving it and do not assert an answer.
([LOPDGDD Art. 22](https://www.conceptosjuridicos.com/articulos/ley-organica-de-proteccion-de-datos-articulo-22/))

## 7.3 Dataset bias

UCF-Crime is a research benchmark, not a sample of our deployment environment. Detailed
statistics are in Section 3; what matters here is what they imply about fairness and
validity.

**Where the footage comes from.** Sultani et al. (2018) searched **YouTube and LiveLeak**
using text queries, explicitly including queries "in different languages (e.g. French,
Russian, Chinese)", with ten annotators discarding edited, pranked, news and
non-CCTV footage. **The paper never states where any of it was filmed.** We therefore do
not describe UCF-Crime as US footage; geographic origin and demographic composition are
**undocumented and unmeasurable from the data we hold**. We cannot audit a bias we cannot
see, and saying so is more honest than guessing in either direction.

**The resolution gap is total.** All 1,900 videos are **320×240**. Every model we trained
has only ever seen quarter-VGA footage, while a Spanish shopping centre installed in the
last decade runs 1080p or higher. This is the largest measurable difference between the
benchmark and the deployment target.

**The class mix does not match a shopping centre.** Road Accidents is among the largest
crime classes and cannot occur inside a mall, while **Shoplifting — the category a retail
customer cares most about — has 29 training videos** and is among the most diluted, with
median crime coverage of 10.7 % per video. The classes we most need are the thinnest.

**The model may be learning the camera, not the crime.** This is the most important
fairness finding in the project and it is ours, not borrowed. Crime videos in UCF-Crime
are systematically *different footage*: less sharp (median Laplacian variance 1,236 vs
1,755) and **five times more often black and white** (13.2 % vs 2.6 %), concentrated in
night-time classes such as Stealing (36 %), Arson (28 %) and Burglary (24 %). Camera
properties alone — brightness, contrast, sharpness, colourfulness, with no content
whatsoever — separate crime from normal at **AUC 0.698 ± 0.033**. Any model scoring near
that number may be reading the equipment rather than the event (Section 3.5).

Two consequences we take seriously. First, **0.70 AUC is the floor, not zero** — a model
must clearly beat it to have learned anything about crime. Second, a system that fires on
dark or low-quality footage will concentrate its attention on particular cameras, times
of day and areas of a centre, and therefore on whoever happens to be there. That is a
disparate-impact risk arising from a measurable property of the data, and it is checkable
in deployment even though we cannot measure demographics.

**Label quality.** Independent re-annotation of the benchmark found the lowest
inter-annotator agreement of three datasets studied (**Fleiss' κ = 0.51**) and a median
standard deviation of 6.56 s in annotated event duration, with **Stealing, Shoplifting
and Burglary re-labelled Normal by 30 % or more of annotators**. The frame-level ground
truth we evaluate against is itself uncertain.
([Liu et al., arXiv:2505.19022, 2025](https://arxiv.org/html/2505.19022v1);
[Yuan et al., arXiv:2309.13925](https://arxiv.org/pdf/2309.13925v1))

## 7.4 Risks and mitigations

| Risk | What it looks like here | Mitigation |
|---|---|---|
| **False positives** | Our best model flags **28 of 150 normal test videos** (false alarm rate 0.187). In deployment, where crime is a tiny fraction of footage rather than half of it, most alarms would be false even at this accuracy. Harm falls on whoever looks unusual to the model. | Human reviews every flag; no automated consequence; no identity attached. False alarms per camera per day is a headline metric, not a footnote. |
| **Automation bias** | Operators stop watching anything we did not rank highly. Our recall becomes the system's recall, and we miss **14 of 140** crime videos. | Present as a queue, not a verdict. Show the score and timeline so the operator sees *why*. Train operators that unflagged footage is not cleared footage. Measure the share of flagged clips actually reviewed. |
| **Learning the camera** | Section 7.3: image properties alone reach AUC 0.698, so attention may concentrate on dark or low-quality cameras and the people near them. | Report the 0.70 reference line beside every model score. Check false alarms on dark and black-and-white footage in the error analysis. In a pilot, log flag rates by camera and time of day. |
| **Misuse / function creep** | Face recognition bolted on, or the tool used to monitor staff rather than detect incidents. | No identification capability exists to repurpose. `blur_faces` is a hard code dependency, not a setting. Staff monitoring would engage Art. 89 LOPDGDD and is out of scope. |
| **Model drift** | New layout, new cameras, Christmas crowds; performance degrades silently. | Periodic re-evaluation on the centre's own incidents; log scores and outcomes; schedule re-validation rather than assuming stability. |
| **Opacity** | The operator cannot tell why a clip ranked first. | The per-segment timeline is the explanation: it shows which 8 seconds drove the score. That is the honest limit — we can point at *when*, not *why*. |
| **Disparate impact** | Unmeasurable, because the dataset's demographics are undocumented. | State it as unmeasured rather than absent. **We cannot claim fairness we have not tested.** |

## 7.5 Limitations of our evaluation

- **Small test set.** 290 videos, 140 of them crime. Our best model reaches test ROC-AUC
  **0.943, 95 % CI [0.917, 0.966]** — an interval roughly five points wide. Differences
  between models of a few points are not necessarily real.
- **Validation and test disagree on ranking.** EfficientNet-B0 wins on validation
  (0.943 vs 0.929) and loses on test (0.909 vs 0.943). With this sample size, model
  selection is noisy, and we should not over-claim which architecture is better.
- **Weak labels.** Training labels are video-level. The median crime video is only **14 %**
  crime by duration, so roughly three frame labels in four are wrong in a crime video.
- **Uncertain ground truth.** Frame-level AUC (0.791 for our best model) is measured
  against annotations with Fleiss' κ = 0.51, and should be read as indicative.
- **Segment imbalance.** Although videos are balanced 50/50, **73.8 % of training segments
  come from normal videos**, and the longest 1 % of videos supply 31.1 % of all segments.
  Frame-weighted metrics over-represent a handful of long normal clips.
- **Narrow model coverage.** Our comparison rests on one architecture family (frame-level
  CNN) with two backbones and two validation-only ablations. We did not produce a
  frozen-feature baseline, a temporal model or a weak-label MIL model, so we cannot say
  whether temporal modelling or MIL would have helped. This is a limitation of our
  evidence, not a finding about those methods.
- **No deployment evidence.** No pilot, no control group, no measurement of review time in
  a real control room.
- **[PENDING]** Per-class recall and the character of our false positives — whether they
  concentrate on dark, crowded or low-quality footage — come from Carla's error analysis
  (`notebooks/06_error_analysis.ipynb`, branch `carla/error-analysis`). Fill before
  submission.

## References for this section

- European Commission AI Act Service Desk; Bundesnetzagentur guidance on prohibited and
  high-risk practices.
- Regulation (EU) 2024/1689 (AI Act); Regulation (EU) 2026/1744 (Digital Omnibus on AI).
- EDPB (2020). *Guidelines 3/2019 on processing of personal data through video devices*,
  version 2.0.
- Ley Orgánica 3/2018 (LOPDGDD), Art. 22; Ley 5/2014 de Seguridad Privada.
- Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance
  Videos. *CVPR*.
- Liu, Y., Wu, Z., Li, Y., & Yang, Y. (2025). Rethinking Metrics and Benchmarks of Video
  Anomaly Detection. arXiv:2505.19022.
- Donald, C., Donald, F., & Thatcher, A. (2015). Work exposure and vigilance decrements in
  closed circuit television surveillance. *Applied Ergonomics*, 47, 220–228.
