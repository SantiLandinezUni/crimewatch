# CrimeWatch — Business case

Owner: Hamza Almadi · Draft v1, 3 Nov 2026 · Branch `hamza/business`
Feeds report section 2 (Problem, users and business value), rubric criteria 1 (1.5 pts)
and 2 (0.5 pts).

> **Sourcing rule for this file.** Every figure carries a link and a year. Where a
> number could not be verified, the text says **[no source found]** or
> **[assumption]** instead of estimating. Three claims commonly made in this industry
> are flagged below as unverifiable — saying so out loud is worth more in Q&A than
> quoting them.

---

## 1. The operator problem

A shopping centre runs a control room with more camera feeds than any person can watch.
The security operator is not asked to be a better classifier than a machine; they are
asked to divide a fixed amount of attention across a growing number of screens, and
they do it for an entire shift.

The best peer-reviewed evidence we found measures this directly. Donald, Donald and
Thatcher (2015) put 42 full-time CCTV operators, plus 31 novices, in front of a
90-minute single-camera video containing inconspicuous theft-related behaviours.
Across the whole sample, operators detected **about 50 % of the target behaviours, with
a high false-alarm rate**. Vigilance decrements appeared for novices and generalists,
while specialists held steady for the first hour.
([Donald, Donald & Thatcher, *Applied Ergonomics* 47, 220–228, 2015](https://www.sciencedirect.com/science/article/abs/pii/S0003687014001847))

Two things follow, and both shape the product:

1. **Half of what matters is missed even under lab conditions**, with one camera and a
   participant who knows they are being tested. A real control room has dozens of
   feeds and no one watching for targets.
2. **Experience matters more than willpower.** Specialists did not degrade; generalists
   did. Staffing specialists on every screen is not economic, so the realistic lever is
   to narrow what each operator looks at.

That makes this a **triage problem**, not a detection problem. The operator does not
need a system that decides whether a crime happened. They need the twelve minutes of
footage worth watching out of the twelve hours that exist, ranked, with a reason
attached. A human still makes every call.

> **Flagged claim — do not use.** The widely repeated statistic that a CCTV operator
> "misses up to 95 % of activity after 22 minutes" circulates in vendor marketing and
> trade press. We traced it to secondary citations of a 1999 US National Institute of
> Justice guide on school security technologies
> ([NIJ, 1999](https://nij.ojp.gov/library/publications/appropriate-and-effective-use-security-technologies-us-schools))
> and **could not verify the figure in the original**. We use the 2015 peer-reviewed
> study instead. **[no source found for the 95 % / 22-minute claim]**

## 2. Who the user is

| | |
|---|---|
| **End user** | Security operator in a shopping-centre control room. Works shifts, monitors many feeds, handles incident review and evidence pulls for the police. |
| **Buyer** | Centre manager or the security services provider holding the contract. Buys on cost per incident handled and on liability, not on model accuracy. |
| **Influencer** | The centre's DPO or legal counsel, who must sign off on anything touching camera data under GDPR and Spanish CCTV rules. |
| **Not our user** | Police. We deliberately stop at decision support for a private operator. Routing automated alerts to law enforcement changes the regulatory picture sharply (see `docs/responsible_ai.md`, Prompt 2). |

What "good" means to this user, in their words rather than ours: fewer minutes of
scrubbing per incident, nothing important missed, and no awkward conversation about
what the system does with people's faces.

## 3. Market and impact

### 3.1 Cost of the problem

The Centre for Retail Research put the total cost of retail crime in Europe at
**almost $26 bn (€21.3 bn)**, around **$76.90 per head**, with average shrinkage of
**1.44 % of turnover** across the surveyed countries — Italy highest at 1.67 %, Germany
lowest at 1.12 %. The survey covered 328 retailers operating roughly 48,000 stores
across the US and eight European countries.
([Centre for Retail Research, *Retail Crime in the U.S., UK and Europe*, 2019 data](https://www.retailresearch.org/crime-comparisons.html))

**Caveat to state in the report:** this is 2019 data, collected before the pandemic
reshaped retail footfall. We cite it as an order of magnitude, not a current figure.
A Spain-specific shrinkage rate was **[no source found]** in the free edition; the
per-country table is published as an image we could not extract. If someone can access
the full report through the IE library, that number would strengthen section 2.3.

### 3.2 Our beachhead: Spanish shopping centres

| Metric | Figure | Year | Source |
|---|---|---|---|
| Shopping centres and retail parks in Spain | 592 | 2025 | [AECC via EjePrime](https://www.ejeprime.com/comercial/los-centros-comerciales-alcanzan-un-volumen-record-de-58500-millones-en-ventas-en-2025) |
| Total sales | €58,500 m (+6 % YoY) | 2025 | as above |
| Total footfall | 1,955 m visits (+2.4 %) | 2025 | as above |
| Gross lettable area | 16.9 m m² | 2025 | as above |

592 sites is a small, reachable, well-organised market with an industry association
that runs a directory. That is a good beachhead precisely because it is countable: we
can name every prospect in Spain.

### 3.3 The market we would be selling into

| Metric | Figure | Source |
|---|---|---|
| Global video analytics market, 2024 | USD 12.7 bn | [Grand View Research](https://www.grandviewresearch.com/industry-analysis/video-analytics-market) |
| Estimate for 2026 | USD 18.8 bn | as above |
| Projection for 2030 | USD 37.8 bn | as above |
| CAGR 2025–2030 | 19.5 % | as above |

No Europe-specific or retail-specific breakdown is given on the public page
**[no source found]**, so we do not quote a European share.

**Treat vendor market-sizing with care.** These reports are commercial products and
their definitions of "video analytics" vary. We cite one source, name it, and avoid
stacking three forecasts to manufacture a bigger number.

## 4. Competitive landscape, and what is ours

### 4.1 Who is already there

**Incumbent VMS analytics** — Genetec, Milestone, Avigilon (Motorola), BriefCam (Canon).
Analytics sold as modules on top of a video management system the centre already owns.
Genetec publishes SaaS rates of **$149 per camera per year (Standard) and $199
(Premium)**; third-party reseller estimates for on-premise perpetual licences run
**$150–400 per camera** plus **18–22 % annual maintenance**.
([surveillant.ai, Genetec pricing, 2026](https://surveillant.ai/guides/genetec-pricing) —
note: the SaaS figures are Genetec's published rates, the on-premise range is a
third-party estimate, **not an official list price**.)

**AI-native entrants** — the closest comparison is **Veesion** (Paris). Gesture-based
shoplifting detection that runs on a store's existing cameras and pushes alerts to a
mobile app. **€38 m Series B in June 2025**, **€53 m total** plus €15 m non-dilutive,
and **over 5,000 stores in 25 countries**.
([Veesion, June 2025](https://veesion.io/en/veesion-secures-e38m-series-b-to-expand-ai-powered-theft-prevention-globally/))

That funding round is the strongest evidence in this document that the problem is real
and that someone will pay to solve it. Use it that way in the report rather than
pretending the space is empty.

> **Flagged claim — attribute, do not adopt.** Veesion states that stores report
> "profit margin improvements of up to 50 %". The page gives no methodology, sample
> size or baseline. If we mention it, we mention it as a vendor claim.

### 4.2 Where CrimeWatch sits

| | Incumbent VMS analytics | Veesion-style gesture AI | **CrimeWatch** |
|---|---|---|---|
| Primary user | Integrator / IT | Store staff | Centre control-room operator |
| Scope | Rules and object detection (line crossing, loitering) | Shoplifting gestures in-store | **13 crime event types + normal**, trained on real CCTV |
| Interaction | Live alerts | Live push alerts | **Ranked review queue** with a per-segment timeline |
| Privacy posture | Often includes face/plate recognition as a module | Gesture-based, no identification claimed | **Face blurring enforced in code**; no recognition, ever |
| Evaluation | Vendor-stated | Vendor-stated | **Published video- and frame-level AUC with 95 % CIs on a public benchmark** |
| Deployment | Full VMS stack | Overlay on existing cameras | Overlay on existing cameras |

### 4.3 What we claim as original — *criterion 2*

Say these five things plainly in the report, since 0.5 points hang on it:

1. **Retail-operator framing of an academic benchmark.** UCF-Crime is normally used for
   leaderboard anomaly detection. We reframe it as a review-triage tool for a named
   commercial user.
2. **Ranking for review, not alerting.** The product output is an ordered queue plus a
   timeline showing *where* in a clip to look — built for the vigilance problem in
   section 1, not for real-time interception.
3. **Privacy enforced in the codebase, not promised in a policy.** `blur_faces` is a
   hard dependency of anything that renders a frame, including figures and slides.
4. **Frame-level evaluation alongside video-level.** We report where in the video the
   model fires against the temporal annotations, not just whether it fired.
5. **An honest multi-model comparison under weak labels**, with confidence intervals
   on a 290-video test set, and the limitations stated rather than buried.

## 5. Business model

**Annual licence per site**, tiered by camera count, sold as an overlay on the centre's
existing cameras and VMS. No hardware. No per-incident pricing — security budgets are
annual and predictable, and per-incident billing would create a perverse incentive.

### 5.1 Pricing hypothesis

> Everything in this subsection is **[assumption]** pending customer interviews. It is
> benchmarked against published competitor pricing rather than invented, but no Spanish
> centre has quoted us anything.

| Tier | Cameras | Licence / year | Implied €/camera/year |
|---|---|---|---|
| Small centre | under 60 | €4,500 | €75+ |
| Mid centre | 60–150 | €9,000 | €60–150 |
| Large centre | over 150 | €15,000 | under €100 |

Sanity check against the one published benchmark we have: Genetec SaaS video is
$149–199 per camera per year for the VMS itself. An analytics overlay priced at
€60–150 per camera per year sits plausibly below the cost of the system it augments.
The camera counts per tier are **[assumption]** — we found no published figure for
cameras per Spanish shopping centre **[no source found]**, and this is the first thing
to check in a customer conversation.

### 5.2 Market size, bottom-up and honest

592 Spanish centres × €9,000 average licence = **≈ €5.3 m per year at 100 % penetration**.

That is the whole Spanish shopping-centre opportunity, and it is small. At a realistic
10 % penetration after three years it is roughly **€530 k ARR**. We should say this in
the report rather than quoting the $37.8 bn global figure and implying we would capture
a slice of it. The honest read: Spanish shopping centres are a *beachhead to prove the
product*, not a business. The expansion path is adjacent and sequential — retail chains
(many more sites, same product), then transport hubs and logistics, then other European
markets with the same regulatory frame.

### 5.2b Our own cost to serve (estimate, not benchmarked)

A licence is only a business if inference is cheap. Sizing it rather than assuming it:

- 2 fps per camera at 224×224 is the rate the model was trained and evaluated at.
- Conservatively 500 frames/s of sustained ResNet-18 inference on one mid-range cloud
  GPU → roughly **250 cameras per GPU**, about two sites at our assumed size.
- ~€0.35 per GPU-hour continuous ≈ **€3,000 per GPU-year** → **€1,200–1,500 per site per
  year** with storage and headroom.
- Against a €9,000 licence: **gross margin in the mid-80s**, still positive if the
  throughput estimate is wrong by 3×.

Caveat to state in the report: this is arithmetic from published hardware rates, not a
benchmark we ran, and it is most sensitive to cameras per site — the figure we could not
source (see 5.1).

### 5.3 Customer-side economics

A security guard under the Convenio Colectivo Estatal de Empresas de Seguridad
2026–2030 earns **€20,781 gross per year** in 15 payments (unarmed), around
**€1,435 per month**.
([oie.es summary of the convenio, BOE 18 April 2026](https://www.oie.es/cuanto-cobra-un-vigilante-de-seguridad/))
Loaded with Spanish employer social-security contributions the true cost is materially
higher; the exact rate is **[assumption]** until we source the current percentage.

So a €9,000 annual licence costs well under half a guard-year. The argument we can
defend is **not** "replace a guard" — we have no evidence for that and it is the wrong
pitch to a security provider whose business is staffing. It is: *the same team handles
more cameras and spends less of the shift scrubbing footage.*

**What we deliberately do not claim:** that CrimeWatch reduces theft. We have no
deployment, no control group and no evidence. Our test set is 290 videos from a public
benchmark. Any theft-reduction number in this report would be invented, and the first
question in Q&A would expose it.

### 5.4 Go-to-market

1. **One pilot, one centre group.** A single operator with several centres, three
   months, instrumented against the KPIs below. Free or at cost, in exchange for
   measurement rights and a reference.
2. **Land through the security provider, not around it.** Firms like the large Spanish
   security operators already hold the contract and the control room. Reaching
   centres through them beats competing with them.
3. **The DPO is part of the sale.** Lead with face blurring and no identification;
   bring the Responsible AI section to the first meeting.
4. **Expand by site count, not by feature.** Once one group runs it across its estate,
   the same product sells to retail chains unchanged.

### 5.5 KPIs the pilot would report

These are measurable in a pilot and align with what the model actually does. None of
them require claiming a crime was prevented.

| KPI | Why it matters | Baseline |
|---|---|---|
| **Minutes of footage reviewed per incident found** | The core value claim: triage speed | Measured in week 1 before the system is switched on |
| **Recall on the crime class** at the operating threshold | A missed incident is the expensive failure | From our test set, then re-measured on the centre's own labelled incidents |
| **False alarms per camera per day** | Determines whether operators keep using it | Target set with the operator, not by us |
| **Time to locate the relevant segment** in a flagged clip | What the timeline view is for | Stopwatch, both ways |
| **Operator adoption** — share of flagged clips actually reviewed | A tool nobody opens has no value | Tracked in the app |

Threshold choice ties directly to this: we select the operating point on validation for
**high recall on crime**, accepting more false positives, because in triage a missed
incident costs more than an extra clip in the queue. That decision is a business
decision, taken in section 2, and section 5 of the report reports its cost in
precision.

---

## Open items before this section is final

- [ ] Spain-specific shrinkage rate — check whether the IE library has the full Centre
      for Retail Research report.
- [ ] Cameras per shopping centre — no public figure found; ask in a customer call or
      source from a VMS case study.
- [ ] Current Spanish employer social-security rate, to finish 5.3.
- [ ] One recent (2024–2026) European retail-crime figure to sit beside the 2019 one.
- [ ] Confirm with the team that we are comfortable naming Veesion in the report.
