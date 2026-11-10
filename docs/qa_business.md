# Q&A prep — business side

Owner: Hamza Almadi · 3 Nov 2026 · Feeds `docs/qa_prep.md` (Prompt 3)

Prof. Delgado-Santos can adjust individual grades based on Q&A, and the guidelines say
the business side is equally important to the technical part. These are the questions
most likely to land on me. Answers are short on purpose — say the short version, then
stop and let her follow up.

---

### 1. "Where does that market number come from?"

*Why it's coming:* it is the fastest way to find out whether we did the work.

**Answer.** Three sources, all dated. Video analytics was USD 12.7 bn in 2024 going to
37.8 bn by 2030 at 19.5 % CAGR — Grand View Research. Retail crime in Europe cost about
€21.3 bn with 1.44 % average shrinkage — Centre for Retail Research, but that is 2019
data and I flag it as an order of magnitude, not a current figure. The Spanish estate
is 592 centres with €58.5 bn of sales in 2025 — the shopping-centre association, AECC.

**If pushed:** I could not find a Spain-specific shrinkage rate or a public figure for
cameras per centre, so those are marked "no source found" in the report rather than
estimated.

---

### 2. "Veesion raised €38 million doing this. Why would anyone buy yours?"

*Why it's coming:* the obvious competitive challenge, and she may well know them.

**Answer.** They are the proof the problem is real, and we cite them that way. But they
solve a different one: gesture-based shoplifting detection inside a store, pushing live
alerts to staff. We detect thirteen event types across a centre and produce a ranked
review queue with a timeline showing where in the clip to look. Theirs is interception,
ours is triage. The user is different too — their user is store staff, ours is the
control-room operator with sixty feeds.

**If pushed on why triage:** because the evidence says the operator's constraint is
attention, not judgment. Donald et al. 2015 found operators caught about half of target
behaviours in a controlled 90-minute test with a single camera. Ranking what they look
at helps more than another live alarm.

---

### 3. "How much does it cost, and how did you arrive at that?"

**Answer.** An annual licence per site, tiered by camera count: roughly €4,500 to
€15,000, so €60–150 per camera per year. I benchmarked it against the only published
competitor pricing I could find — Genetec's SaaS rate is $149–199 per camera per year
for the VMS itself, so an analytics overlay has to sit below that.

**Be honest about the gap:** the camera counts per tier are an assumption. No Spanish
centre has quoted us anything, and that is the first thing a customer call would fix.

---

### 4. "What is the return for the customer? Does it reduce theft?"

*Why it's coming:* this is the trap. The tempting answer is a number we cannot support.

**Answer.** We do not claim it reduces theft. We have no deployment, no control group,
and a 290-video test set from a public benchmark — any theft-reduction figure would be
invented. What we claim is reviewed minutes per incident found, which a three-month
pilot can measure directly against a baseline week.

For scale: a licence at €9,000 a year is well under half the cost of one guard, since
the convenio puts an unarmed guard at €20,781 gross before employer contributions. But
the pitch is not replacing a guard. It is the same team covering more cameras.

---

### 5. "What is actually original here? It is a public dataset and pretrained models."

*Why it's coming:* criterion 2 is 0.5 points and she will test it directly.

**Answer.** Five things. We reframe an academic benchmark as a triage tool for a named
commercial user. We output a ranked review queue with a per-segment timeline rather
than alerts. Face blurring is a hard dependency in the code, not a policy promise — it
runs on anything that renders a frame, including our own figures. We evaluate at frame
level against the temporal annotations, so we report *where* the model fires, not just
whether. And we compare several model families under weak labels with bootstrap
confidence intervals on a small test set, and state the limitations rather than bury
them.

The models and the dataset are standard and cited. The framing, the evaluation and the
privacy design are ours.

---

### Likely follow-ups, one line each

- **"Why shopping centres and not police?"** — Routing automated alerts to law
  enforcement changes the regulatory position sharply under the EU AI Act. We stayed in
  private decision support with a human in the loop on every call.
- **"Why not facial recognition?"** — It is a different and far more regulated system,
  it does not help with triage, and it would make the product unsellable to a DPO.
- **"€5.3 m for all of Spain is tiny."** — Agreed, and we say so in the report. Spanish
  centres are a beachhead to prove the product; the expansion is retail chains and then
  other European markets with the same product.
- **"Your false-alarm rate will annoy operators."** — Which is why the threshold is a
  business decision we take explicitly, on validation only, biased toward recall, and
  we report what that costs us in precision.
- **"Would this work on Spanish CCTV?"** — Unknown, and listed as a limitation.
  UCF-Crime is not Spanish shopping-centre footage. A pilot on the centre's own labelled
  incidents is the only honest way to answer it.
