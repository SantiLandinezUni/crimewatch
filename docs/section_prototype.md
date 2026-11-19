<!--
Draft v1, Santi, 11 Nov 2026. Branch santi/report-drafts. Section 6 of docs/report_outline.md (1.0 page).
Sources of the numbers: README.md "Run the prototype", src/crimewatch/app/pipeline.py,
src/crimewatch/privacy.py, .streamlit/config.toml.
Everything marked [PENDING] is filled in after the results freeze (19 Nov).
Layout: three full-width screenshots will not fit in 1 page; place 6.2 and 6.3 side by side, or drop 6.3.
-->

# 6. Prototype

**What it does.** The prototype is a Streamlit dashboard for a shopping-centre security operator who
must decide which recorded clips to review first. The operator uploads one or several clips; the
dashboard scores every 8-second segment, ranks the clips by crime probability and flags those above a
threshold as "Review first" (Figure 6.1). For each clip it plots the segment scores over time,
highlights the most suspicious segment and shows three pixelated frames from it (Figure 6.2), so the
operator can go straight to the relevant moment. A sidebar holds the model selector, the threshold and
a short guide to the limitations of the scores (Figure 6.3). The tool supports a decision but never
takes one: a person always reviews the clip.

**Design choices.** The interface is deliberately thin: the Streamlit file only lays out the page,
and all the logic sits in a separate module with unit tests. It reuses the tested data-pipeline code
(clip → 2 fps frames → ResNet-18 features → 16-frame segments → model → segment scores → ranking), so
a clip reaches the model in exactly the format used in training. Every model implements one
interface, `VideoScorer`, which returns one crime probability per segment; it is a plain Python class,
so the scikit-learn baseline and the PyTorch models fit it equally, and adding a trained model to the
app takes one line. A clip's score is the maximum over its segments: one suspicious segment is enough
to send a clip for review, which suits a triage task where a missed incident costs more than an extra
check. With a trained model, the threshold starts at the value chosen on the validation set.

**Privacy by design.** Each clip is processed in a temporary folder deleted right after scoring; only
the scores and the blurred frames stay in memory, for that session only. The single code path that
reads frames for display blurs them in strict mode: a face detector (Wu, Peng & Yu, 2023) locates
faces only to hide them, and any frame whose short side is below 480 pixels, which includes every
UCF-Crime frame, is pixelated entirely. Nothing recognises or identifies people. Streamlit's usage
statistics are switched off, and clips longer than 10 minutes are refused before any processing.

**Speed.** On an Apple-silicon MacBook (MPS), a 2-minute clip takes 2.9 s from upload to result,
including frame extraction, features, scoring and blurring. **[PENDING: re-measure with the final
model; 2.9 s was measured with the demonstration scorer.]**

**Results.** The screenshots use `DummyScorer`, a placeholder with random scores; a banner on every
page says so. **[PENDING: replace the screenshots with the final model and state its name, validation
threshold and test ROC-AUC with 95 % CI, cross-referenced to Section 5.]** The README section "Run the
prototype" explains how to launch it from a fresh clone.

![Ranking view](../results/figures/app_ranking.png)

*Figure 6.1. Ranking view: clips ordered by crime probability, with the "Review first" flag and the
most suspicious part of each clip. Demonstration model: the scores are random.*

![Clip detail](../results/figures/app_clip_detail.png)

*Figure 6.2. Clip detail: score of each 8-second segment against the threshold, the most suspicious
segment highlighted, and three fully pixelated frames from it. Demonstration model.*

![Sidebar](../results/figures/app_sidebar_limitations.png)

*Figure 6.3. Sidebar: model selector, review threshold and the limitations shown to the operator.*

## References for this section

- Streamlit (accessed November 2026). <https://streamlit.io>.
- Wu, W., Peng, H., & Yu, S. (2023). YuNet: A tiny millisecond-level face detector. *Machine
  Intelligence Research*, 20(5), 656–665. Model: OpenCV Model Zoo, MIT licence,
  <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>.
- Viola, P., & Jones, M. (2001). Rapid Object Detection using a Boosted Cascade of Simple Features.
  *CVPR*. Fallback face detector bundled with OpenCV.
