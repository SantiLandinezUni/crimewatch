<!--
Draft v1, Carla, 14 Nov 2026. Branch carla/eda-video-properties.
Report Section 3 "Data" (1.75 pages, docs/report_outline.md).
Every number comes from notebooks/01_eda.ipynb (run on 14 Nov 2026). Figures are in results/figures/.
Figure numbers are provisional: Hamza renumbers them when the report is assembled.
The source and pipeline details are in Santi's draft (docs/section_data_pipeline.md, branch
santi/report-drafts); this section only summarises them, to avoid repeating.
-->

# 3. Data

## 3.1 Source

We use **UCF-Crime** (Sultani, Chen & Shah, 2018): 1,900 untrimmed real-world surveillance videos,
950 showing one of 13 crimes (Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, Road
Accidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism) and 950 normal videos, 127.5 hours in
total. We downloaded the official release from the authors, not a third-party copy, and kept their
official train/test split. Our counts match Table 2 of the paper exactly for every class and both
splits. The dataset is for research use only: videos, frames and features are never committed or
shared outside the team.

Labels come at two levels. **Training videos only have a video-level label** ("this video contains a
robbery"), without saying *when*. **Test crime videos also have temporal annotations**: the start and
end frame of each crime event (156 events in 140 videos; 16 videos contain two events).

## 3.2 Splits and class balance

| | Train | Validation | Test |
|---|---|---|---|
| Videos | 1,368 | 242 | 290 |

The official training split (our train + validation) is 50.3 % crime, the test split 48.3 %. The validation set is 15 % of the official training videos, stratified by class and split by whole
video (seed 42); its class mix differs from training by at most 0.3 percentage points. The test set
is used only for the final evaluation.

The **binary task is balanced** by design, which is not realistic: in a real shopping centre crime is
a tiny fraction of footage, so most alarms would be false even for a good model. The **14-class task is
imbalanced**: Normal has 800 training videos, crimes range from 27 (Shooting) to 145 (Robbery)
(Figure 3.1). The **test mix differs from training**: Shooting is 1.7 % of training but 7.9 % of test,
Robbery 9.0 % vs 1.7 % (Figure 3.2), and seven crime classes have five or fewer test videos, so
their per-class test scores are only indicative.

*Figure 3.1: `eda_train_videos_per_class.png`. Figure 3.2: `eda_class_share_train_vs_test.png`.*

## 3.3 Video properties

All videos are **320×240 pixels**; 1,889 are at 30 fps (11 training videos are at 25 or 29.97 fps).
Lengths range from 3.5 s to about 9 hours. The typical crime and normal video have the same length
(median 70.9 s vs 72.0 s), but a few very long normal videos raise the normal mean to 355 s
(crime: 128 s) (Figure 3.3). This matters because our models score 8-second segments: although
videos are 50/50, **73.8 % of training segments come from normal videos**, and the 19 longest videos
(1 % of all videos) provide 31.1 % of all segments. Training therefore needs per-video sampling, and
with the video score defined as the maximum over segments, long normal videos have more chances to
produce a false alarm.

*Figure 3.3: `eda_video_length_by_class.png`.*

## 3.4 The weak-label problem: crime coverage

Crimes are short: the median event lasts 8.0 s, and 51 % of events last at most one segment (8 s).
Using the temporal annotations, we measured what share of each test crime video actually shows the
crime (Figure 3.4). In the median crime video it is **14 %**; in 71 % of crime videos it is under a
quarter. In segments, the median crime video has 2 crime segments out of 8. If every segment of a
crime video were labelled "crime", about three labels in four would be wrong. This quantifies the
weak-label problem and is why we use multiple-instance learning and score a video by its most
suspicious segment. Shoplifting, the most relevant crime for our users, is among the most diluted
classes (median coverage 10.7 %, median event 5.7 s), and has only 29 training videos.

*Figure 3.4: `eda_crime_coverage_hist.png` (by class: `eda_crime_coverage_by_class.png`).*

## 3.5 Lighting, image quality and a shortcut risk

On 16 sampled frames per video we measured brightness, contrast, sharpness (variance of the
Laplacian) and colourfulness. Crime videos are **less sharp** (median 1,236 vs 1,755) and **five times
more often black and white** (13.2 % vs 2.6 %), mostly night-time crimes: Stealing 36 %, Arson 28 %,
Burglary 24 % (Figure 3.5). These camera properties cannot see a crime, yet on the training split they
separate crime from normal with **AUC 0.698 ± 0.033** (logistic regression, 5-fold cross-validation).
A t-SNE map of the mean ResNet-18 features of each video shows the same: black-and-white videos form
their own group, where most Arson and Stealing videos sit (Figure 3.6). Part of what any model learns
may therefore be the camera, not the crime. We treat 0.70 AUC as a reference line our models must
clearly beat, and check false alarms on dark and black-and-white footage in the error analysis.

*Figure 3.5: `eda_black_white_by_class.png`. Figure 3.6: `eda_tsne_colour_vs_bw.png`
(by class: `eda_tsne_by_class.png`).*

## 3.6 Preprocessing

Frames are extracted at **2 fps** (crimes unfold over seconds, so higher rates mostly add near-identical
frames) and resized to **224×224**, the input size of ImageNet-pretrained backbones, with ImageNet
normalisation. Sixteen frames form one **8-second segment**, the unit every model scores; the 11 videos
shorter than one segment are padded by repeating their last frame. Details are in the data-pipeline
section.

## 3.7 Known issues

- **Shortcuts**: camera type and image quality partly predict the label (Section 3.5).
- **Small test classes**: seven crime classes have at most five test videos.
- **Train/test shift** in the class mix, and a balanced dataset unlike real footage.
- **Annotations**: only test videos are annotated in time; five events end 1 or 2 frames after the
  video's last frame and are clipped.
- **Setting**: UCF-Crime comes from many places (streets, shops, homes), not shopping centres.
- **Privacy**: the footage shows real people. We never show raw frames; any frame shown goes through
  `crimewatch.privacy.blur_faces`, and the figures in this section show only statistics.

## References

- Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos.
  *CVPR*. <https://www.crcv.ucf.edu/projects/real-world/>. Counts compared with Table 2 of
  arXiv 1801.04264v3.
- van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning
  Research*, 9, 2579-2605.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
