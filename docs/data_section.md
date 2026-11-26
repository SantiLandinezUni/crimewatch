# 3. Data

## 3.1 Source

We work with **UCF-Crime** (Sultani, Chen & Shah, 2018), a set of 1,900 untrimmed real-world
surveillance videos (127.5 hours in total). Half of them (950) show one of 13 crimes (Abuse, Arrest,
Arson, Assault, Burglary, Explosion, Fighting, Road Accidents, Robbery, Shooting, Shoplifting, Stealing,
Vandalism) and the other 950 are normal. We downloaded the official release from the authors rather
than a third-party copy, and kept their official train/test split. For every class and both splits
our counts match Table 2 of the paper exactly. Since the dataset is for research use only, videos,
frames and features are never committed or shared outside the team.

The labels come at two levels. **Training videos only have a video-level label** ("this video contains
a robbery"), which says nothing about *when* it happens. For the **test crime videos we also have
temporal annotations**, meaning the start and end frame of each crime event (156 events in 140 videos,
with 16 videos containing two events).

## 3.2 Splits and class balance

| | Train | Validation | Test |
|---|---|---|---|
| Videos | 1,368 | 242 | 290 |

In the official training split (our train + validation) 50.3 % of the videos are crimes, and in the
test split 48.3 %. We built the validation set from 15 % of the official training videos, stratified
by class and split by whole video (seed 42). Its class mix differs from training by at most 0.3
percentage points. As for the test set, it is used only for the final evaluation.

The **binary task is balanced** by design, which is not what happens in reality. In a real shopping
centre crime is a tiny fraction of the footage, and most alarms would be false even for a good model.
The **14-class task**, on the other hand, **is imbalanced**. Normal has 800 videos in the official training split, while
the crimes go from 27 (Shooting) to 145 (Robbery) (Figure 3.1). We also found that the **test mix differs
from training**. Shooting is 1.7 % of training but 7.9 % of test, and Robbery 9.0 % vs 1.7 % (Figure
3.2). Seven crime classes have five or fewer test videos. For those, the per-class test scores are
only indicative.

*Figure 3.1.* `eda_train_videos_per_class.png`. *Figure 3.2.* `eda_class_share_train_vs_test.png`.

## 3.3 Video properties

All videos are **320×240 pixels**, and 1,889 of them run at 30 fps (the other 11 training videos are
at 25 or 29.97 fps). Lengths go from 3.5 s to about 9 hours. A typical crime video and a typical
normal video are equally long (median 70.9 s vs 72.0 s). Still, a few very long normal videos push the
normal mean up to 355 s, against 128 s for crime (Figure 3.3). This matters because our models score
8-second segments. Even though the videos are 50/50, **73.8 % of the training segments come from
normal videos**, and the 19 longest videos (1 % of all videos) provide 31.1 % of all segments.
Training therefore needs per-video sampling (all our models give each video the same weight). On top of that, if a model scores a video by its highest
segment, long normal videos have more chances to produce a false alarm (we check this in Section 5.4).

*Figure 3.3.* `eda_video_length_by_class.png`.

## 3.4 The weak-label problem (crime coverage)

Crimes are short. The median event lasts 8.0 s, and 51 % of the events last at most one segment
(8 s). With the temporal annotations we measured what share of each test crime video actually shows
the crime (Figure 3.4). For the median crime video it is only **14 %**, and in 71 % of crime videos
it is under a quarter. Counted in segments, the median crime video has 2 crime segments out of 8. If
we labelled every segment of a crime video as "crime", about three labels in four would be wrong. This
number is the weak-label problem, and it is one of the reasons we try multiple-instance learning and
look at the most suspicious segment of each video. Shoplifting, the most relevant crime for our users,
is among the most diluted classes (median coverage 10.7 %, median event 5.7 s) and has only 29
videos in the official training split.

*Figure 3.4.* `eda_crime_coverage_hist.png` (by class, `eda_crime_coverage_by_class.png`).

## 3.5 Lighting, image quality and a shortcut risk

On 16 sampled frames per video we measured brightness, contrast, sharpness (variance of the
Laplacian) and colourfulness. Crime videos turned out to be **less sharp** (median 1,236 vs 1,755)
and **five times more often black and white** (13.2 % vs 2.6 %). Most of these are night-time crimes,
such as Stealing (36 %), Arson (28 %) and Burglary (24 %) (Figure 3.5). None of these camera
properties can see a crime. Yet on the training split they separate crime from normal with **AUC
0.698 ± 0.033** (logistic regression, 5-fold cross-validation). A t-SNE map of the mean ResNet-18
features of each video tells the same story, as black-and-white videos form their own group, and most
Arson and Stealing videos sit in it (Figure 3.6). Part of what any model learns could then be the
camera instead of the crime. For that reason we treat 0.70 AUC as a reference line our models must
clearly beat, and in the error analysis (Section 5.4) we check the false alarms on dark and
black-and-white footage.

*Figure 3.5.* `eda_black_white_by_class.png`. *Figure 3.6.* `eda_tsne_colour_vs_bw.png` (by class,
`eda_tsne_by_class.png`).

## 3.6 Preprocessing

Frames are extracted at **2 fps** (crimes unfold over seconds, and higher rates mostly add
near-identical frames) and resized to **224×224**, the input size of ImageNet-pretrained backbones,
with ImageNet normalisation. Sixteen frames make one **8-second segment**, the unit every model
scores. The 11 videos shorter than one segment are padded by repeating their last frame. More details
are in the project README.

## 3.7 Known issues

- **Shortcuts.** Camera type and image quality partly predict the label (Section 3.5).
- **Small test classes.** Seven crime classes have at most five test videos.
- **Train/test shift.** The class mix changes between train and test, and the dataset is balanced,
  unlike real footage.
- **Annotations.** Only test videos are annotated in time. Five events end 1 or 2 frames after the
  video's last frame, and we clip them.
- **Setting.** UCF-Crime comes from many places (streets, shops, homes), not from shopping centres.
- **Many different cameras.** The videos come from many cameras, each with its own angle, distance,
  lighting and quality, and the dataset doesn't say which camera each video comes from. This makes the
  same crime look very different from one video to another, and it is part of why the models can learn
  the camera instead of the action (Section 3.5).
- **Privacy.** The footage shows real people. We never show raw frames. Any frame that is shown goes
  through `crimewatch.privacy.blur_faces`, and the figures in this section only show statistics.

## References

- Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos.
  *CVPR*. <https://www.crcv.ucf.edu/projects/real-world/>. Counts compared with Table 2 of
  arXiv 1801.04264v3.
- van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning
  Research*, 9, 2579-2605.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
