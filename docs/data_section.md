# 3. Data: source, description and EDA

## Dataset and labels

We work with UCF-Crime (Sultani, Chen & Shah, 2018), a set of 1,900 untrimmed real-world surveillance
videos (127.5 hours in total). Half of them show one of 13 crimes and the other half are normal. For
every class and both official splits our counts match Table 2 of the paper exactly. The labels come at
two levels. Training videos only have a video-level label ("this video contains a robbery") that says
nothing about *when* it happens. Only the 140 test crime videos come with temporal annotations (156
events, with 16 videos containing two).

## Splits and class balance

We kept the official split and built our validation set from 15 % of the official training videos
(stratified by class, split by whole video, seed 42). This gives 1,368 training, 242 validation and
290 test videos. The binary task is balanced (50.3 % crime in the official training split and 48.3 %
in test), unlike real footage. In a shopping centre crime is a tiny fraction of what the cameras
record. The 14-class task, on the other hand, is imbalanced. Normal has 800 videos in the official
training split, while the crimes go from 27 (Shooting) to 145 (Robbery) (Figure 3.1). We also found
that the test mix differs from training (Shooting is 1.7 % of training but 7.9 % of test). Seven crime
classes have five or fewer test videos, so their per-class scores are only indicative.

## Video length

A typical crime video and a typical normal video are equally long (median 70.9 s vs 72.0 s). Still, a
few very long normal videos push the normal mean up to 355 s, against 128 s for crime. This matters
because our models score 8-second segments. Even though the videos are 50/50, 73.8 % of the training
segments come from normal videos. All our models therefore give each video the same weight during
training. A long normal video also has more chances to produce a false alarm (we check this in
Section 5.5).

## Crime coverage and the weak-label problem

Crimes are short. The median event lasts 8.0 s and in the median crime video the crime is only 14 % of
the footage (Figure 3.2). Counted in segments, the median crime video has 2 crime segments out of 8. If
we labelled every segment of a crime video as "crime", about three labels in four would be wrong. That
is the weak-label problem and one of the reasons we try multiple-instance learning. Shoplifting, the
most relevant crime for our users, is among the most diluted classes (median coverage 10.7 %) and has
only 29 videos in the official training split.

## Camera properties and a shortcut risk

On 16 frames per video we measured brightness, contrast, sharpness and colourfulness. Crime videos
turned out to be less sharp and five times more often black and white (13.2 % vs 2.6 %), mostly
night-time Stealing, Arson and Burglary. None of these properties can see a crime. Yet together they
separate crime from normal with AUC 0.698 ± 0.033 on the training split (logistic regression, 5-fold
cross-validation). A t-SNE map of the ResNet-18 features tells the same story, with the black-and-white
videos forming their own group. Part of what a model learns could then be the camera instead of the
crime. For that reason we treat 0.70 AUC as a reference line our models must clearly beat.

## Known issues

The videos come from many cameras and places (streets, shops, homes), not from shopping centres. Each
camera has its own angle, distance, lighting and quality and the dataset doesn't say which camera a
video comes from. This makes the same crime look very different from one video to another. Besides,
only test videos are annotated in time. As for privacy, the footage shows real people. We never show
raw frames and the figures in this section only show statistics.

*Figure 3.1.* Training videos per crime class (`results/figures/eda_train_videos_per_class.png`).

*Figure 3.2.* Share of each test crime video that is actually crime
(`results/figures/eda_crime_coverage_hist.png`).

## References

- Sultani, W., Chen, C., & Shah, M. (2018). Real-world anomaly detection in surveillance videos. *CVPR*.
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning
  Research*, 9, 2579-2605.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
