# 5.5 Error analysis

Here we look at where the models go wrong on the test set. Every threshold was fixed on validation
beforehand. The test videos are therefore only described. We focus on EfficientNet-B0 (best validation AUC and
the model behind the app) and then check whether the other five models make the same mistakes. The
numbers come from our error-analysis notebook, computed from the results each model saved.

## Which crimes are missed

EfficientNet-B0 catches 120 of the 140 test crimes, misses 20 and raises 27 false alarms on the 150
normal videos. For an operator, about 1 in 5 normal clips would still reach the review queue. If we only
count the classes with enough test videos, Shoplifting (16 of 21 caught) and RoadAccidents (18 of 23)
are the ones missed most often (Figure 5.1). In the EDA these two already had the shortest crimes.
Shoplifting worries us most, being the main case in a shopping centre. The crime share is almost the
same for caught and missed crimes (median 14.5 % vs 13.0 %), which points to what the crime looks like
rather than how much of the video it fills.

## What causes false alarms

Length is the warning from the EDA that shows up most clearly. In the longest quarter of normal videos
28.9 % become false alarms, against 8.1 % to 18.9 % in the other quarters and five of our six models
show the same pattern. MIL is the exception (10.5 % vs 16.1 %), probably because during training its
ranking loss pushes down the highest-scoring segment of every normal video. Night footage behaves as we
feared (2 of 4 black-and-white normal videos are flagged). Still, there are too few of these videos in
test to conclude anything. Inside the colour and the black-and-white videos the model still reaches
an AUC of 0.906 and 0.806. Both are well above the 0.70 of camera properties alone, so the model is
doing more than recognising the camera.

## Pointing to the moment

For EfficientNet-B0 the top segment
of a crime video falls inside the crime 42.1 % of the time, compared with 32.1 % for a random segment.
MIL does best here (48.6 %), which we expected since it is the only model trained to find the most
suspicious segment. Something we found interesting is that in the missed crimes the top segment lands
inside the crime even more often (45.0 %). In other words, the model often reacts at the right moment
and that reaction gets lost once all the segments are averaged into one video score.

## Why the model can't tell crime types apart

Only the 14-class model tries to name the crime. It detects crime almost as well as the binary models
(ROC-AUC 0.897) but gets the type right far less often (macro-F1 0.209). Its mistakes follow what the
scene looks like. For example, 15 of the 21 Shoplifting videos were labelled Robbery (both happen in
shops) and Explosion was taken for Arson as often as it was recognised (4 and 3 of 21). We see three
main reasons. Each crime class has very few training videos (25 for Shoplifting in our training split,
against 680 for Normal). Every frame of a crime video also carries the video's label, even though most
of it is normal footage. Finally, the types differ in what people do over several seconds rather than
in what a single frame shows. That is why the app shows how likely a clip is to be a crime and when,
but not the type of crime.

## Comparison with Sultani et al. (2018)

The original paper does not report a video-level AUC. Instead, we compare frame-level AUC and false
alarms at a 0.5 threshold on the same 290 test videos. All six of our models have a higher frame-level AUC (77.5 %
to 80.7 %, against 75.41 %). The fairest comparison is with our MIL because it follows the same method.
It reaches 80.7 %, while their method raises slightly fewer false alarms at 0.5 (1.9 % against 3.1 %).
Much of our gain probably comes from better features (I3D from Tian et al. (2021) instead of C3D),
although we also changed the frame rate, the segments and the training data at the same time.

*Figure 5.1.* Recall per crime class of EfficientNet-B0 on the test set, with the number of test videos
in brackets (`results/figures/err_recall_by_class.png`).

## References

- Sultani, W., Chen, C., & Shah, M. (2018). Real-world anomaly detection in surveillance videos. *CVPR*.
- Tian, Y., Pang, G., Chen, Y., Singh, R., Verjans, J. W., & Carneiro, G. (2021). Weakly-supervised
  video anomaly detection with robust temporal feature magnitude learning. *ICCV*.
