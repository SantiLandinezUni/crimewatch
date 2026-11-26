<!--
Report Section 5.4, Error analysis (Carla). Every number comes from a printed output of
notebooks/06_error_analysis.ipynb (test split, thresholds and the main model chosen on validation).
Figures are in results/figures/.
-->

### 5.4 Error analysis

In this part we look at where the models go wrong on the test set. Because all the thresholds were fixed
on validation beforehand, the test videos are only described here and nothing is chosen with them. We
focus on EfficientNet-B0 (it had the best validation AUC and it is the model behind the app) and then
check whether the other five models make the same mistakes.

**Overall.** EfficientNet-B0 catches 120 of the 140 test crimes, misses 20 and raises 27 false alarms
on the 150 normal videos. For an operator, about 1 in 5 normal clips would still end up in the review
queue. Not every model balances this in the same way. The CNN-LSTM raises the fewest false alarms (11)
but misses 27 crimes, whereas ResNet-18 catches the most (126) and pays for it with 28 false alarms.

**Which crimes are missed.** If we only count the classes with enough test videos, Shoplifting (16 of
21 caught) and RoadAccidents (18 of 23) are the ones missed most often (Figure 5.x). In the EDA these
two already had the shortest crimes (median 5.7 s and 3.0 s). Arrest and Robbery look even worse (3 of
5). With five videos per class, though, one video more or less moves the recall by 20 points, which is
too much to trust. Shoplifting is the case we worry about most, because it is the main one in a
shopping centre and about 1 in 4 of those videos gets no alert. Our first idea was that the missed
videos would be the ones where the crime is only a small part of the footage. It turned out the crime
share is almost the same for caught and missed crimes (median 14.5 % vs 13.0 %). We think it has more
to do with what the crime looks like. A shoplifting clip, for example, looks a lot like normal shopping.

**What causes false alarms.** From the EDA we had three warnings. Length is the one that shows up most
clearly. In the longest quarter of normal videos (from 2 minutes to 1 hour) 28.9 % become false alarms,
against 8.1 % to 18.9 % in the other quarters, and five of our six models show this. MIL is the
exception (10.5 % vs 16.1 %). We believe this comes from its ranking loss, since during training it
pushes down the highest-scoring segment of every normal video. With only 4 of 38 videos, we can't be
completely sure. Night footage behaves as we feared (2 of 4 black-and-white and 4 of 8 dark normal videos
are flagged, against 17.1 % and 16.2 % of the rest). Still, there are so few of these videos in test
that we don't draw a conclusion from them. The last warning was the shortcut risk of Section 3.5. Inside
the colour videos the model reaches an AUC of 0.906, and inside the black-and-white ones 0.806. Both
are well above the 0.70 that camera properties alone reached, so the model is doing more than
recognising the type of camera.

**Pointing to the moment.** An operator needs to know *when* to look, not only *which* video. For
EfficientNet-B0, the top segment of a crime video falls inside the crime 42.1 % of the time. A random
segment would get 32.1 %. MIL is the best at this (48.6 %), which we expected because it is the only
model trained to find the most suspicious part of each video. Something we found interesting is that
the top segment lands inside the crime even more often in the missed crimes (45.0 %). In other words,
the model often reacts at the right moment, and that reaction gets lost once all the segments are
averaged into one video score. Two examples are in Figure 5.y. In a caught Explosion video the score
stays close to 1 from start to end, not only during the explosion. The missed Shoplifting video is the
opposite (the score stays close to 0 even during the 4 seconds of the crime).

**Comparison with Sultani et al. (2018).** The paper that introduced UCF-Crime does not report a
video-level AUC. That leaves two numbers we can compare on the same 290 test videos. In frame-level
AUC all six of our models are higher (77.5 % to 80.7 %, against 75.41 %). Our MIL is the fairest
comparison, as it uses the same ranking loss, and it reaches 80.7 %. On false alarms at a 0.5
threshold their method is slightly better (1.9 % against 3.1 % for our MIL). A big part of our gain
probably comes from the features (I3D, published by Tian et al. (2021), instead of C3D). We also
changed the frame rate, the segments and the amount of training data at the same time, which makes it
impossible to tell how much each change helped. We are in the same range as the original paper and a
bit better at finding the moment of the crime.

**What it means for the product.** On paper MIL would be the better fit, since it points to the moment
more often and handles long videos better. It reads I3D features, however, and we only have those
because we downloaded them for UCF-Crime (we can't compute them yet for a new clip). That is why the
app uses EfficientNet-B0. The app doesn't show which crime it is either. Only the 14-class model
tries to name the crime, and although it detects crime almost as well as the binary models (ROC-AUC
0.897), it gets the type right far less often (macro-F1 0.209, and 0 for Shoplifting, where 15 of its 21 test videos
were labelled Robbery). For an operator
a wrong label would be more misleading than no label at all. Whichever model is used, a person still has to check every flagged clip and
take the timeline as a hint of where to look, not as the exact moment.

*Figure 5.x.* Recall per crime class of EfficientNet-B0 on the test set (number of test videos in
brackets). File `results/figures/err_recall_by_class.png`.

*Figure 5.y.* Segment scores over time for the caught crime with the highest score (Explosion004) and
the missed crime with the lowest score (Shoplifting033). The shaded area is the annotated crime. Files
`results/figures/err_timeline_caught.png` and `results/figures/err_timeline_missed.png`.
