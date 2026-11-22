<!--
Report Section 5.4, Error analysis (Carla). Every number comes from a printed output of
notebooks/06_error_analysis.ipynb (test split, thresholds and the main model chosen on validation).
Figures are in results/figures/.
-->

### 5.4 Error analysis

Here we look at where the models go wrong on the test set. Every threshold was already fixed on
validation, which means the test videos are only described and nothing is chosen with them. We study
EfficientNet-B0 in detail, since it had the best validation AUC and it is the model the app uses, and
then check whether the other five models make the same mistakes.

**Overall.** EfficientNet-B0 catches 120 of the 140 test crimes, misses 20 and raises 27 false alarms
on the 150 normal videos. In practice about 1 in 5 normal clips would still reach the operator's review
queue. The other models make different trade-offs. The CNN-LSTM raises the fewest false alarms (11) but
misses 27 crimes, while ResNet-18 catches the most (126) at the cost of 28 false alarms.

**Which crimes are missed.** Among the classes with enough test videos, Shoplifting (16 of 21 caught)
and RoadAccidents (18 of 23) are missed the most (Figure 5.x). These were also the two classes with the
shortest crimes in the EDA (median 5.7 s and 3.0 s). Arrest and Robbery look even worse (3 of 5),
although with only five videos each, one video more or less moves the recall by 20 points. We don't read
much into them.
This matters for our users, because shoplifting is the main case in a shopping centre and about 1 in 4
of those videos gets no alert. We first expected the misses to be the videos where the crime fills only
a small part of the footage. However, the crime share is almost the same for caught and missed crimes
(median 14.5 % vs 13.0 %). What seems to matter more is what the crime looks like, and a shoplifting
clip looks a lot like normal shopping.

**What causes false alarms.** The EDA gave us three warnings, and we checked each one. Length is the
clearest. In the longest quarter of normal videos (from 2 minutes to 1 hour) 28.9 % become false
alarms, against 8.1 % to 18.9 % in the other quarters, and the same pattern appears in five of the six
models. MIL is the exception (10.5 % vs 16.1 %). A likely reason is its ranking loss, which during
training pushes down the most suspicious segment of every normal video. With only 4 of 38 videos we
can't be sure of it. Night footage goes in the direction we feared (2 of 4 black-and-white and 4
of 8 dark normal videos are flagged, against 17.1 % and 16.2 % of the rest). Still, there are so few
of these videos in test that we can't draw a conclusion. Finally, we tested the shortcut risk of
Section 3.5. Inside the colour videos the model reaches an AUC of 0.906 and inside the black-and-white
ones 0.806, both well above the 0.70 that camera properties alone reached. The model is therefore not
just recognising the type of camera.

**Pointing to the moment.** An operator needs to know *when* to look, not only *which* video. The most
suspicious segment of EfficientNet-B0 falls inside the crime in 42.1 % of the crime videos, compared
with 32.1 % for a random segment. MIL does best here (48.6 %), which makes sense because it is the only
model trained to find the most suspicious segment. Something we found interesting is that in the missed
crimes the top segment is inside the crime even more often (45.0 %). In many of them the model does
react at the right moment, and that reaction gets lost when the segments are averaged into one video
score. Figure 5.y shows two examples. In a caught Explosion video the score stays close to 1 for the
whole video, not only during the explosion. The missed Shoplifting video is the opposite (the score
stays close to 0 even during the 4 seconds of the crime).

**Comparison with Sultani et al. (2018).** Since the paper that introduced UCF-Crime does not report
a video-level AUC, we compare the two numbers it gives on the same 290 test videos. All six of our
models reach a higher frame-level AUC (77.5 % to 80.7 %, against 75.41 %). Our MIL is the fairest
comparison, as it uses the same ranking loss, and it reaches 80.7 %. On false alarms at a 0.5
threshold, on the other hand, their method is slightly better (1.9 % against 3.1 % for our MIL). Much
of our gain probably comes from the features (I3D, published by Tian et al. (2021), instead of C3D).
We also changed the frame rate, the segments and the amount of training data at the same time, which
makes it impossible to tell how much each change helped. Overall we are in the same range as the original paper and
a bit better at finding the moment of the crime.

**What it means for the product.** MIL points to the moment more often and copes better with long
videos. The problem is that it reads I3D features, which we downloaded for UCF-Crime and cannot yet compute for
new clips. That is why the app uses EfficientNet-B0. With either model a person still has to check every
flagged clip, and the timeline is a hint of where to look rather than the exact moment.

*Figure 5.x.* Recall per crime class of EfficientNet-B0 on the test set (number of test videos in
brackets). File `results/figures/err_recall_by_class.png`.

*Figure 5.y.* Segment scores over time for the caught crime with the highest score (Explosion004) and
the missed crime with the lowest score (Shoplifting033). The shaded area is the annotated crime. Files
`results/figures/err_timeline_caught.png` and `results/figures/err_timeline_missed.png`.
