<!--
Draft v1, Santi, 11 Nov 2026. Branch santi/report-drafts.
Placement: the outline has no slot for this yet. Agree with Carla (Section 3, "Preprocessing") and
Hamza (page budget) whether it becomes a subsection of 3 or an appendix.
Sources of the numbers: data/README.md (run results: section "Pipeline runs", copied from the cluster
logs), README.md (steps 7-8), scripts/*.slurm, scripts/verify_download.sh.
-->

# Data pipeline: from the official archive to cached features

**Source.** We use the official UCF-Crime release (Sultani, Chen & Shah, 2018): a single 103 GB
archive from the authors' server, not a third-party copy. Because the server's certificate chain is
broken, we verified the file ourselves: its exact size, and the CRC checksum the zip format stores
for every file inside it. All 1,900 official videos (1,610 in `Anomaly_Train.txt`, 290 in
`Anomaly_Test.txt`) were found exactly once; the 50 videos in `Normal_Videos_event`, which appear in
neither split file, were skipped.

**Frame extraction.** FFmpeg decodes each video into JPEG frames at 2 frames per second, resized to
224 × 224 pixels. The events in UCF-Crime unfold over seconds, so a higher rate would mostly add
near-identical frames at a large cost in storage and compute; for a 30 fps source, 2 fps keeps one
frame in fifteen. At this rate a segment of 16 frames covers 8 s, the unit every model scores.
224 × 224 is the input size of the ImageNet-pretrained backbones (He et al., 2016). Frames are
resized rather than centre-cropped, so nothing at the edges of the camera view is lost.

**Sharding on the IE cluster.** Extraction ran as a SLURM array job of 8 CPU tasks. Each video is
assigned to a task from a hash of its identifier, so a failed task can be re-run on its own. Videos
are copied out of the archive only when their turn comes and deleted once their frames are saved, so
the footage is never stored twice. The job processed all 1,900 videos in about 6 minutes with
0 failures, producing 17 GB of frames and one metadata row per video, checked against the split
files when the tasks are merged.

**ResNet-18 features.** Every frame passes once through an ImageNet-pretrained ResNet-18
(He et al., 2016) without its classification layer, giving a 512-dimensional vector stored in
float16. We cache these vectors because the baseline and the temporal models keep the backbone
frozen: computing them once replaces a CNN forward pass at every training epoch, which makes training
feasible on laptops, and float16 halves the disk space at a precision sufficient for these inputs.
The backbone was never trained on UCF-Crime, so caching introduces no leakage between splits.
The features were computed by 4 GPU tasks, at most 2 running at a time, each taking between 3:20 and
6:21 minutes, and cover all 1,900 videos.

**Public I3D features.** For the MIL extension we follow most weakly supervised work on UCF-Crime and
use 10-crop I3D features (Carreira & Zisserman, 2017) distributed as RTFM's features (Tian et al., 2021).
RTFM's own links no longer work, so we use a public Hugging Face mirror, pinned to one commit and
verified with a SHA-256 checksum per file. That the mirror holds RTFM's own features rests only on
its branch name and commit message, since the originals can no longer be compared. We average the
10 crops into one 2048-dimensional vector per segment (float16, 495 MB instead of 9.3 GB).
Coverage is complete: 1,900 of 1,900 videos, each in its correct official split.

**Reproducibility.** Each step is a package module with a command-line entry point and a matching
SLURM script, and all paths come from one configuration file, so the same code runs on a laptop and
on the cluster. Jobs are resumable: outputs are written to temporary files and renamed only when
complete, and finished videos are skipped. Every module has unit tests on small synthetic data that
run on a CPU in seconds. Videos, frames and features are never committed and are shared only within
the team, as the dataset's research-only licence requires.

## References for this section

- Carreira, J., & Zisserman, A. (2017). Quo Vadis, Action Recognition? A New Model and the Kinetics
  Dataset. *CVPR*. I3D ResNet-50 implementation: <https://github.com/Tushar-N/pytorch-resnet3d>.
- FFmpeg (accessed November 2026). <https://ffmpeg.org>.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
  Weights: torchvision `ResNet18_Weights.IMAGENET1K_V1`,
  <https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html>.
- jinmang2 (accessed November 2026). *ucf_crime_tencrop_i3d_seg32* [dataset], branch `authors`,
  commit `79a6542a44a09b377bafb7cf596230e0703b0b8d`.
  <https://huggingface.co/datasets/jinmang2/ucf_crime_tencrop_i3d_seg32>.
- Sultani, W., Chen, C., & Shah, M. (2018). Real-world Anomaly Detection in Surveillance Videos.
  *CVPR*. <https://www.crcv.ucf.edu/projects/real-world/>.
- Tian, Y., Pang, G., Chen, Y., Singh, R., Verjans, J. W., & Carneiro, G. (2021). Weakly-supervised
  Video Anomaly Detection with Robust Temporal Feature Magnitude Learning. *ICCV*.
  <https://github.com/tianyu0207/RTFM>.
