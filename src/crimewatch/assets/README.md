# Bundled model files

## face_detection_yunet_2023mar.onnx

- What: YuNet, a tiny (~230 KB) face *detector* used only by `crimewatch.privacy.blur_faces`
  to find face boxes so they can be blurred. It is never used to recognise or identify anyone.
- Source: OpenCV Model Zoo,
  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
  (downloaded 2026-11-08, SHA-256
  `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`).
- Licence: MIT, copyright (c) 2020 Shiqi Yu. Full text in `LICENSE_YuNet.txt`.
- Citation:
  Wu, W., Peng, H., & Yu, S. (2023). YuNet: A tiny millisecond-level face detector.
  *Machine Intelligence Research*, 20(5), 656-665.

If the file is missing, `crimewatch.privacy` falls back to OpenCV's bundled Haar cascade
(`haarcascade_frontalface_default.xml`; Viola & Jones, CVPR 2001).
