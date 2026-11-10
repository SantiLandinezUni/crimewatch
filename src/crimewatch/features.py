"""Video features: ResNet-18 features we compute from the frames, and downloaded I3D features for MIL.

ResNet-18: every frame (224x224 JPEG) goes through an ImageNet-pretrained ResNet-18 without its last
layer, giving a 512-number summary of the image. The features of one video are saved as
<features dir>/resnet18/<video_id>.npy with shape (n_frames, 512) in float16.

I3D: we do not compute these. scripts/download_i3d.slurm downloads the 10-crop I3D features of
UCF-Crime into <features dir>/i3d/{train,test}/<video_id>_i3d.npy, and --export-i3d-mean averages the
10 crops into a small float16 copy in <features dir>/i3d_mean/ for the team. load_i3d reads either one.
Shapes, source and licence: data/README.md, "I3D features".

Usage:
    python -m crimewatch.features --download-weights        # once, on a machine with internet
    python -m crimewatch.features --max-videos 5            # laptop test
    python -m crimewatch.features --shard $SLURM_ARRAY_TASK_ID --num-shards 4 --num-workers 4
    python -m crimewatch.features --export-i3d-mean         # i3d/ -> i3d_mean/
    python -m crimewatch.features --check-i3d [raw|mean]    # are all 1900 videos there? (default: mean)

Pretrained weights: torchvision ResNet18_Weights.IMAGENET1K_V1
(https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), the ResNet-18 of
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.

I3D features: released by Tian, Y. et al. (2021). Weakly-supervised Video Anomaly Detection with Robust
Temporal Feature Magnitude Learning. ICCV (https://github.com/tianyu0207/RTFM), extracted with the
I3D ResNet-50 of https://github.com/Tushar-N/pytorch-resnet3d (Carreira, J., & Zisserman, A. (2017).
Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset. CVPR). RTFM's own links are dead,
so we download a third-party copy: https://huggingface.co/datasets/jinmang2/ucf_crime_tencrop_i3d_seg32
(branch "authors"). resample_segments follows process_feat in RTFM's utils.py.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from crimewatch import config
from crimewatch.frames import ANNOTATION_FILES
from crimewatch.utils import get_device, set_seed, shard_items

log = logging.getLogger(__name__)

FEATURE_NAME: str = "resnet18"
FEATURE_DIM: int = 512
# Mean and standard deviation of the ImageNet training images, per RGB channel. The network was
# trained on images normalised this way, so our frames must be normalised the same way.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Frames are already 224x224, so only convert to a tensor and normalise. The weights' default
# transforms (resize to 256, crop 224) are not used: they would cut off the edges of the frame.
FRAME_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),  # HxWx3 uint8 in [0, 255] -> 3xHxW float in [0, 1]
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class FrameFolder(Dataset):
    """The JPEG frames of one video, in time order, as normalised tensors."""

    def __init__(self, frame_dir: str | Path) -> None:
        self.paths = sorted(Path(frame_dir).glob("*.jpg"))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as img:
            return FRAME_TRANSFORM(img.convert("RGB"))


def load_resnet18(pretrained: bool = True) -> nn.Module:
    """Return ResNet-18 without its classification layer, in evaluation mode.

    The last layer (fc) turns the 512 numbers of the global average pooling into 1000 ImageNet
    class scores. Replacing it with nn.Identity makes the network output those 512 numbers directly.

    Args:
        pretrained: load the ImageNet weights (IMAGENET1K_V1). False gives random weights, which
            the tests use so they never download anything.

    Returns:
        The network, mapping (batch, 3, 224, 224) to (batch, 512).
    """
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Identity()
    return model.eval()


def download_weights() -> Path:
    """Download the ResNet-18 weights into the torch cache, so jobs on nodes without internet find them.

    The cache is ~/.cache/torch by default; set TORCH_HOME to move it (e.g. to shared cluster storage).

    Returns:
        The folder where the weights were saved.
    """
    ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
    return Path(torch.hub.get_dir()) / "checkpoints"


def extract_video_features(model: nn.Module, frame_dir: str | Path, device: torch.device,
                           batch_size: int = 128, num_workers: int = 0) -> np.ndarray:
    """Return the ResNet-18 feature of every frame of one video.

    Args:
        model: network from load_resnet18, already on `device`.
        frame_dir: folder with the video's JPEG frames.
        device: where to run the network (from get_device()).
        batch_size: frames per forward pass. Larger is faster until the GPU memory is full.
        num_workers: processes reading JPEGs in parallel (0 = in the main process). On the cluster,
            reading JPEGs is often slower than the GPU, so 4-8 workers help there.

    Returns:
        float16 array of shape (n_frames, 512), one row per frame in time order.
    """
    loader = DataLoader(FrameFolder(frame_dir), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    chunks = []
    with torch.inference_mode():  # no gradients: faster and uses less memory
        for batch in loader:
            chunks.append(model(batch.to(device)).float().cpu().numpy())
    if not chunks:
        return np.zeros((0, FEATURE_DIM), dtype=np.float16)
    # float16 halves the disk space; its ~3 significant digits are plenty for these features.
    return np.concatenate(chunks).astype(np.float16)


def find_frame_dirs(frames_dir: str | Path) -> list[Path]:
    """Return the finished frame folders (one per video), sorted; unfinished '.tmp' folders are skipped."""
    return sorted(d for d in Path(frames_dir).iterdir() if d.is_dir() and not d.name.endswith(".tmp"))


def save_features(features: np.ndarray, path: str | Path) -> None:
    """Save an array atomically: write a temporary file, then rename it, so a killed job never leaves half a file."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, features)
    os.replace(tmp, path)


# ---------------------------------------------------------------- I3D features (downloaded, not computed here)

I3D_CROPS: int = 10    # 10-crop: 4 corners + centre, and the same 5 mirrored
I3D_DIM: int = 2048    # output size of the I3D ResNet-50
I3D_SPLITS: tuple[str, ...] = ("train", "test")  # official splits; our val videos are inside train/
# The release stores the crops on a different axis in each split: train files are (10, 32, 2048)
# (crops, segments, features) and test files are (T, 10, 2048) (snippets, crops, features).
# The axis comes from the folder, not from the shape: a test video with 10 snippets would be (10, 10, 2048).
I3D_CROP_AXIS: dict[str, int] = {"train": 0, "test": 1}


def i3d_path(video_id: str, i3d_dir: str | Path = config.I3D_MEAN_DIR) -> tuple[Path, str]:
    """Return the I3D file of a video and the official split folder it is in ('train' or 'test').

    The release names files <video_id>_i3d.npy, e.g. Abuse001_x264_i3d.npy for our video_id Abuse001_x264.

    Raises:
        FileNotFoundError: if the video is in neither <i3d_dir>/train nor <i3d_dir>/test.
    """
    for split in I3D_SPLITS:
        path = Path(i3d_dir) / split / f"{video_id}_i3d.npy"
        if path.exists():
            return path, split
    raise FileNotFoundError(f"No I3D features for {video_id} in {i3d_dir}/train or {i3d_dir}/test")


def i3d_shape_problem(shape: tuple[int, ...], split: str) -> str | None:
    """Return what is wrong with the shape of an I3D array, or None if it is fine.

    Raw files are 3-D with I3D_CROPS crops on the axis of their split; averaged files are 2-D
    (n_segments, I3D_DIM). Both need at least one segment and I3D_DIM numbers per segment.
    """
    if len(shape) == 3 and shape[I3D_CROP_AXIS[split]] != I3D_CROPS:
        return f"expected {I3D_CROPS} crops on axis {I3D_CROP_AXIS[split]} for {split}, got shape {shape}"
    if len(shape) not in (2, 3) or shape[-1] != I3D_DIM or 0 in shape:
        return f"expected (n, {I3D_DIM}) or a 10-crop array, got shape {shape}"
    return None


def average_crops(features: np.ndarray, split: str) -> np.ndarray:
    """Average the 10 crops of a raw I3D array; an already averaged (2-D) array is only converted to float32.

    Args:
        features: raw (10, 32, 2048) for train, raw (T, 10, 2048) for test, or averaged (n, 2048).
        split: 'train' or 'test', the folder the array came from.

    Returns:
        float32 array of shape (n_segments, 2048).

    Raises:
        ValueError: if the shape is not one of the above.
    """
    problem = i3d_shape_problem(features.shape, split)
    if problem:
        raise ValueError(problem)
    if features.ndim == 3:
        features = features.mean(axis=I3D_CROP_AXIS[split], dtype=np.float32)
    return features.astype(np.float32)


def resample_segments(features: np.ndarray, n_segments: int = 32) -> np.ndarray:
    """Average consecutive rows into n_segments equal parts of the video, as RTFM does (process_feat).

    The official train features already have 32 segments; test features have one row per 16-frame
    snippet. Resampling test videos to 32 segments too lets a model score val and test the same way.
    A video with fewer rows than n_segments repeats rows instead of averaging.

    Args:
        features: (T, D) array, one row per snippet in time order.
        n_segments: number of output rows.

    Returns:
        float32 array of shape (n_segments, D).
    """
    edges = np.linspace(0, len(features), n_segments + 1).astype(int)  # floor, like RTFM
    out = np.empty((n_segments, features.shape[1]), dtype=np.float32)
    for i, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        out[i] = features[start:end].mean(axis=0) if end > start else features[start]
    return out


def load_i3d(video_id: str, i3d_dir: str | Path = config.I3D_MEAN_DIR, n_segments: int | None = None) -> np.ndarray:
    """Return the I3D features of one video, averaged over the 10 crops.

    Works on both folders: i3d_mean/ (the default, already averaged, what teammates have) and the raw
    i3d/ on the cluster (pass i3d_dir=config.I3D_DIR; the crops are averaged here).

    Args:
        video_id: our video_id, e.g. 'Abuse001_x264'.
        i3d_dir: folder with train/ and test/ subfolders.
        n_segments: if given, average the rows into this many equal parts (see resample_segments).

    Returns:
        float32 array of shape (32, 2048) for official train videos (ours: train + val) and
        (T, 2048) for test videos, T = number of 16-frame snippets; (n_segments, 2048) if given.
    """
    path, split = i3d_path(video_id, i3d_dir)
    features = average_crops(np.load(path), split)
    return resample_segments(features, n_segments) if n_segments else features


def export_i3d_mean(src: str | Path = config.I3D_DIR, dst: str | Path = config.I3D_MEAN_DIR) -> int:
    """Save the crop-averaged features of every raw I3D file as float16, with the same folders and names.

    This cuts ~10 GB to ~0.5 GB (10 times fewer numbers, half the bytes each), small enough to share.
    Videos that already have an averaged file are skipped, so a killed run can simply be re-run.

    Returns:
        The number of files written.
    """
    written = 0
    for split in I3D_SPLITS:
        src_dir, dst_dir = Path(src) / split, Path(dst) / split
        if not src_dir.is_dir():
            log.warning("%s does not exist, skipped", src_dir)
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        for path in sorted(src_dir.glob("*_i3d.npy")):
            if (dst_dir / path.name).exists():
                continue
            save_features(average_crops(np.load(path), split).astype(np.float16), dst_dir / path.name)
            written += 1
    log.info("Wrote %d crop-averaged I3D files to %s", written, dst)
    return written


def official_video_ids(annotations_dir: str | Path = config.ANNOTATIONS_DIR) -> dict[str, str]:
    """Return {video_id: 'train' or 'test'} for every video in Anomaly_Train.txt and Anomaly_Test.txt."""
    ids: dict[str, str] = {}
    for split, name in zip(I3D_SPLITS, ANNOTATION_FILES):
        path = Path(annotations_dir) / name
        if path.exists():
            ids |= {Path(line.strip()).stem: split for line in path.read_text().splitlines() if line.strip()}
    return ids


def check_i3d(i3d_dir: str | Path = config.I3D_MEAN_DIR, annotations_dir: str | Path = config.ANNOTATIONS_DIR) -> dict:
    """Check that every official video has an I3D file, in the right split folder and with a valid shape.

    Only the header of each .npy is read (mmap_mode="r"), so checking 10 GB takes seconds.

    Returns:
        Dict with
            n_expected: videos in Anomaly_Train.txt + Anomaly_Test.txt (1900).
            n_found: of those, how many have a file.
            missing: video_ids without a file.
            wrong_split: video_ids whose file is in the other split folder (would mix train and test).
            bad_shape: {video_id: problem} for files with an unexpected shape.
    """
    expected = official_video_ids(annotations_dir)
    missing, wrong_split, bad_shape = [], [], {}
    for video_id, split in sorted(expected.items()):
        try:
            path, found_split = i3d_path(video_id, i3d_dir)
        except FileNotFoundError:
            missing.append(video_id)
            continue
        if found_split != split:
            wrong_split.append(video_id)
        problem = i3d_shape_problem(np.load(path, mmap_mode="r").shape, found_split)
        if problem:
            bad_shape[video_id] = problem
    return {"n_expected": len(expected), "n_found": len(expected) - len(missing),
            "missing": missing, "wrong_split": wrong_split, "bad_shape": bad_shape}


def print_i3d_report(report: dict, i3d_dir: str | Path) -> bool:
    """Print the result of check_i3d and return True if every official video has a valid file."""
    print(f"I3D features in {i3d_dir}")
    print(f"  official videos: {report['n_expected']}, with features: {report['n_found']}")
    print(f"  missing:         {len(report['missing'])} {report['missing'][:10]}")
    print(f"  wrong split:     {len(report['wrong_split'])} {report['wrong_split'][:10]}")
    print(f"  bad shape:       {len(report['bad_shape'])} {list(report['bad_shape'].items())[:3]}")
    ok = report["n_expected"] > 0 and not (report["missing"] or report["wrong_split"] or report["bad_shape"])
    print("OK: every official video has valid I3D features." if ok else "PROBLEM: see the lines above.")
    return ok


# ---------------------------------------------------------------- command line

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Cache ResNet-18 features of the extracted frames; prepare I3D features.")
    parser.add_argument("--frames-dir", type=Path, default=config.FRAMES_DIR, help="root folder of the frames")
    parser.add_argument("--output", type=Path, default=config.FEATURES_DIR, help="root folder of the features")
    parser.add_argument("--max-videos", type=int, default=None, help="only process the first N videos (quick tests)")
    parser.add_argument("--shard", type=int, default=0, help="index of this job (0 .. num-shards - 1)")
    parser.add_argument("--num-shards", type=int, default=1, help="total number of parallel jobs")
    parser.add_argument("--batch-size", type=int, default=128, help="frames per forward pass")
    parser.add_argument("--num-workers", type=int, default=0, help="processes reading JPEGs")
    parser.add_argument("--download-weights", action="store_true", help="only download the weights and exit")
    parser.add_argument("--random-weights", action="store_true", help=argparse.SUPPRESS)  # tests only
    i3d = parser.add_argument_group("I3D features (downloaded by scripts/download_i3d.slurm)")
    i3d.add_argument("--export-i3d-mean", action="store_true", help="average the crops: i3d/ -> i3d_mean/")
    i3d.add_argument("--check-i3d", nargs="?", const="mean", choices=["raw", "mean"],
                     help="check that all official videos have features (default: mean)")
    i3d.add_argument("--i3d-dir", type=Path, default=config.I3D_DIR, help="raw 10-crop features")
    i3d.add_argument("--i3d-mean-dir", type=Path, default=config.I3D_MEAN_DIR, help="crop-averaged features")
    i3d.add_argument("--annotations-dir", type=Path, default=config.ANNOTATIONS_DIR,
                     help="folder with Anomaly_Train.txt and Anomaly_Test.txt")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Compute the features of every frame folder of this shard that has no .npy yet."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.download_weights:
        log.info("ResNet-18 weights cached in %s", download_weights())
        return 0
    if args.export_i3d_mean:
        export_i3d_mean(args.i3d_dir, args.i3d_mean_dir)
    if args.check_i3d:
        i3d_dir = args.i3d_dir if args.check_i3d == "raw" else args.i3d_mean_dir
        return 0 if print_i3d_report(check_i3d(i3d_dir, args.annotations_dir), i3d_dir) else 1
    if args.export_i3d_mean:
        return 0

    set_seed(config.SEED)
    out_dir = args.output / FEATURE_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_dirs = shard_items(find_frame_dirs(args.frames_dir), args.shard, args.num_shards, key=lambda d: d.name)
    frame_dirs = frame_dirs[:args.max_videos]
    todo = [d for d in frame_dirs if not (out_dir / f"{d.name}.npy").exists()]  # resumable
    log.info("Shard %d/%d: %d videos, %d already done", args.shard, args.num_shards,
             len(frame_dirs), len(frame_dirs) - len(todo))
    if not todo:
        return 0

    device = get_device()
    model = load_resnet18(pretrained=not args.random_weights).to(device)
    log.info("Device: %s", device)
    for frame_dir in todo:
        start = time.perf_counter()
        features = extract_video_features(model, frame_dir, device, args.batch_size, args.num_workers)
        save_features(features, out_dir / f"{frame_dir.name}.npy")
        log.info("%-28s %s  %.1fs", frame_dir.name, features.shape, time.perf_counter() - start)
    return 0


if __name__ == "__main__":
    sys.exit(main())
