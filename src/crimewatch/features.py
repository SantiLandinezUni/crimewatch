"""Compute and cache ResNet-18 features of the frames, so models train on small arrays instead of images.

Every frame (224x224 JPEG) goes through an ImageNet-pretrained ResNet-18 without its last layer,
giving a 512-number summary of the image. The features of one video are saved as
<features dir>/resnet18/<video_id>.npy with shape (n_frames, 512) in float16.

Usage:
    python -m crimewatch.features --download-weights        # once, on a machine with internet
    python -m crimewatch.features --max-videos 5            # laptop test
    python -m crimewatch.features --shard $SLURM_ARRAY_TASK_ID --num-shards 4 --num-workers 4

Pretrained weights: torchvision ResNet18_Weights.IMAGENET1K_V1
(https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), the ResNet-18 of
He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Cache ResNet-18 features of the extracted frames.")
    parser.add_argument("--frames-dir", type=Path, default=config.FRAMES_DIR, help="root folder of the frames")
    parser.add_argument("--output", type=Path, default=config.FEATURES_DIR, help="root folder of the features")
    parser.add_argument("--max-videos", type=int, default=None, help="only process the first N videos (quick tests)")
    parser.add_argument("--shard", type=int, default=0, help="index of this job (0 .. num-shards - 1)")
    parser.add_argument("--num-shards", type=int, default=1, help="total number of parallel jobs")
    parser.add_argument("--batch-size", type=int, default=128, help="frames per forward pass")
    parser.add_argument("--num-workers", type=int, default=0, help="processes reading JPEGs")
    parser.add_argument("--download-weights", action="store_true", help="only download the weights and exit")
    parser.add_argument("--random-weights", action="store_true", help=argparse.SUPPRESS)  # tests only
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Compute the features of every frame folder of this shard that has no .npy yet."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.download_weights:
        log.info("ResNet-18 weights cached in %s", download_weights())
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
