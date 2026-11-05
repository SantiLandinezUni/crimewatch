"""Turn each video into JPEG frames (2 fps, 224x224) and write one metadata row per video.

Usage (laptop, a few videos):
    python -m crimewatch.frames --max-videos 5 --workers 2
    python -m crimewatch.frames --merge

Usage (cluster, SLURM array job with 8 tasks reading the videos straight from the zip):
    python -m crimewatch.frames --check-zip UCF_Crimes.zip    # once: are all official videos in it?
    python -m crimewatch.frames --zip UCF_Crimes.zip --shard $SLURM_ARRAY_TASK_ID --num-shards 8 --delete-raw
    python -m crimewatch.frames --merge          # once, after all tasks have finished

With --zip, each video is copied out of the zip into the raw folder only when its turn comes, and
--delete-raw deletes it again once its frames are saved. So the full ~100 GB of videos is never on
disk twice. Only the videos listed in our Anomaly_Train.txt / Anomaly_Test.txt are taken (this skips
Normal_Videos_event and the zip's own, corrupted, split files).

Each video becomes a folder <frames dir>/<video_id>/ with 000001.jpg, 000002.jpg, ... and a
meta.json. Each shard writes its own CSV in <data dir>/metadata_shards/, so parallel jobs never
write the same file; --merge joins them into <data dir>/metadata.csv.
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

import pandas as pd

from crimewatch import config
from crimewatch.utils import shard_items

log = logging.getLogger(__name__)

METADATA_COLUMNS: list[str] = [
    "video_id", "rel_path", "class_name", "orig_fps", "n_frames", "duration_s",
    "width", "height", "n_extracted_frames",
]
SHARDS_DIR: Path = config.DATA_DIR / "metadata_shards"
ANNOTATION_FILES: tuple[str, ...] = ("Anomaly_Train.txt", "Anomaly_Test.txt")


# ---------------------------------------------------------------- names and paths

def find_videos(input_dir: str | Path) -> list[Path]:
    """Return every .mp4 file under input_dir (any depth), sorted so every job sees the same order."""
    return sorted(p for p in Path(input_dir).rglob("*.mp4") if p.is_file())


def rel_path_of(video_path: str | Path) -> str:
    """Return '<class folder>/<file name>', the format used in Anomaly_Train.txt and Anomaly_Test.txt.

    The zips add an extra top folder (Anomaly-Videos-Part-1/Abuse/Abuse001_x264.mp4), but the
    official split files list only the last two parts (Abuse/Abuse001_x264.mp4). Keeping only those
    two parts lets Fede's splits join on rel_path wherever the videos are stored.
    """
    path = Path(video_path)
    return f"{path.parent.name}/{path.name}"


def class_name_of(rel_path: str) -> str:
    """Return the class of a video from its folder: 'Abuse', ..., or 'Normal'.

    The normal videos live in folders such as Training_Normal_Videos_Anomaly and
    Testing_Normal_Videos_Anomaly; they all become 'Normal', as in config.CLASS_NAMES.
    """
    folder = rel_path.split("/")[0]
    return "Normal" if "normal" in folder.lower() else folder


def official_rel_paths(annotations_dir: str | Path = config.ANNOTATIONS_DIR) -> set[str]:
    """Return every rel_path listed in Anomaly_Train.txt and Anomaly_Test.txt (empty if the files are missing)."""
    official: set[str] = set()
    for name in ANNOTATION_FILES:
        path = Path(annotations_dir) / name
        if path.exists():
            official |= {line.strip() for line in path.read_text().splitlines() if line.strip()}
    return official


def check_against_annotations(rel_paths: list[str],
                              annotations_dir: str | Path = config.ANNOTATIONS_DIR) -> list[str]:
    """Warn about videos whose rel_path is not in the official split files, and return them.

    A video that is in neither Anomaly_Train.txt nor Anomaly_Test.txt cannot be joined with the
    splits, which usually means the folder structure is not <class folder>/<file>.mp4.

    Args:
        rel_paths: rel_path of each video.
        annotations_dir: folder with Anomaly_Train.txt and Anomaly_Test.txt.

    Returns:
        The rel_paths that were not found (empty list if all match).
    """
    official = official_rel_paths(annotations_dir)
    if not official:
        log.warning("No annotation files found in %s, rel_path check skipped", annotations_dir)
        return []
    missing = [r for r in rel_paths if r not in official]
    if missing:
        log.warning("%d of %d videos are not in the official split files, e.g. %s",
                    len(missing), len(rel_paths), missing[:5])
    else:
        log.info("All %d rel_paths match the official split files", len(rel_paths))
    return missing


# ---------------------------------------------------------------- videos inside the zip

def zip_videos(zip_path: str | Path) -> list[str]:
    """Return the name of every .mp4 inside a zip, e.g. 'UCF_Crimes/Videos/Abuse/Abuse001_x264.mp4', sorted.

    Only the zip's table of contents (stored at the end of the file) is read, so this takes seconds
    even for the 103 GB UCF_Crimes.zip.
    """
    with zipfile.ZipFile(zip_path) as zf:
        return sorted(n for n in zf.namelist() if n.endswith(".mp4"))


def unzip_video(zip_path: str | Path, member: str, raw_dir: str | Path) -> Path:
    """Copy one video out of the zip to <raw_dir>/<rel_path> and return its path.

    The video is written to a .tmp file and renamed at the end, so a killed job never leaves half a
    video that looks complete. Each call opens the zip itself, so several threads can unzip different
    videos at the same time.

    Args:
        zip_path: the zip file.
        member: name of the video inside the zip (from zip_videos).
        raw_dir: folder where the video is written.

    Returns:
        Path of the unzipped video.
    """
    out = Path(raw_dir) / rel_path_of(member)
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, 1024 * 1024)  # 1 MB at a time: never the whole video in memory
    tmp.replace(out)
    return out


def check_zip(zip_path: str | Path, annotations_dir: str | Path = config.ANNOTATIONS_DIR) -> dict:
    """Compare the videos in the zip with the official split files, without unzipping anything.

    Args:
        zip_path: the zip file.
        annotations_dir: folder with our Anomaly_Train.txt and Anomaly_Test.txt.

    Returns:
        Dict with
            folders: {folder inside the zip: (number of videos, size in GB)}, to see the layout.
            n_official: number of videos in Anomaly_Train.txt + Anomaly_Test.txt.
            found / missing: official rel_paths that are / are not in the zip (missing should be empty).
            skipped: videos in the zip that are not in the split files (e.g. Normal_Videos_event).
            duplicates: video_ids that appear more than once among the official videos (should be empty).
    """
    official = official_rel_paths(annotations_dir)
    folders: dict[str, list[float]] = {}
    used, skipped = [], []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if not info.filename.endswith(".mp4"):
                continue
            stats = folders.setdefault(str(PurePosixPath(info.filename).parent), [0, 0.0])
            stats[0] += 1
            stats[1] += info.file_size / 1e9
            (used if rel_path_of(info.filename) in official else skipped).append(info.filename)
    found = {rel_path_of(m) for m in used}
    counts = Counter(PurePosixPath(m).stem for m in used)
    return {
        "folders": {f: (int(n), round(gb, 2)) for f, (n, gb) in sorted(folders.items())},
        "n_official": len(official),
        "found": sorted(found),
        "missing": sorted(official - found),
        "skipped": skipped,
        "duplicates": sorted(v for v, n in counts.items() if n > 1),
    }


def print_zip_report(report: dict) -> bool:
    """Print the result of check_zip and return True if every official video is in the zip exactly once."""
    print("Folders with videos in the zip (videos, GB):")
    for folder, (n, gb) in report["folders"].items():
        print(f"  {folder:<60} {n:5d} {gb:8.2f}")
    print(f"Official videos (our Anomaly_Train.txt + Anomaly_Test.txt): {report['n_official']}")
    print(f"  found in the zip: {len(report['found'])}")
    print(f"  missing:          {len(report['missing'])} {report['missing'][:5]}")
    skipped_folders = sorted({str(PurePosixPath(m).parent) for m in report["skipped"]})
    print(f"Videos we skip (not in the split files): {len(report['skipped'])} in {skipped_folders}")
    print(f"Duplicate video_ids: {report['duplicates']}")
    ok = not report["missing"] and not report["duplicates"]
    print("OK: every official video is in the zip exactly once." if ok else "PROBLEM: see the lines above.")
    return ok


# ---------------------------------------------------------------- one video

def _parse_rate(rate: str) -> float:
    """Turn an ffprobe frame rate such as '30/1' or '30000/1001' into a float (0.0 if unknown)."""
    num, _, den = rate.partition("/")
    try:
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def read_video_metadata(video_path: str | Path) -> dict:
    """Read the original fps, number of frames, duration and resolution of a video with ffprobe.

    Args:
        video_path: path to the video.

    Returns:
        Dict with orig_fps, n_frames, duration_s, width and height.

    Raises:
        RuntimeError: if ffprobe cannot read the file.
    """
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=avg_frame_rate,r_frame_rate,nb_frames,width,height:format=duration",
           "-of", "json", str(video_path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        info = json.loads(out)
        stream = info["streams"][0]
    except (subprocess.CalledProcessError, KeyError, IndexError, json.JSONDecodeError) as err:
        raise RuntimeError(f"ffprobe could not read {video_path}") from err

    fps = _parse_rate(stream.get("avg_frame_rate", "0/0")) or _parse_rate(stream.get("r_frame_rate", "0/0"))
    n_frames = stream.get("nb_frames")
    if not str(n_frames).isdigit():
        # Some containers do not store the frame count: count the video packets instead (slower).
        count = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                                "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0",
                                str(video_path)], capture_output=True, text=True, check=True)
        n_frames = count.stdout.strip()
    return {
        "orig_fps": round(fps, 3),
        "n_frames": int(n_frames),
        "duration_s": round(float(info.get("format", {}).get("duration", 0.0)), 3),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }


def count_frames(frame_dir: str | Path) -> int:
    """Return the number of JPEG frames in a video's frame folder."""
    return len(list(Path(frame_dir).glob("*.jpg")))


def extract_frames(video_path: str | Path, out_dir: str | Path = config.FRAMES_DIR,
                   fps: int = config.FPS, size: int = config.IMG_SIZE) -> int:
    """Extract frames of one video as JPEGs into <out_dir>/<video_id>/ with ffmpeg.

    ffmpeg keeps `fps` frames per second (the fps filter) and resizes them to size x size (the
    scale filter). The 320x240 videos are squashed slightly rather than cropped, so nothing at the
    edges of the image is lost. JPEG quality 3 (scale 2-31, lower is better) keeps the files small
    with no visible loss.

    The frames are written to <video_id>.tmp/ first and the folder is renamed only when ffmpeg
    finishes, so a finished folder always means a complete video. If the folder already exists the
    video is skipped: this makes re-running a killed job safe (resumable).

    Args:
        video_path: path to the video.
        out_dir: root folder of all frames.
        fps: frames kept per second of video.
        size: width and height of the saved frames, in pixels.

    Returns:
        The number of frames in the video's folder.

    Raises:
        RuntimeError: if ffmpeg fails or produces no frames.
    """
    video_path = Path(video_path)
    final_dir = Path(out_dir) / video_path.stem
    if final_dir.is_dir():
        return count_frames(final_dir)

    tmp_dir = final_dir.with_name(final_dir.name + ".tmp")
    shutil.rmtree(tmp_dir, ignore_errors=True)  # leftovers from a killed run
    tmp_dir.mkdir(parents=True)
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video_path),
           "-vf", f"fps={fps},scale={size}:{size}", "-q:v", "3", str(tmp_dir / "%06d.jpg")]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as err:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"ffmpeg failed on {video_path}: {err.stderr.strip()}") from err

    n_extracted = count_frames(tmp_dir)
    if n_extracted == 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"ffmpeg produced no frames for {video_path}")
    tmp_dir.rename(final_dir)
    return n_extracted


def process_video(video_path: str | Path, out_dir: str | Path = config.FRAMES_DIR,
                  delete_raw: bool = False) -> dict:
    """Extract the frames of one video and return its metadata row.

    The row is also saved as meta.json in the video's frame folder, so a later run can rebuild the
    row without the original video (needed with --delete-raw).

    Args:
        video_path: path to the video.
        out_dir: root folder of all frames.
        delete_raw: delete the video once its frames and meta.json are safely written.

    Returns:
        Dict with the METADATA_COLUMNS of this video.
    """
    video_path = Path(video_path)
    meta_file = Path(out_dir) / video_path.stem / "meta.json"
    if meta_file.exists():
        row = json.loads(meta_file.read_text())
    else:
        rel_path = rel_path_of(video_path)
        row = {"video_id": video_path.stem, "rel_path": rel_path, "class_name": class_name_of(rel_path),
               **read_video_metadata(video_path)}
        row["n_extracted_frames"] = extract_frames(video_path, out_dir)
        tmp_file = meta_file.with_suffix(".json.tmp")
        tmp_file.write_text(json.dumps(row, indent=2))
        tmp_file.replace(meta_file)
    if delete_raw and video_path.exists():
        video_path.unlink()
    return row


def process_zip_video(zip_path: str | Path, member: str, raw_dir: str | Path,
                      out_dir: str | Path = config.FRAMES_DIR, delete_raw: bool = False) -> dict:
    """Unzip one video, extract its frames and return its metadata row (process_video for a video in the zip).

    If the video's meta.json already exists (finished in an earlier run), the row is read from it and
    nothing is unzipped, so re-running a killed job only redoes the missing videos.
    """
    meta_file = Path(out_dir) / PurePosixPath(member).stem / "meta.json"
    if meta_file.exists():
        return json.loads(meta_file.read_text())
    return process_video(unzip_video(zip_path, member, raw_dir), out_dir, delete_raw)


# ---------------------------------------------------------------- metadata CSVs

def shard_csv_path(shard: int, num_shards: int, shards_dir: str | Path = SHARDS_DIR) -> Path:
    """Return the CSV file of one shard, e.g. metadata_shard003_of008.csv."""
    return Path(shards_dir) / f"metadata_shard{shard:03d}_of{num_shards:03d}.csv"


def write_metadata_csv(rows: list[dict], path: str | Path) -> pd.DataFrame:
    """Write metadata rows to a CSV, keeping rows already in the file for other videos.

    Keeping old rows matters when a job is re-run after --delete-raw: videos finished in the first
    run are no longer in the input folder, but their rows must stay in the shard's CSV.
    """
    path = Path(path)
    df = pd.DataFrame(rows, columns=METADATA_COLUMNS)
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df = df.drop_duplicates("video_id", keep="last").sort_values("rel_path").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def merge_metadata(shards_dir: str | Path = SHARDS_DIR,
                   out_path: str | Path = config.METADATA_PATH) -> pd.DataFrame:
    """Join every shard CSV into one metadata.csv (one row per video, sorted by rel_path).

    Run it once, after all array tasks have finished.

    Args:
        shards_dir: folder with the metadata_shard*.csv files.
        out_path: where to write the merged CSV.

    Returns:
        The merged table.

    Raises:
        FileNotFoundError: if there are no shard CSVs.
    """
    files = sorted(Path(shards_dir).glob("metadata_shard*.csv"))
    if not files:
        raise FileNotFoundError(f"No metadata_shard*.csv files in {shards_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates("video_id", keep="last").sort_values("rel_path").reset_index(drop=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    log.info("Merged %d shard files into %s (%d videos)", len(files), out_path, len(df))
    check_against_annotations(df["rel_path"].tolist())
    return df


# ---------------------------------------------------------------- command line

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Extract 2 fps 224x224 JPEG frames from videos.")
    parser.add_argument("--input", type=Path, default=config.RAW_DIR,
                        help="folder of videos (searched recursively); with --zip, where videos are unzipped")
    parser.add_argument("--zip", type=Path, default=None, help="read the videos from this zip instead of --input")
    parser.add_argument("--check-zip", type=Path, default=None,
                        help="only check that the official videos are in this zip, and print its layout")
    parser.add_argument("--output", type=Path, default=config.FRAMES_DIR, help="root folder for the frames")
    parser.add_argument("--shards-dir", type=Path, default=SHARDS_DIR, help="folder for the per-shard CSVs")
    parser.add_argument("--max-videos", type=int, default=None, help="only process the first N videos (quick tests)")
    parser.add_argument("--workers", type=int, default=1, help="videos processed at the same time")
    parser.add_argument("--delete-raw", action="store_true", help="delete each video after its frames are saved")
    parser.add_argument("--shard", type=int, default=0, help="index of this job (0 .. num-shards - 1)")
    parser.add_argument("--num-shards", type=int, default=1, help="total number of parallel jobs")
    parser.add_argument("--merge", action="store_true", help="only merge the shard CSVs into metadata.csv")
    parser.add_argument("--metadata-path", type=Path, default=config.METADATA_PATH, help="merged CSV")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the extraction (or the merge) and return an exit code: 0 if every video worked, 1 otherwise."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.merge:
        merge_metadata(args.shards_dir, args.metadata_path)
        return 0
    if args.check_zip:
        return 0 if print_zip_report(check_zip(args.check_zip)) else 1

    if args.zip:
        official = official_rel_paths()
        videos = [m for m in zip_videos(args.zip) if rel_path_of(m) in official]
        if not videos:
            log.error("No video of the split files found in %s: run --check-zip", args.zip)
            return 1
    else:
        videos = find_videos(args.input)
    # Both modes shard on the video_id, so a video always goes to the same job.
    videos = shard_items(videos, args.shard, args.num_shards, key=lambda v: PurePosixPath(v).stem)
    videos = videos[:args.max_videos]
    log.info("Shard %d/%d: %d videos from %s", args.shard, args.num_shards, len(videos), args.zip or args.input)
    check_against_annotations([rel_path_of(v) for v in videos])
    args.output.mkdir(parents=True, exist_ok=True)

    def timed(video: Path | str) -> tuple[dict, float]:
        start = time.perf_counter()
        if args.zip:
            row = process_zip_video(args.zip, video, args.input, args.output, args.delete_raw)
        else:
            row = process_video(video, args.output, args.delete_raw)
        return row, time.perf_counter() - start

    rows, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:  # threads are enough: ffmpeg is its own process
        futures = {pool.submit(timed, v): v for v in videos}
        for future in as_completed(futures):
            video = futures[future]
            try:
                row, seconds = future.result()
            except Exception as err:  # one broken video must not stop the whole shard
                log.error("FAILED %s: %s", PurePosixPath(video).name, err)
                failed.append(video)
                continue
            rows.append(row)
            log.info("%-28s %4d frames  %.1fs", row["video_id"], row["n_extracted_frames"], seconds)

    csv_path = shard_csv_path(args.shard, args.num_shards, args.shards_dir)
    write_metadata_csv(rows, csv_path)
    log.info("Done: %d ok, %d failed. Rows written to %s", len(rows), len(failed), csv_path)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
