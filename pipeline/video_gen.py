import subprocess
from pathlib import Path

import replicate

from utils.image_utils import download_file, replicate_output_to_url

# Seconds to trim from the start of every Kling output to remove the
# static/distorted "morph-in" artifact before motion begins.
TRIM_START_SECONDS = 3

# Kling v2.1 standard image-to-video on Replicate
KLING_MODEL_ID = "kwaivgi/kling-v2.1"


def generate_video(
    tryon_image_url: str,
    dress_analysis: dict,
    output_path: str | Path,
) -> Path:
    """
    Generate a 5-second fashion walk video using Kling v2.1.

    Args:
        tryon_image_url: URL of the try-on result image (from tryon step).
        dress_analysis: Output dict from analyzer (provides the walk prompt and setting).
        output_path: Local path where the final MP4 will be saved.

    Returns:
        Path to the saved MP4 file.

    Raises:
        VideoGenerationError: If Kling fails or the output cannot be downloaded.
    """
    from pipeline import VideoGenerationError

    walk_prompt = _build_walk_prompt(dress_analysis)
    dest = Path(output_path)

    try:
        output = replicate.run(
            KLING_MODEL_ID,
            input={
                "start_image": tryon_image_url,
                "prompt": walk_prompt,
                "duration": 10,
                "aspect_ratio": "9:16",
                "cfg_scale": 0.75,
            },
        )
    except Exception as e:
        raise VideoGenerationError(f"Kling video generation failed: {e}") from e

    if output is None:
        raise VideoGenerationError("Kling returned no video output.")

    video_url = replicate_output_to_url(output)

    raw_dest = dest.with_stem(dest.stem + "_raw")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        download_file(video_url, raw_dest)
    except Exception as e:
        raise VideoGenerationError(f"Failed to download video from {video_url}: {e}") from e

    _trim_video(raw_dest, dest, TRIM_START_SECONDS)
    raw_dest.unlink(missing_ok=True)

    return dest


def _trim_video(src: Path, dest: Path, trim_seconds: int) -> None:
    """Strip the first `trim_seconds` from src and write the result to dest."""
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", str(trim_seconds),
            "-i", str(src),
            "-c", "copy",
            str(dest),
        ],
        capture_output=True,
    )
    if result.returncode != 0:
        raise VideoGenerationError(
            f"ffmpeg trim failed: {result.stderr.decode()}"
        )


def _build_walk_prompt(dress_analysis: dict) -> str:
    base = (
        dress_analysis["video_walk_prompt"]
        if dress_analysis.get("video_walk_prompt")
        else _fallback_walk_prompt(dress_analysis)
    )

    # Start mid-stride so Kling generates motion from frame 0 (raw output will be
    # trimmed by TRIM_START_SECONDS, so the delivered clip opens on clean motion).
    # Add modesty and warm expression cues.
    return (
        "already walking mid-stride, fluid natural motion from the very first frame, "
        "no static pose, no freeze frame, continuous smooth walking motion, "
        "bright warm smile, confident approachable expression, "
        "modest fully-covered attire, tasteful conservative clothing, "
        "no bouncing, no revealing movement, elegant composed motion, "
        + base
    )


def _fallback_walk_prompt(dress_analysis: dict) -> str:
    setting = dress_analysis.get("recommended_setting", "a stylish urban street")
    formality = dress_analysis.get("formality", "casual")

    gait = {
        "casual": "a relaxed, confident stride",
        "smart-casual": "a poised, easy walk",
        "semi-formal": "an elegant, purposeful walk",
        "formal": "a graceful, refined catwalk stride",
        "black-tie": "a slow, commanding high-fashion catwalk walk",
    }.get(formality, "a confident, elegant stride")

    return (
        f"fashion model walking with {gait} along {setting}, "
        f"full body shot, smooth motion, cinematic, soft natural lighting, "
        f"high fashion editorial style"
    )
