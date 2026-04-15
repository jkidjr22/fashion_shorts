import time
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------

class FashionPipelineError(Exception):
    """Base exception for all pipeline failures."""


class DressAnalysisError(FashionPipelineError):
    """Raised when Step 1 (Claude dress analysis) fails."""


class ModelGenerationError(FashionPipelineError):
    """Raised when Step 2 (SDXL base model generation) fails."""


class VirtualTryOnError(FashionPipelineError):
    """Raised when Step 3 (IDM-VTON try-on) fails."""


class VideoGenerationError(FashionPipelineError):
    """Raised when Step 4 (Kling video generation) fails."""


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PipelineResult:
    video_path: Path
    dress_analysis: dict
    base_model_url: str
    tryon_url: str
    elapsed_seconds: float


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(
    dress_image_path: str | Path,
    output_dir: str | Path = "./output",
    save_intermediates: bool = False,
    verbose: bool = False,
) -> PipelineResult:
    """
    Run the full 4-step fashion shorts pipeline.

    Args:
        dress_image_path: Path to the input dress/garment image.
        output_dir: Directory where the final MP4 (and intermediates) are saved.
        save_intermediates: If True, also download the base model and try-on images.
        verbose: If True, print progress and timing info to stdout.

    Returns:
        PipelineResult with video path and intermediate URLs.

    Raises:
        FashionPipelineError subclasses on step-specific failures.
    """
    from pipeline.analyzer import analyze_dress
    from pipeline.model_gen import generate_base_model
    from pipeline.tryon import run_virtual_tryon
    from pipeline.video_gen import generate_video
    from utils.image_utils import download_image

    dress_image_path = Path(dress_image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = int(time.time())
    pipeline_start = time.time()

    # ------------------------------------------------------------------
    # Step 1 — Dress analysis
    # ------------------------------------------------------------------
    _log(verbose, "Step 1/4  Analyzing dress with Claude vision...")
    t0 = time.time()
    dress_analysis = analyze_dress(dress_image_path)
    _log(verbose, f"          Done ({time.time() - t0:.1f}s) — setting: {dress_analysis['recommended_setting']}")

    # ------------------------------------------------------------------
    # Step 2 — Base model image generation
    # ------------------------------------------------------------------
    _log(verbose, "Step 2/4  Generating base model image with SDXL...")
    t0 = time.time()
    base_model_url = generate_base_model(dress_analysis)
    _log(verbose, f"          Done ({time.time() - t0:.1f}s)")

    if save_intermediates:
        dest = output_dir / f"base_model_{timestamp}.jpg"
        download_image(base_model_url, dest)
        _log(verbose, f"          Saved base model → {dest}")

    # Brief pause to avoid Replicate rate limits on low-credit accounts
    time.sleep(15)

    # ------------------------------------------------------------------
    # Step 3 — Virtual try-on
    # ------------------------------------------------------------------
    _log(verbose, "Step 3/4  Running virtual try-on with IDM-VTON...")
    t0 = time.time()
    tryon_url = run_virtual_tryon(base_model_url, dress_image_path, dress_analysis)
    _log(verbose, f"          Done ({time.time() - t0:.1f}s)")

    if save_intermediates:
        dest = output_dir / f"tryon_{timestamp}.jpg"
        download_image(tryon_url, dest)
        _log(verbose, f"          Saved try-on result → {dest}")

    # Brief pause to avoid Replicate rate limits on low-credit accounts
    time.sleep(15)

    # ------------------------------------------------------------------
    # Step 4 — Video generation
    # ------------------------------------------------------------------
    _log(verbose, "Step 4/4  Generating walk video with Kling...")
    t0 = time.time()
    video_path = output_dir / f"fashion_short_{timestamp}.mp4"
    generate_video(tryon_url, dress_analysis, video_path)
    _log(verbose, f"          Done ({time.time() - t0:.1f}s)")

    elapsed = time.time() - pipeline_start

    return PipelineResult(
        video_path=video_path,
        dress_analysis=dress_analysis,
        base_model_url=base_model_url,
        tryon_url=tryon_url,
        elapsed_seconds=elapsed,
    )


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg)
