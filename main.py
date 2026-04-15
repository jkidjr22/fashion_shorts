import sys
from pathlib import Path

import click
from dotenv import load_dotenv

from pipeline import FashionPipelineError, run_pipeline
from utils.image_utils import validate_image_path


@click.command()
@click.argument("dress_image", type=click.Path(exists=True, readable=True, path_type=Path))
@click.option(
    "--output-dir",
    default="./output",
    show_default=True,
    help="Directory to save the generated video (and intermediates if requested).",
)
@click.option(
    "--save-intermediates",
    is_flag=True,
    default=False,
    help="Also save the base model image and try-on result alongside the final video.",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Print step-by-step progress and timing.",
)
def main(
    dress_image: Path,
    output_dir: str,
    save_intermediates: bool,
    verbose: bool,
) -> None:
    """Generate a fashion short video from a dress image.

    DRESS_IMAGE is the path to the dress/garment photo (JPEG, PNG, or WebP).

    The pipeline will:

    \b
    1. Analyze the dress with Claude vision
    2. Generate a base model in the ideal setting (SDXL)
    3. Dress the model via virtual try-on (IDM-VTON)
    4. Animate the model walking (Kling v2.1)

    The final MP4 is saved to OUTPUT_DIR/fashion_short_<timestamp>.mp4
    """
    load_dotenv()

    try:
        validate_image_path(dress_image)
    except (FileNotFoundError, ValueError) as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)

    click.echo(f"Fashion Shorts — processing: {dress_image.name}")
    if not verbose:
        click.echo("Running pipeline (this takes 2-5 minutes)...")

    try:
        result = run_pipeline(
            dress_image_path=dress_image,
            output_dir=output_dir,
            save_intermediates=save_intermediates,
            verbose=verbose,
        )
    except FashionPipelineError as e:
        step = type(e).__name__.replace("Error", "")
        click.echo(f"\nPipeline failed at {step} step: {e}", err=True)
        sys.exit(1)

    click.echo(f"\nDone in {result.elapsed_seconds:.0f}s")
    click.echo(f"Video saved to: {result.video_path.resolve()}")

    if verbose:
        a = result.dress_analysis
        click.echo(
            f"\nDress:   {a.get('style')} {a.get('dress_type')} in {a.get('primary_color')}"
        )
        click.echo(f"Setting: {a.get('recommended_setting')}")


if __name__ == "__main__":
    main()
