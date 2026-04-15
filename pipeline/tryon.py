from pathlib import Path

import replicate

from utils.image_utils import replicate_output_to_url

# IDM-VTON pinned version on Replicate
IDMVTON_MODEL_ID = "cuuupid/idm-vton:c871bb9b046607b680449ecbae55fd8c6d945e0a1948644bf2361b3d021d3ff4"


def run_virtual_tryon(
    human_image_url: str,
    garment_image_path: str | Path,
    dress_analysis: dict,
) -> str:
    """
    Run virtual try-on using IDM-VTON to overlay the dress onto the model image.

    Args:
        human_image_url: URL of the generated base model image (from model_gen).
        garment_image_path: Local path to the original dress image.
        dress_analysis: Output dict from analyzer (used for garment description).

    Returns:
        URL string of the try-on result image (Replicate CDN).

    Raises:
        VirtualTryOnError: If the try-on API fails or the garment file is missing.
    """
    from pipeline import VirtualTryOnError

    garment_path = Path(garment_image_path)
    if not garment_path.exists():
        raise VirtualTryOnError(f"Garment image not found: {garment_path}")

    garment_desc = _build_garment_description(dress_analysis)

    try:
        with open(garment_path, "rb") as garment_file:
            output = replicate.run(
                IDMVTON_MODEL_ID,
                input={
                    "human_img": human_image_url,
                    "garm_img": garment_file,
                    "garment_des": garment_desc,
                    "category": "dresses",
                    "is_checked": True,
                    "is_checked_crop": False,
                    "denoise_steps": 30,
                    "seed": 42,
                },
            )
    except Exception as e:
        raise VirtualTryOnError(f"IDM-VTON try-on failed: {e}") from e

    if output is None:
        raise VirtualTryOnError("IDM-VTON returned no output.")

    return replicate_output_to_url(output)


def _build_garment_description(dress_analysis: dict) -> str:
    style = dress_analysis.get("style", "stylish")
    dress_type = dress_analysis.get("dress_type", "dress")
    primary_color = dress_analysis.get("primary_color", "")
    secondary = dress_analysis.get("secondary_colors", [])
    fabric = dress_analysis.get("fabric_texture", "")
    formality = dress_analysis.get("formality", "")

    color_desc = primary_color
    if secondary:
        color_desc += f" with {', '.join(secondary[:2])}"

    parts = [f"a {style} {dress_type}"]
    if color_desc:
        parts.append(f"in {color_desc}")
    if fabric:
        parts.append(f"with {fabric} fabric")
    if formality:
        parts.append(f"{formality} style")

    return ", ".join(parts)
