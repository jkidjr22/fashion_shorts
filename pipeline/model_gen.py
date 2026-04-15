import replicate

from utils.image_utils import replicate_output_to_url

# Pinned SDXL 1.0 base on Replicate
SDXL_MODEL_ID = "stability-ai/sdxl:7762fd07cf82c948538e41f63f77d685e02b063e37e496e96eefd46c929f9bdc"

NEGATIVE_PROMPT = (
    "cropped, close-up, face only, side view, back view, partial body, "
    "cartoon, illustration, anime, deformed, extra limbs, blurry, low quality, "
    "nsfw, underwear visible, text, watermark, logo, "
    "teenage, childlike, baby face, under 25, over 30, "
    "heavy makeup, overdone makeup, thick eyeliner, dramatic makeup, "
    "overweight, plus size, stocky, masculine build, "
    "plain face, unattractive, dull expression, tired eyes, frowning, "
    "asymmetrical face, uneven skin, blemishes, bad skin, unflattering lighting, "
    "revealing clothing, low cut neckline, deep v-neck, cleavage, exposed chest, "
    "skimpy, tight bodycon, strapless, backless, mini skirt, micro dress, "
    "sheer fabric, see-through, lingerie, swimwear, bikini, "
    "bouncing, jiggling, provocative pose, suggestive, seductive"
)


def generate_base_model(dress_analysis: dict) -> str:
    """
    Generate a photorealistic full-body fashion model image using SDXL.

    The model is posed in the setting identified by the dress analysis.
    The model wears a plain nude base layer so IDM-VTON can overlay the dress cleanly.

    Args:
        dress_analysis: Output dict from analyzer.analyze_dress().

    Returns:
        URL string of the generated model image (Replicate CDN).

    Raises:
        ModelGenerationError: If SDXL returns no output or the API fails.
    """
    from pipeline import ModelGenerationError

    positive, negative = _build_prompts(dress_analysis)

    try:
        output = replicate.run(
            SDXL_MODEL_ID,
            input={
                "prompt": positive,
                "negative_prompt": negative,
                "width": 768,
                "height": 1344,
                "num_inference_steps": 30,
                "guidance_scale": 7.5,
                "num_outputs": 1,
            },
        )
    except Exception as e:
        raise ModelGenerationError(f"SDXL generation failed: {e}") from e

    if not output:
        raise ModelGenerationError("SDXL returned no images.")

    return replicate_output_to_url(output)


def _build_prompts(dress_analysis: dict) -> tuple[str, str]:
    setting = dress_analysis.get("recommended_setting", "urban street")
    setting_prompt = dress_analysis.get("setting_image_prompt", "")
    addendum = dress_analysis.get("model_prompt_addendum", "standing naturally, facing camera")
    formality = dress_analysis.get("formality", "casual")
    garment_category = dress_analysis.get("garment_category", "full_dress")

    # Choose model aesthetic based on formality — target: women aged 25-30,
    # slim, tasteful, graceful, with natural makeup, modestly dressed
    model_style = {
        "casual": "beautiful woman aged 25 to 28, warm friendly smile, casually elegant",
        "smart-casual": "beautiful woman aged 26 to 29, warm approachable expression, chic and polished",
        "semi-formal": "beautiful woman aged 27 to 30, soft confident smile, graceful and refined",
        "formal": "beautiful woman aged 27 to 30, serene poised expression, sophisticated and distinguished",
        "black-tie": "beautiful woman aged 27 to 30, radiant warm smile, glamorous high-fashion",
    }.get(formality, "beautiful woman aged 26 to 29, warm inviting smile, elegant and refined")

    # Specify neutral complementary piece based on what part of the body the garment covers
    neutral_complement = {
        "top": "neutral tailored trousers in beige, black, cream, or camel — well-fitted, not colorful",
        "bottom": "neutral fitted top in white, cream, or light beige — simple and understated",
        "full_dress": "plain white fitted bodysuit with full coverage",
    }.get(garment_category, "plain white fitted bodysuit with full coverage")

    positive = (
        f"full body photo of a {model_style}, "
        f"slim silhouette, graceful posture, soft natural makeup, glowing skin, "
        f"kind warm facial expression, bright eyes, approachable and elegant appearance, "
        f"modestly dressed, fully covered, high neckline, tasteful conservative attire, "
        f"Saks Fifth Avenue aesthetic, Nordstrom style, upscale modest fashion, "
        f"standing in {setting}, {addendum}, "
        f"wearing {neutral_complement}, "
        f"{setting_prompt}, "
        f"photorealistic, 8k resolution, fashion photography, "
        f"sharp focus, head to toe visible, full body shot, "
        f"professional lighting, high detail"
    )

    return positive, NEGATIVE_PROMPT
