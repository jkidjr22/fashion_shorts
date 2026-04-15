import json
from pathlib import Path

import anthropic

from utils.image_utils import load_image_base64

MODEL = "claude-sonnet-4-5"

REQUIRED_KEYS = {
    "dress_type",
    "garment_category",
    "style",
    "primary_color",
    "secondary_colors",
    "formality",
    "season",
    "fabric_texture",
    "recommended_setting",
    "setting_image_prompt",
    "model_prompt_addendum",
    "video_walk_prompt",
}

SYSTEM_PROMPT = (
    "You are a professional fashion analyst and creative director with expertise in "
    "styling, fashion photography, and AI image generation. "
    "Analyze dress images with expert precision and return structured JSON only — "
    "no markdown, no code fences, no prose. Your JSON must be valid and parseable."
)

USER_PROMPT = """Analyze this dress image and return a JSON object with exactly these fields:

{
  "dress_type": "<maxi dress | midi dress | mini dress | cocktail dress | sundress | evening gown | wrap dress | shirt dress | slip dress | bodycon dress | blouse | tunic | top | jacket | coat | trousers | skirt | maxi skirt | midi skirt>",
  "garment_category": "<full_dress | top | bottom>  — 'full_dress' if the garment covers both top and bottom halves; 'top' if it only covers the upper body (blouse, tunic, jacket, coat, top); 'bottom' if it only covers the lower body (skirt, trousers, pants)",
  "style": "<bohemian | minimalist | romantic | formal | casual | streetwear | preppy | avant-garde | classic | resort>",
  "primary_color": "<dominant color name>",
  "secondary_colors": ["<color>", "..."],
  "formality": "<casual | smart-casual | semi-formal | formal | black-tie>",
  "season": "<spring | summer | fall | winter | all-season>",
  "fabric_texture": "<flowing | structured | fitted | lightweight | heavy | lace | knit | silk-like | denim | sequined>",
  "recommended_setting": "<pick the single best fit from: city sidewalk | cobblestone alley | downtown pedestrian plaza | city rooftop terrace | brooklyn bridge walkway | urban waterfront promenade | graffiti wall alley | outdoor café patio | beach boardwalk | tropical beach | sunset cliffside | countryside meadow | lavender field | sunflower field | vineyard path | mountain overlook | cherry blossom park | botanical garden | upscale mall corridor | luxury hotel lobby | marble museum hall | art gallery interior | high-end boutique | grand staircase foyer | penthouse living room | rooftop bar at night | neon-lit city street at night | poolside at a resort | yacht deck | outdoor wedding garden | gala event hall | minimalist white studio | industrial loft | greenhouse conservatory | velvet curtain backdrop>",
  "setting_image_prompt": "<detailed SDXL-style prompt for the setting — include lighting conditions, time of day, specific architectural or natural details, depth of field, photorealism keywords; background extras like pedestrians, shoppers, sunbathers, or other natural crowd elements are encouraged where realistic for the setting>",
  "model_prompt_addendum": "<2-sentence description of ideal model pose and stance for this specific dress style and setting, suited to a modestly dressed sophisticated woman aged 25-30 — emphasize poised, graceful, and conservative posture; the attire must be fully covered, no cleavage, no revealing cuts, Saks Fifth Avenue or Nordstrom level modesty>",
  "video_walk_prompt": "<one sentence: 'fashion model aged 25-30 already mid-stride walking [specific setting], fluid natural motion from first frame, modest fully-covered attire, full body shot, cinematic, [lighting], upscale Saks-level high fashion editorial style'>"
}

Return ONLY the JSON object. No explanation."""


def analyze_dress(
    image_path: str | Path,
    client: anthropic.Anthropic | None = None,
) -> dict:
    """
    Use Claude vision to analyze a dress image and return structured analysis JSON.

    Args:
        image_path: Path to the local dress image file.
        client: Optional pre-constructed Anthropic client.

    Returns:
        Parsed dict with dress analysis and generation prompts.

    Raises:
        DressAnalysisError: If analysis fails or returns malformed JSON.
    """
    from pipeline import DressAnalysisError

    if client is None:
        client = anthropic.Anthropic()

    path = Path(image_path)
    b64_data, media_type = load_image_base64(path)

    try:
        raw = _call_claude(client, b64_data, media_type)
        result = _parse_response(raw)
    except (json.JSONDecodeError, ValueError):
        # Retry once with a correction prompt
        try:
            correction_prompt = (
                f"The JSON you returned was invalid or incomplete. "
                f"Fix it and return only valid JSON:\n\n{raw}"
            )
            raw2 = _call_claude_text(client, correction_prompt)
            result = _parse_response(raw2)
        except Exception as e:
            raise DressAnalysisError(
                f"Claude returned unparseable JSON after retry. Raw output:\n{raw}"
            ) from e

    return result


def _call_claude(client: anthropic.Anthropic, b64_data: str, media_type: str) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64_data,
                        },
                    },
                    {"type": "text", "text": USER_PROMPT},
                ],
            }
        ],
    )
    return response.content[0].text.strip()


def _call_claude_text(client: anthropic.Anthropic, prompt: str) -> str:
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text.strip()


def _parse_response(raw: str) -> dict:
    # Strip markdown code fences if Claude added them despite instructions
    text = raw
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    result = json.loads(text)

    missing = REQUIRED_KEYS - set(result.keys())
    if missing:
        raise ValueError(f"Missing required keys: {missing}")

    return result


if __name__ == "__main__":
    import sys
    from dotenv import load_dotenv

    load_dotenv()

    if sys.stdin.isatty():
        print("Dress image name: ", end="", flush=True)
    image_name = sys.stdin.readline().strip()

    image_path = Path(image_name) if Path(image_name).is_absolute() else Path("dress_images") / image_name

    result = analyze_dress(image_path)
    print(json.dumps(result, indent=2))
