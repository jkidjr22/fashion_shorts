# Fashion Shorts

Generate fashion short videos from a single dress/garment image. The pipeline analyzes the garment with Claude vision, creates a styled model image, applies a virtual try-on, and animates the model walking — all in one command.

## Pipeline

```
dress image → Claude vision analysis → SDXL model generation → IDM-VTON try-on → Kling video
```

1. **Analyze** — Claude vision identifies dress type, style, color, formality, and generates setting/prompt recommendations
2. **Generate base model** — SDXL creates a model in the ideal setting for that garment
3. **Virtual try-on** — IDM-VTON dresses the generated model in the actual garment
4. **Animate** — Kling v2.1 renders a cinematic walking video

Output: `output/fashion_short_<timestamp>.mp4`

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# fill in your API keys in .env
```

**Required API keys** (in `.env`):

| Variable | Where to get it |
|---|---|
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) |
| `REPLICATE_API_TOKEN` | [replicate.com/account/api-tokens](https://replicate.com/account/api-tokens) |

## Usage

```bash
python main.py <dress_image>
```

**Options:**

| Flag | Description |
|---|---|
| `--output-dir DIR` | Where to save the video (default: `./output`) |
| `--save-intermediates` | Also save the base model and try-on images |
| `-v / --verbose` | Print step-by-step progress and timing |

**Examples:**

```bash
# Basic usage
python main.py dress_images/red_dress.jpg

# Save intermediate images, verbose output
python main.py dress_images/gown.png --save-intermediates --verbose

# Custom output directory
python main.py dress_images/skirt.jpg --output-dir ./results
```

## Project Structure

```
fashion_shorts/
├── main.py                 # CLI entry point
├── pipeline/
│   ├── __init__.py         # Orchestrator and exception hierarchy
│   ├── analyzer.py         # Step 1: Claude vision dress analysis
│   ├── model_gen.py        # Step 2: SDXL base model generation (Replicate)
│   ├── tryon.py            # Step 3: IDM-VTON virtual try-on (Replicate)
│   └── video_gen.py        # Step 4: Kling video generation (Replicate)
├── utils/
│   └── image_utils.py      # Image loading, validation, downloading
├── dress_images/           # Input garment images
├── output/                 # Generated videos (and intermediates)
├── requirements.txt
└── .env.example
```
