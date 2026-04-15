import base64
import mimetypes
from pathlib import Path

import requests
from PIL import Image

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".webp"}


def validate_image_path(image_path: str | Path) -> Path:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. Supported: {SUPPORTED_FORMATS}"
        )
    return path


def load_image_base64(image_path: str | Path) -> tuple[str, str]:
    """
    Load a local image and return (base64_string, media_type).
    Converts non-JPEG/PNG/WebP formats to JPEG first.
    """
    path = validate_image_path(image_path)
    suffix = path.suffix.lower()

    if suffix in {".jpg", ".jpeg"}:
        media_type = "image/jpeg"
        data = path.read_bytes()
    elif suffix == ".png":
        media_type = "image/png"
        data = path.read_bytes()
    elif suffix == ".webp":
        media_type = "image/webp"
        data = path.read_bytes()
    else:
        # Convert to JPEG via Pillow
        img = Image.open(path).convert("RGB")
        from io import BytesIO
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=95)
        data = buf.getvalue()
        media_type = "image/jpeg"

    return base64.standard_b64encode(data).decode("utf-8"), media_type


def resize_for_upload(
    image_path: str | Path,
    max_dimension: int = 1024,
    output_path: str | Path | None = None,
) -> Path:
    """
    Resize image so its longest dimension <= max_dimension.
    Returns the original path if already within bounds.
    """
    path = Path(image_path)
    img = Image.open(path)
    w, h = img.size

    if max(w, h) <= max_dimension:
        return path

    scale = max_dimension / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)

    if output_path is None:
        dest = path.parent / f"{path.stem}_resized{path.suffix}"
    else:
        dest = Path(output_path)

    img.save(dest)
    return dest


def download_image(url: str, dest_path: str | Path) -> Path:
    """Download an image from a URL and save it to dest_path."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def download_file(url: str, dest_path: str | Path) -> Path:
    """Download any file (including video) from a URL."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=300, stream=True)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    return dest


def url_to_base64_data_uri(url: str) -> str:
    """Download an image at URL and return as base64 data URI."""
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "image/jpeg").split(";")[0].strip()
    b64 = base64.standard_b64encode(resp.content).decode("utf-8")
    return f"data:{content_type};base64,{b64}"


def replicate_output_to_url(output) -> str:
    """
    Normalize a Replicate output (FileOutput, list[FileOutput], or str) to a URL string.
    """
    if isinstance(output, list):
        output = output[0]
    if hasattr(output, "url"):
        return str(output.url)
    return str(output)
