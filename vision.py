"""vision.py - optional image understanding through Google Cloud Vision.

The assistant is offline by default and reads text files only. When a Vision
API key is available (``GOOGLE_VISION_API_KEY`` in the environment), an
uploaded image can be labelled and OCR'd instead of being rejected.

Nothing here runs unless the key is set: no network call, and every failure
degrades to None so a chat can never break because of an image. Note that this
is the one path that sends user content to a third party - it is opt-in for
exactly that reason. (The API has a monthly free tier, not an unlimited free
plan.)
"""

import base64
import json
import os
import urllib.parse
import urllib.request

VISION_ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
MAX_BYTES = 4 * 1024 * 1024
IMAGE_EXTENSIONS = frozenset((
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tif", ".tiff",
))


def api_key():
    """The configured Vision API key, or ""."""
    return os.environ.get("GOOGLE_VISION_API_KEY", "").strip()


def enabled():
    """True when image understanding is configured."""
    return bool(api_key())


def is_image(name, data):
    """Is this upload an image the Vision API can read?"""
    ext = os.path.splitext(name or "")[1].lower()
    return ext in IMAGE_EXTENSIONS and bool(data)


def _post(payload, timeout=20.0):
    """POST one annotate request and return the decoded JSON body."""
    request = urllib.request.Request(
        VISION_ENDPOINT + "?key=" + urllib.parse.quote(api_key()),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _format_response(body):
    """Turn a Vision API response into a short readable description."""
    responses = (body or {}).get("responses") or [{}]
    first = responses[0] or {}
    labels = [label.get("description", "")
              for label in first.get("labelAnnotations") or []
              if label.get("description")]
    text = ((first.get("fullTextAnnotation") or {}).get("text") or "").strip()
    if not labels and not text:
        return None
    lines = []
    if labels:
        lines.append("Labels: " + ", ".join(labels[:8]))
    if text:
        lines.append("Text found:\n" + text[:1500])
    return "\n".join(lines)


def describe_image(data, timeout=20.0):
    """Labels and OCR text for one image, or None when unavailable/failed."""
    if not enabled() or not data:
        return None
    data = data[:MAX_BYTES]
    payload = {"requests": [{
        "image": {"content": base64.b64encode(data).decode("ascii")},
        "features": [
            {"type": "LABEL_DETECTION", "maxResults": 8},
            {"type": "TEXT_DETECTION", "maxResults": 1},
        ],
    }]}
    try:
        return _format_response(_post(payload, timeout))
    except Exception:
        return None
