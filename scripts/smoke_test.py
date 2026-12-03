from __future__ import annotations

import argparse
import base64
import mimetypes
from pathlib import Path

import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Send five PaddleOCR-VL tasks through a running proxy.")
    parser.add_argument("--base-url", default="http://127.0.0.1:18500/v1")
    parser.add_argument("--image", type=Path, required=True, help="A PNG or JPEG crop")
    parser.add_argument("--proxy-model", default="PaddleOCR-VL-0.9B")
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()

    mime_type, _ = mimetypes.guess_type(args.image)
    if mime_type not in {"image/png", "image/jpeg"}:
        parser.error("--image must be a PNG or JPEG crop")
    encoded = base64.b64encode(args.image.read_bytes()).decode("ascii")
    image = {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}}

    with httpx.Client(base_url=args.base_url, timeout=args.timeout, trust_env=False) as client:
        models = client.get("models").raise_for_status().json()["data"]
        if args.proxy_model not in {model["id"] for model in models}:
            raise SystemExit(f"Proxy does not advertise {args.proxy_model!r}")

        for task in ("OCR:", "Table Recognition:", "Formula Recognition:", "Chart Recognition:", "Seal Recognition:"):
            body = {
                "model": args.proxy_model,
                "messages": [{"role": "user", "content": [image, {"type": "text", "text": task}]}],
                "max_completion_tokens": 8192,
            }
            response = client.post("chat/completions", json=body).raise_for_status().json()
            content = response["choices"][0]["message"]["content"]
            if not isinstance(content, str) or "<think>" in content or "</think>" in content:
                raise SystemExit(f"Invalid OCR response for {task}")
            print(f"{task} HTTP 200, {len(content)} characters")


if __name__ == "__main__":
    main()
