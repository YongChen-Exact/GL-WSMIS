"""Batch-query the Qwen3-VL-32B-Instruct service (qwen3_vl_service.py) to generate structured image-to-text JSON mappings."""
import argparse
import json
from pathlib import Path
from urllib import request


def query_service(endpoint: str, image_path: Path, prompt: str, max_new_tokens: int) -> str:
    payload = json.dumps(
        {
            "image_path": str(image_path.resolve()),
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
    ).encode("utf-8")
    req = request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(req) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["response"]


DEFAULT_STRUCTURED_PROMPT = (
    "Analyze this medical image and provide a concise structured JSON description with six fields: "
    '"Location Description", "Boundary Features", "Abnormal Characteristics", '
    '"Abnormal Region Area Percentage", "Localization Confidence", and "Remarks".'
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-folder", type=Path, required=True, help="Directory of medical images")
    parser.add_argument("--output-json", type=Path, required=True, help="Destination JSON file (<filename>: <text>)")
    parser.add_argument(
        "--prompt",
        type=str,
        default=DEFAULT_STRUCTURED_PROMPT,
        help="Structured diagnostic prompt sent to the Qwen3-VL-32B-Instruct service",
    )
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:8000/generate")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = sorted(
        p for p in args.image_folder.iterdir()
        if p.is_file() and p.suffix.lower() in image_exts
    )

    mapping = {}
    if args.output_json.exists():
        mapping = json.loads(args.output_json.read_text(encoding="utf-8"))

    for idx, img_path in enumerate(images, start=1):
        if img_path.name in mapping:
            continue
        mapping[img_path.name] = query_service(args.endpoint, img_path, args.prompt, args.max_new_tokens)
        print(f"[{idx}/{len(images)}] {img_path.name}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(mapping)} descriptions to {args.output_json}")


if __name__ == "__main__":
    main()
