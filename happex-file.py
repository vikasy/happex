"""Send one task and its context from a text file; save the result to a file."""

import argparse
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 file with instructions and context")
    parser.add_argument("output", type=Path, help="New file for the answer")
    parser.add_argument("--cloud", action="store_true", help="Allow cloud refinement")
    parser.add_argument("--cloud-rounds", type=int, default=1,
                        help="Maximum successful cloud refinements (default: 1)")
    args = parser.parse_args()
    if args.cloud_rounds < 1:
        parser.error("--cloud-rounds must be at least 1")

    if args.output.exists():
        parser.error("Output file already exists")
    prompt = args.input.read_text(encoding="utf-8")
    if not prompt.strip():
        parser.error("Input file is empty")

    mode = "auto" if args.cloud else "local"
    try:
        response = requests.post(
            "http://127.0.0.1:8585/api/chat",
            json={"prompt": prompt, "mode": mode, "cloud_round_limit": args.cloud_rounds},
            timeout=(5, 900),
        )
        data = response.json()
        if not response.ok or "error" in data:
            raise SystemExit(data.get("error", f"Happex returned HTTP {response.status_code}"))
    except (requests.RequestException, ValueError) as error:
        raise SystemExit(f"Happex request failed: {error}")

    with args.output.open("x", encoding="utf-8") as output:
        output.write(data["response"] + "\n")
    providers = ", ".join(step["provider"] for step in data["steps"])
    print(f"Saved {args.output} ({providers}; estimated cost ${data['total_cost']:.4f})")


if __name__ == "__main__":
    main()
