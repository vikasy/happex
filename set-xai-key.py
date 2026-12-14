"""Save a cloud provider's API key locally using a hidden prompt."""

import argparse
import os
from getpass import getpass
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=("xai", "gemini"), nargs="?", default="xai")
    provider = parser.parse_args().provider
    label = {"xai": "xAI", "gemini": "Gemini"}[provider]
    key = getpass(f"Paste your {label} API key and press Return: ").strip()
    if not key or any(character.isspace() for character in key):
        raise SystemExit("Enter a nonempty API key without spaces.")

    directory = Path.home() / ".hybrid-ai"
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / f"{provider}-api-key"
    if path.exists():
        raise SystemExit(f"A {label} key file already exists. No changes made.")

    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as key_file:
        key_file.write(key + "\n")
    print(f"{label} key saved. Restart Happex to load it.")


if __name__ == "__main__":
    main()
