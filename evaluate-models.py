"""Compare Happex models on synthetic tasks with reference answers.

Runs live API calls. Uses a small output cap and no retries.
Reports estimated standard-rate dollars, even on free tiers.
"""

import argparse
import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from router import HybridRouter, TaskType


CASES = (
    (
        "energy",
        "Solar produces 6.4 kW. Essential house load is 1.9 kW and the "
        "battery must receive 1.0 kW. A connected EV takes priority over "
        "optional precooling. Its charger draws 240 V and accepts only "
        "whole amperes. Keep a 0.15 kW margin. How many amps may the EV "
        "draw, and how many watts remain after charging, excluding no loads "
        "and including the margin in the remainder? Return JSON with integer "
        "keys amps and remaining_watts. No explanation.",
        {"amps": 13, "remaining_watts": 380},
    ),
    (
        "reconciliation",
        "Opening balance is 18000 cents. Events in order are capture A 4300, "
        "capture B 2700, duplicate capture A 4300, refund A 800, "
        "failed capture C 1200, refund B 2700. Count each successful capture "
        "once by ID, subtract refunds, ignore failures. Return JSON with "
        "integer keys closing_cents and unique_captures. No explanation.",
        {"closing_cents": 21500, "unique_captures": 2},
    ),
    (
        "code-reading",
        "Given Python: def f(xs):\n    xs = xs[:]\n    for i, x in enumerate(xs):\n"
        "        if x % 2 == 0 and i + 1 < len(xs):\n            xs[i + 1] += x\n"
        "    return xs\nWhat does f([2, 1, 4, 2, 3]) return? Enumerate observes "
        "any changes by earlier iterations. Return a JSON array only.",
        [2, 3, 4, 6, 9],
    ),
)

MODELS = {
    "claude": ("claude-haiku-5-5", "claude-sonnet-5-5"),
    "openai": ("gpt-5.4-mini", "gpt-6-luna"),
    "grok": ("grok-4.7", "grok-4.3"),
    "gemini": ("gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
}

RATE_OVERRIDES = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "grok-4.3": (1.25, 0.20, 2.50),
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
    "gemini-3.1-flash-lite": (0.25, 0.025, 1.50),
}


def evaluate_model(vendor, model):
    router = HybridRouter()
    try:
        if vendor == "local":
            call = lambda prompt: router._call_ollama(prompt, model=model)
        else:
            settings = router.config.setdefault(vendor, {})
            settings.update(model=model, effort="medium", max_tokens=768, timeout=90)
            if model in RATE_OVERRIDES:
                inp, cached, out = RATE_OVERRIDES[model]
                settings.update(input_cost_per_1m=inp, cached_input_cost_per_1m=cached,
                                output_cost_per_1m=out)
            call = getattr(router, "_call_" + vendor)
        rows = []
        for name, prompt, expected in CASES:
            started = time.monotonic()
            try:
                answer = call(prompt)
            except requests.HTTPError as error:
                error_body = error.response.json().get("error", {})
                status = error_body.get("code") or error_body.get("status") or error_body.get("type")
                rows.append({"case": name, "error": f"HTTP {error.response.status_code} {status or ''}"})
                break
            except Exception as error:
                rows.append({"case": name, "error": type(error).__name__})
                break
            content = (answer["content"] or "").strip()
            try:
                strict_pass = json.loads(content) == expected
            except ValueError:
                strict_pass = False
            blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", content, flags=re.DOTALL)
            passed = strict_pass
            for block in blocks:
                try:
                    passed |= json.loads(block) == expected
                except ValueError:
                    continue
            rows.append({"case": name, "passed": passed, "strict_pass": strict_pass,
                         "cost": answer["cost"],
                         "seconds": round(time.monotonic() - started, 2),
                         "input_tokens": answer["tokens_in"], "output_tokens": answer["tokens_out"]})
        passed = sum(row.get("passed", False) for row in rows)
        costs = sum(row.get("cost", 0) for row in rows)
        timings = [row["seconds"] for row in rows if "seconds" in row]
        return {"model": model, "passed": passed, "cases": len(CASES),
                "cost": costs, "cost_per_pass": costs / passed if passed else None,
                "median_seconds": statistics.median(timings) if timings else None,
                "results": rows}
    finally:
        router.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vendors", nargs="+", choices=(*MODELS, "local"))
    parser.add_argument("--local-model", action="append", default=[])
    parser.add_argument("--model", action="append", help="Only benchmark these model IDs")
    args = parser.parse_args()
    models = [
        (vendor, model)
        for vendor in args.vendors
        for model in (args.local_model if vendor == "local" else MODELS[vendor])
        if not args.model or model in args.model
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(lambda item: evaluate_model(*item), models):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
