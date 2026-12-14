"""Terminal client for the running Happex service."""

import argparse
import json
import os
import re
import readline
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


BASE = "http://localhost:8585"
CLIENT = build_opener(ProxyHandler({}))
SKILL_DIR = Path.home() / ".hybrid-ai" / "skills"
BUILT_INS = {
    "review": "Review for correctness, regressions, and missing tests. Prioritize concrete findings.",
    "summarize": "Summarize the supplied material, preserving decisions, dates, and open questions.",
    "plan": "Give a practical plan with ordered steps, dependencies, and verification.",
}
HELP = """/help                    Show commands
/new                     Clear this session's conversation and attachments
/mode local|auto|code|write
/attach PATH             Attach a UTF-8 file to the next request
/skills                  List available prompt skills
/skill NAME TASK         Run a task with a reusable prompt skill
/usage [today|month|all_time]
/cost, /status, /models, /routing
/save PATH               Save this session as Markdown
/quit                    Exit Happex"""


def api(path, payload=None):
    request = Request(BASE + "/api/" + path, data=json.dumps(payload).encode() if payload is not None else None,
                      headers={"Content-Type": "application/json"})
    try:
        with CLIENT.open(request, timeout=900 if payload is not None else 8) as response:
            return json.load(response)
    except HTTPError as error:
        try:
            message = json.load(error).get("error", error.reason)
        except ValueError:
            message = error.reason
        raise RuntimeError(f"Happex HTTP {error.code}: {message}") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach Happex at {BASE}: {error.reason}") from error


def skill_names():
    return sorted(set(BUILT_INS) | {path.stem for path in SKILL_DIR.glob("*.md")})


def skill_text(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid skill name")
    path = SKILL_DIR / f"{name}.md"
    if path.is_file():
        return read_context(path)
    if name in BUILT_INS:
        return BUILT_INS[name]
    raise ValueError(f"Unknown skill: {name}. Use /skills to list skills.")


def read_context(path):
    path = Path(path).expanduser()
    with path.open("rb") as file:
        data = file.read(64 * 1024 + 1)
    if len(data) > 64 * 1024:
        raise ValueError(f"{path.name} exceeds the 64 KiB attachment limit")
    return data.decode("utf-8")


def show_report(command, argument=""):
    if command == "cost":
        print(api("cost")["report"])
    elif command == "models":
        for model in api("models")["models"]:
            print(model["name"])
    elif command == "usage":
        period = argument or "today"
        if period not in ("today", "month", "all_time"):
            raise ValueError("Usage window must be today, month, or all_time")
        print(json.dumps(api("usage")[period], indent=2))
    else:
        print(json.dumps(api({"status": "health", "routing": "routing/stats"}[command]), indent=2))


def send(prompt, mode, *, verbose=False, output_json=False):
    result = api("chat", {"prompt": prompt, "mode": mode})
    if output_json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(result["response"])
        if verbose:
            route = " → ".join(step["model"] for step in result["steps"])
            print(f"{route} | score {result['final_quality']:.0%} | estimated ${result['total_cost']:.5f}",
                  file=sys.stderr)
    return result["response"]


def interactive(mode):
    if sys.stdout.isatty():
        mark = "\n".join((
            "⠰⣦⡀⠀⠀⠀⠀⠀⢀⣴⠆",
            "⢸⣮⢻⣦⡀⠀⢀⣴⡟⣵⡇",
            "⢸⣿⣤⣝⢷⣤⡾⣫⣤⣿⡇",
            "⢸⣿⠛⣫⡾⠛⢷⣝⠛⣿⡇",
            "⢸⢟⣼⠟⠁⠀⠈⠻⣧⡻⡇",
            "⠰⠟⠁⠀⠀⠀⠀⠀⠈⠻⠆",
        ))
        if os.environ.get("TERM") != "dumb" and "NO_COLOR" not in os.environ:
            mark = f"\033[38;2;104;225;184m{mark}\033[0m"
        print(mark)
    print(f"Happex · {mode} mode · /help for commands")
    commands = [line.split()[0].rstrip(",") for line in HELP.splitlines()]
    commands.extend(("/status", "/models", "/routing"))

    def complete(prefix, index):
        matches = [command for command in commands if command.startswith(prefix)] if prefix.startswith("/") else []
        return matches[index] if index < len(matches) else None

    readline.set_completer_delims(" \t")
    readline.set_completer(complete)
    readline.parse_and_bind("bind ^I rl_complete" if "libedit" in (readline.__doc__ or "") else "tab: complete")
    history, attachments = [], []
    while True:
        try:
            line = input(f"happex [{mode}] › ").strip()
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print("\nUse /quit to exit.")
            continue
        if not line:
            continue
        try:
            prompt = line
            if line.startswith("/") or line in ("quit", "exit", "q", "cost"):
                command, _, argument = line.removeprefix("/").partition(" ")
                argument = argument.strip()
                if command in ("quit", "exit", "q"):
                    return
                if command == "help":
                    print(HELP)
                elif command == "new":
                    history.clear()
                    attachments.clear()
                    print("New conversation.")
                elif command == "mode":
                    if argument not in ("local", "auto", "code", "write"):
                        raise ValueError("Choose local, auto, code, or write")
                    mode = argument
                    print(f"Mode: {mode}")
                elif command == "attach":
                    context = read_context(argument)
                    if sum(len(item) for item in attachments) + len(context) > 64 * 1024:
                        raise ValueError("Attachments exceed the combined limit")
                    attachments.append(context)
                    print("Attached for the next message.")
                elif command == "skills":
                    print("\n".join(skill_names()))
                elif command == "save":
                    with Path(argument).expanduser().open("x", encoding="utf-8") as file:
                        file.write("\n\n".join(f"## {role}\n\n{text}" for role, text in history))
                    print("Conversation saved.")
                elif command in ("cost", "usage", "status", "models", "routing"):
                    show_report(command, argument)
                elif command == "skill":
                    name, _, task = argument.partition(" ")
                    if not task.strip():
                        raise ValueError("Use /skill NAME TASK")
                    prompt = f"Skill guidance:\n{skill_text(name)}\n\nTask:\n{task}"
                else:
                    raise ValueError("Unknown command. Use /help.")
                if command != "skill":
                    continue
            prior = "\n\n".join(f"{role}: {content}" for role, content in history[-8:])[-12000:]
            pieces = [f"Previous conversation:\n{prior}"] if prior else []
            pieces.extend(f"Attached reference text:\n{context}" for context in attachments)
            pieces.append(f"Current request:\n{prompt}" if pieces else prompt)
            answer = send("\n\n".join(pieces), mode, verbose=True)
            history.extend((("You", prompt), ("Happex", answer)))
            attachments.clear()
        except KeyboardInterrupt:
            print("\nStopped waiting for the reply.")
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Error: {error}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Run without arguments for interactive chat.")
    parser.add_argument("prompt", nargs="*")
    parser.add_argument("-i", "--interactive", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--mode", choices=("local", "auto", "code", "write"), default="local")
    legacy = parser.add_mutually_exclusive_group()
    legacy.add_argument("--code", metavar="PROMPT")
    legacy.add_argument("--write", metavar="PROMPT")
    legacy.add_argument("--local-only", metavar="PROMPT")
    reports = parser.add_mutually_exclusive_group()
    reports.add_argument("--cost", action="store_true")
    reports.add_argument("--usage", nargs="?", const="today", choices=("today", "month", "all_time"))
    reports.add_argument("--status", action="store_true")
    reports.add_argument("--models", action="store_true")
    reports.add_argument("--routing", action="store_true")
    reports.add_argument("--show-config", action="store_true")
    parser.add_argument("--skill")
    parser.add_argument("--file")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        for name in ("cost", "usage", "status", "models", "routing", "show_config"):
            if getattr(args, name):
                if name == "show_config":
                    print(json.dumps(api("config"), indent=2))
                else:
                    show_report(name, args.usage or "")
                return 0
        mode = "code" if args.code else "write" if args.write else "local" if args.local_only else args.mode
        prompt = args.code or args.write or args.local_only or " ".join(args.prompt)
        if args.interactive or (not prompt and not args.file and sys.stdin.isatty()):
            interactive(mode)
            return 0
        if not prompt and not args.file:
            prompt = sys.stdin.read()
        if args.file:
            prompt = "\n\n".join(filter(None, (prompt, read_context(args.file))))
        if not prompt.strip():
            raise ValueError("Enter a prompt or supply a file")
        if args.skill:
            prompt = f"Skill guidance:\n{skill_text(args.skill)}\n\nTask:\n{prompt}"
        send(prompt, mode, verbose=args.verbose, output_json=args.json)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
