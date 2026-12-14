# Happex

Happex is a local chat app, terminal client, and macOS desktop wrapper. It starts
with Ollama and can optionally use Claude, Gemini, Grok, and OpenAI to score or
refine answers. Token usage and routing decisions are recorded locally.

## Run

Install Python 3.10 or newer and a version of Ollama that supports Qwen3.8.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
ollama pull qwen3.8:27b
ollama pull llama3.1:8b
.venv/bin/python server.py
```

Open [Happex Chat](http://localhost:8585/) or run `./hap`. The CLI starts in
Local Only mode. Type `/help` for commands. For the desktop bundle, see
[desktop/README.md](desktop/README.md).

## Optional cloud credentials

Set the provider's API key in the server environment using
`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `XAI_API_KEY`, or `GEMINI_API_KEY`.
For xAI and Gemini, `python3 set-xai-key.py xai` and
`python3 set-xai-key.py gemini` can store keys outside the checkout.
Keep credentials out of version control. Auto mode may send drafts and excerpts
to a cloud provider for scoring or refinement. Local Only keeps inference and
scoring on the Mac.

For a file-based request, run
`.venv/bin/python happex-file.py task.md answer.md`. Add `--cloud` to allow
cloud refinement. The routing history and token ledger live under
`~/.hybrid-ai/`. Export them from the chat settings.
