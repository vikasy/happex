# Happex on macOS

The Mac app opens the existing Happex interface in its own window. It uses the
Happex service at `http://localhost:8585/` and its existing launch agent.
The app has its own WebKit history and settings storage. The backend's token
usage and routing logs are shared by the browser, app, and terminal clients.

Build a bundle at a new path using `bash desktop/build.sh /absolute/path/Happex.app`.
The builder uses the macOS command-line tools and signs the bundle locally.

Run `./hap` from the project or `hap` if the launcher is on your PATH.
Type `/help` for slash commands. The CLI defaults to Local Only.
Use `/mode auto` or `--mode auto` to allow cloud scoring and refinement.
Reusable user skills are UTF-8 Markdown prompt files at
`~/.hybrid-ai/skills/<name>.md`. They provide instructions and do not execute code.
Use `/skills` to list available skills and `/skill <name> <task>` to use one.
