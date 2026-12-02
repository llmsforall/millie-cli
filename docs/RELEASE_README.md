# Millie

Keep the bundle's bin directory and its supporting files together. If installed
through the installer, run millie from a terminal in your project. After manual
extraction, you can run ./bin/millie from the extracted bundle directory, or add
its bin directory to PATH and run millie from your project.

## Run Millie 2

Install the CLI bundle and Python 3.9 or newer. Millie 2 runs on Apple Silicon with macOS 26 or newer, and on Linux x86-64 with a Vulkan GPU supporting 32-lane subgroups. The bundled Millie 2 Linux server needs glibc 2.34+ and libstdc++ with GLIBCXX_3.4.30 (for example, Ubuntu 22.04 with current updates or Debian 12). The CLI starts the bundled [Millie Runtime 0.2.0](https://github.com/llmsforall/millie-runtime/releases/tag/v0.2.0) server for your session.

Download the complete [Q3](https://huggingface.co/llmsforall/Millie-2-Q3) or [Ternary](https://huggingface.co/llmsforall/Millie-2-Ternary) directory, including the matching MTP head. For example, with the Hugging Face CLI installed:

```sh
hf download llmsforall/Millie-2-Q3 --local-dir "$HOME/.millie/models/millie-2-q3"
millie --model millie-2-q3
```

For Ternary, substitute `llmsforall/Millie-2-Ternary` and `millie-2-ternary`. If you already have the model elsewhere, point to its GGUF in place:

```sh
millie --model millie-2-q3 --llama-model-path "/path/to/Millie-2-Q3/Millie-2-Q3.gguf"
```

Start: millie
Choose a model: millie --model select
Resume: millie resume
Memory help example: millie --model-context-window 16384 --no-vision
Check model updates: millie models check-updates
Install model updates: millie models update
Command reference: millie --help

Your last explicit model choice is remembered. Missing model files require
approval; add --download for noninteractive use. On a 16 GB Apple Silicon Mac,
9GB is recommended; 11GB fits but is tight. Memory estimates need headroom for
other applications. Close sessions using the old server before changing model,
vision or memory settings. The session that starts the managed server owns it;
exiting that session stops it unless --keep-model-server was requested.

Guides:

- Getting started: https://github.com/llmsforall/millie-cli/blob/main/docs/getting-started.md
- Memory troubleshooting: https://github.com/llmsforall/millie-cli/blob/main/docs/memory.md
- Configuration: https://github.com/llmsforall/millie-cli/blob/main/docs/config.md
- Model updates: https://github.com/llmsforall/millie-cli/blob/main/docs/config.md#model-updates

The links above follow the main branch. For documentation matching a specific
release, select its tag in the source repository and open the docs directory.
