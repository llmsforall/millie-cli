#!/usr/bin/env python3
"""Run a tool-call smoke test on each supplied local GGUF in an isolated Millie home."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request


MARKER = "millie-runtime-smoke-ok"


def check_model(binary, slug, model, timeout):
    with tempfile.TemporaryDirectory(prefix="millie-runtime-smoke-") as directory:
        home = Path(directory)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]

        env = {name: value for name, value in os.environ.items() if not name.startswith("MILLIE_")}
        env["MILLIE_HOME"] = str(home)
        args = [
            str(binary), "exec", "--skip-git-repo-check", "--sandbox", "read-only",
            "--model", slug, "--llama-model-path", str(model), "--llama-port", str(port),
            "--no-vision", "--json", "-c", "llamacpp.thinking_budget=0",
            "-c", "llamacpp.max_output_tokens=192", "-c", "llamacpp.ctx_size=16384",
            f"Use the shell tool to run exactly `printf {MARKER}`. Report what it printed.",
        ]
        if not slug.startswith("millie-2-"):
            args[args.index("llamacpp.ctx_size=16384")] = "llamacpp.ctx_size=8192"
            args[-1:-1] = ["-c", "llamacpp.temperature=0"]
        result = subprocess.run(
            args, cwd=home, env=env, stdin=subprocess.DEVNULL, capture_output=True,
            text=True, timeout=timeout,
        )
        server_log = home / "llama-server.log"
        if result.returncode != 0:
            diagnostic = server_log.read_text(errors="replace")[-5000:] if server_log.exists() else ""
            raise RuntimeError(f"{slug} failed\n{result.stderr}\n{result.stdout}\n{diagnostic}")

        events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        items = [event["item"] for event in events if event.get("type") == "item.completed"]
        assert any(
            item.get("type") == "command_execution" and item.get("exit_code") == 0
            and item.get("aggregated_output", "").strip() == MARKER for item in items
        ), (slug, items)
        assert any(
            item.get("type") == "agent_message" and MARKER in item.get("text", "") for item in items
        ), (slug, items)

        # The CLI owns the new server and its on-disk scratch should be gone
        # after the supervisor reaps the child.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with socket.socket() as probe:
                probe.settimeout(0.2)
                listening = probe.connect_ex(("127.0.0.1", port)) == 0
            if not listening and not list(home.glob("millie2-kv-*")):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"{slug} left a listener or scratch directory behind")
        print(f"PASS {slug} ({model.name})", flush=True)


def check_resumed_session(binary, slug, model, timeout):
    """Attach three CLI turns to one runtime so later requests see the earlier tool history."""
    with tempfile.TemporaryDirectory(prefix="millie-runtime-resume-") as tmp:
        home = Path(tmp)
        env = {k: v for k, v in os.environ.items() if not k.startswith("MILLIE_")}
        env["MILLIE_HOME"] = tmp
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = subprocess.Popen(
            [str(binary.with_name("millie-chat")), str(model.parent), "--port", str(port)],
            env=env, cwd=home,
        )
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1):
                        break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError(f"{slug} server failed to become ready")
            flags = [
                str(binary), "--model", slug, "--llama-model-path", str(model),
                "--llama-port", str(port), "-c", "llamacpp.ctx_size=16384",
                "-c", "llamacpp.max_output_tokens=256", "exec", "--json",
                "--skip-git-repo-check", "--sandbox", "read-only",
            ]
            turns = [
                ("Run `printf check-271` with the shell tool and tell me what it printed.", "check-271"),
                ("Repeat the previous result without using a tool.", None),
                ("Run `printf check-593` with the shell tool. Then list both results.", "check-593"),
            ]
            for turn, (prompt, expected_output) in enumerate(turns):
                resume = ["resume", "--last"] if turn else []
                result = subprocess.run(
                    [*flags, *resume, prompt], env=env, cwd=home, text=True,
                    stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=True,
                )
                events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
                items = [event["item"] for event in events if event.get("type") == "item.completed"]
                replies = " ".join(item["text"] for item in items if item["type"] == "agent_message")
                outputs = [item.get("aggregated_output", "").strip() for item in items
                           if item["type"] == "command_execution" and item.get("exit_code") == 0]
                assert "check-271" in replies, (turn, items)
                if expected_output:
                    assert expected_output in outputs and expected_output in replies, (turn, items)
                else:
                    assert not outputs, (turn, items)
            print(f"PASS {slug} resumed tool/reply conversation", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("millie", type=Path, help="Millie executable inside the extracted release bundle")
    parser.add_argument("--model", action="append", nargs=2, metavar=("SLUG", "GGUF"), required=True)
    parser.add_argument("--timeout", type=int, default=480, help="Per-model timeout in seconds")
    parser.add_argument("--resume", action="store_true", help="Also test mixed tool/reply turns with Millie 2")
    args = parser.parse_args()
    for slug, model in args.model:
        binary, weights = args.millie.absolute(), Path(model).absolute()
        check_model(binary, slug, weights, args.timeout)
        if args.resume and slug.startswith("millie-2-"):
            check_resumed_session(binary, slug, weights, args.timeout)


if __name__ == "__main__":
    main()
