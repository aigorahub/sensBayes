"""Launch Streamlit without importing it in the CLI process."""

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Never


def _launch(command: list[str]) -> int:
    if os.name == "posix":
        os.execv(command[0], command)
    return subprocess.call(command)


def _invalid_port(value: str) -> Never:
    raise argparse.ArgumentTypeError(f"Port must be between 1 and 65535, got {value!r}")


def _port(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        _invalid_port(value)
    if not 1 <= number <= 65535:
        _invalid_port(value)
    return number


def main(argv: list[str] | None = None) -> int:
    """Start the local dashboard, or explain how to install its dependencies."""
    parser = argparse.ArgumentParser(description="Run the local sensBayes dashboard.")
    parser.add_argument("--port", type=_port, default=8501)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    if importlib.util.find_spec("streamlit") is None:
        print(
            'Install the dashboard with pip install "sensbayes[dashboard]" '
            '(or from GitHub: pip install "sensbayes[dashboard] @ '
            'git+https://github.com/aigorahub/sensBayes.git#subdirectory=python")',
            file=sys.stderr,
        )
        return 1

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).with_name("app.py")),
        f"--server.port={args.port}",
        f"--server.address={args.host}",
        "--browser.gatherUsageStats=false",
        "--server.maxUploadSize=1",
        "--server.showEmailPrompt=false",
        "--client.toolbarMode=minimal",
        "--theme.base=light",
        "--theme.primaryColor=#A34A38",
        "--theme.backgroundColor=#F7F6F2",
        "--theme.secondaryBackgroundColor=#EFECE4",
        "--theme.textColor=#1A2721",
    ]
    if args.no_browser:
        command.append("--server.headless=true")
    return _launch(command)
