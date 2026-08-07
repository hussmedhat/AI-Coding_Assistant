# execution/code_runner.py

import sys
import subprocess
import tempfile
import os

from core.models import ExecutionResult


class CodeRunner:
    def __init__(self, timeout_seconds: int = 10):
        self.timeout_seconds = timeout_seconds

    def run(self, code: str, language: str = "python") -> ExecutionResult:
        if language != "python":
            return ExecutionResult(
                stdout="", stderr=f"Execution not supported for language: {language}", success=False
            )

        # encoding="utf-8" is required on Windows — without it, Python falls
        # back to the OS default (often cp1252/"charmap"), which can't write
        # many Unicode characters the LLM might produce (smart dashes, quotes,
        # emoji, etc.) and fails with a UnicodeEncodeError.
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        try:
            result = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                encoding="utf-8",  # ensure stdout/stderr are decoded consistently too
                timeout=self.timeout_seconds,
            )
            return ExecutionResult(
                stdout=result.stdout,
                stderr=result.stderr,
                success=(result.returncode == 0),
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                stdout="", stderr=f"Execution timed out after {self.timeout_seconds} seconds.", success=False
            )
        except FileNotFoundError:
            return ExecutionResult(
                stdout="",
                stderr=(
                    f"Could not launch the Python interpreter at '{sys.executable}'. "
                    "On Windows this usually means the python.exe App Execution Alias is "
                    "intercepting the call — go to Settings > Apps > Advanced app settings > "
                    "App execution aliases and turn off 'python.exe' / 'python3.exe' there."
                ),
                success=False,
            )
        finally:
            os.remove(tmp_path)