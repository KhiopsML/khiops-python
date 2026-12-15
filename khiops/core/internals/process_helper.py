######################################################################################
# Copyright (c) 2023-2025 Orange. All rights reserved.                               #
# This software is distributed under the BSD 3-Clause-clear License, the text of     #
# which is available at https://spdx.org/licenses/BSD-3-Clause-Clear.html or         #
# see the "LICENSE.md" file for more details.                                        #
######################################################################################

"""Helpers for handling operating system processes."""

import re
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal, TextIO

_PROGRESSION_MARKER_PATTERN = re.compile(
    r"progression_start|Completed task|progression_stop"
)
_PROGRESSION_EVENT_TYPE_BY_MARKER: dict[
    str, Literal["progression_start", "completed_task", "progression_stop"]
] = {
    "progression_start": "progression_start",
    "Completed task": "completed_task",
    "progression_stop": "progression_stop",
}


@dataclass(frozen=True)
class ProgressEvent:
    """A progression event extracted from a Khiops stdout line coming from redirected progression file."""

    event_type: Literal["progression_start", "completed_task", "progression_stop"]
    message: str


class ProgressTracker:
    """Collects progression events from Khiops progress file lines redirected to stdout."""

    def __init__(self, progress_events: list[ProgressEvent]):
        self.events = progress_events

    def __call__(self, stdout_line: str) -> None:
        for match in _PROGRESSION_MARKER_PATTERN.finditer(stdout_line):
            marker = match.group()
            self.events.append(
                ProgressEvent(_PROGRESSION_EVENT_TYPE_BY_MARKER[marker], stdout_line)
            )


def listen_stdout(
    stdout_stream: TextIO,
    progress_callback: Callable[[str], object] | None = None,
) -> str:
    """Reads stdout lines and forwards them to the progress callback if provided."""

    output_lines = []
    callback_error = None

    for line in stdout_stream:
        if progress_callback is not None:
            if callback_error is None:
                try:
                    progress_callback(line.rstrip("\r\n"))
                except Exception as error:  # Keep draining stdout before propagating error, for debugging/testing purpose only, should never happen in production : ProgressTracker parsing should not raise exceptions
                    callback_error = error
        output_lines.append(line)

    if callback_error is not None:
        raise callback_error

    return "".join(output_lines)


def run_khiops_in_subprocess(
    khiops_env: dict[Any, Any] | dict[str, str],
    khiops_process_args: list[Any],
    progress_callback: Callable[[str], object] | None,
) -> tuple[int, str, str]:
    """Run Khiops and return its return code, stderr, and stdout.

    The callback, if provided, is called for each stdout line while the process runs.
    """
    if progress_callback is None:
        # Execute the process
        with subprocess.Popen(
            khiops_process_args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf8",
            errors="replace",
            universal_newlines=True,
            env=khiops_env,
        ) as khiops_process:
            stdout, stderr = khiops_process.communicate()
            return_code = khiops_process.returncode
    else:
        # Execute the process
        with subprocess.Popen(
                khiops_process_args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf8",
                errors="replace",
                universal_newlines=True,
                env=khiops_env,
        ) as khiops_process:
            with ThreadPoolExecutor(max_workers=1) as executor:
                stdout_future = executor.submit(
                    listen_stdout, khiops_process.stdout, progress_callback
                )
                stderr = khiops_process.stderr.read()  # blocking read of stderr while stdout is being processed in the background thread
                stdout = stdout_future.result()
            return_code = khiops_process.wait()
    return return_code, stderr, stdout