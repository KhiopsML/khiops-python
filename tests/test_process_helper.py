######################################################################################
# Copyright (c) 2023-2025 Orange. All rights reserved.                               #
# This software is distributed under the BSD 3-Clause-clear License, the text of     #
# which is available at https://spdx.org/licenses/BSD-3-Clause-Clear.html or         #
# see the "LICENSE.md" file for more details.                                        #
######################################################################################

"""Integration tests for process helpers."""

import os
import sys
import unittest

from khiops.core.internals.process_helper import (
    ProgressEvent,
    ProgressTracker,
    run_khiops_in_subprocess,
)


class ProgressTrackerTests(unittest.TestCase):
    """Tests progress event extraction."""

    def test_extracts_progression_events_from_stdout(self):
        progress_events = []
        tracker = ProgressTracker(progress_events)
        start_line = "2026-10-30 16:52:56     progression_start"
        task_line = (
            "2026-10-30 16:52:56     Completed task  15      Database basic stats"
        )
        stop_line = "2026-10-30 16:52:56     progression_stop"

        tracker(start_line)
        tracker("Khiops process output")
        tracker(task_line)
        tracker(stop_line)

        self.assertEqual(
            progress_events,
            [
                ProgressEvent("progression_start", start_line),
                ProgressEvent("completed_task", task_line),
                ProgressEvent("progression_stop", stop_line),
            ],
        )

    def test_extracts_multiple_completed_tasks_from_one_stdout_line(self):
        progress_events = []
        tracker = ProgressTracker(progress_events)
        line = (
            "2026-10-30 Completed task 30 Finalization  "
            "2026-10-30 Completed task 31 Ok"
        )

        tracker(line)

        self.assertEqual(
            progress_events,
            [
                ProgressEvent("completed_task", line),
                ProgressEvent("completed_task", line),
            ],
        )


class ProcessHelperIntegrationTests(unittest.TestCase):
    """Test process helpers with real subprocesses."""

    def test_run_khiops_in_subprocess_captures_both_streams(self):
        """Captures stdout and stderr while forwarding stdout lines."""

        stdout_payload = "stdout output " * 20_000
        stderr_payload = "stderr output " * 20_000
        progress_line = (
            "2026-10-30 16:52:56     Completed task  15      Database basic stats"
        )
        script = (
            "import sys;"
            "sys.stdout.write('stdout output ' * 20000 + '\\n');"
            "sys.stdout.flush();"
            "sys.stderr.write('stderr output ' * 20000 + '\\n');"
            "sys.stderr.flush();"
            f"sys.stdout.write({progress_line!r} + '\\n');"
            "sys.stdout.flush()"
        )
        progress_records = []

        return_code, stderr, stdout = run_khiops_in_subprocess(
            os.environ.copy(),
            [sys.executable, "-c", script],
            progress_records.append,
        )

        self.assertEqual(return_code, 0)
        self.assertEqual(stderr, f"{stderr_payload}\n")
        self.assertEqual(stdout, f"{stdout_payload}\n{progress_line}\n")
        self.assertEqual(progress_records, [f"{stdout_payload}", progress_line])


if __name__ == "__main__":
    unittest.main()
