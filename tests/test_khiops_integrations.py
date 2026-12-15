######################################################################################
# Copyright (c) 2023-2025 Orange. All rights reserved.                               #
# This software is distributed under the BSD 3-Clause-clear License, the text of     #
# which is available at https://spdx.org/licenses/BSD-3-Clause-Clear.html or         #
# see the "LICENSE.md" file for more details.                                        #
######################################################################################
"""Various integration tests"""

import io
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import khiops.core as kh
import khiops.core.internals.filesystems as fs
import khiops.core.internals.runner as runner_module
from khiops import get_compatible_khiops_version, tools
from khiops.core.exceptions import KhiopsEnvironmentError
from khiops.core.internals.common import CommandLineOptions
from khiops.core.internals.runner import (
    KhiopsLocalRunner,
    _build_khiops_process_environment,
)
from khiops.core.internals.version import KhiopsVersion
from khiops.extras.docker import KhiopsDockerRunner
from khiops.sklearn.estimators import KhiopsClassifier
from tests.test_helper import KhiopsTestHelper

# Eliminate protected-access check from these tests
# pylint: disable=protected-access


class KhiopsRunnerEnvironmentTests(unittest.TestCase):
    """Test that runners in different environments work"""

    @unittest.skipIf(
        os.environ.get("SKIP_EXPENSIVE_TESTS", "false").lower() == "true",
        "Skipping expensive test",
    )
    def test_samples_are_downloaded_according_to_the_runner_setting(self):
        """Test that samples are downloaded to the runner samples directory"""

        # Save initial state
        initial_runner = kh.get_runner()
        initial_khiops_samples_dir = os.environ.get("KHIOPS_SAMPLES_DIR")

        # Test that default samples download location is consistent with the
        # KhiopsLocalRunner samples directory
        with tempfile.TemporaryDirectory() as tmp_samples_dir:

            # Set environment variable to the temporary samples dir
            os.environ["KHIOPS_SAMPLES_DIR"] = tmp_samples_dir

            # Create test runner to update samples dir to tmp_samples_dir,
            # according to the newly-set environment variable
            test_runner = KhiopsLocalRunner()

            # Set current runner to the test runner
            kh.set_runner(test_runner)

            # Check that samples are not in tmp_samples_dir
            with self.assertRaises(AssertionError):
                self.assert_samples_dir_integrity(tmp_samples_dir)

            # Download samples into existing, but empty, tmp_samples_dir
            # Check that samples have been downloaded to tmp_samples_dir
            tools.download_datasets(force_overwrite=True)
            self.assert_samples_dir_integrity(tmp_samples_dir)

        # Remove KHIOPS_SAMPLES_DIR
        # Create test runner to update samples dir to the default runner samples
        # dir, following the deletion of the KHIOPS_SAMPLES_DIR environment
        # variable
        # Set current runner to the test runner
        del os.environ["KHIOPS_SAMPLES_DIR"]
        test_runner = KhiopsLocalRunner()
        kh.set_runner(test_runner)

        # Get the default runner samples dir
        default_runner_samples_dir = kh.get_samples_dir()

        # Move existing default runner samples dir contents to temporary directory
        if os.path.isdir(default_runner_samples_dir):
            tmp_initial_samples_dir = tempfile.mkdtemp()
            shutil.copytree(
                default_runner_samples_dir,
                tmp_initial_samples_dir,
                dirs_exist_ok=True,
            )
            shutil.rmtree(default_runner_samples_dir)
        else:
            tmp_initial_samples_dir = None

        # Check that the samples are not present in the default runner
        # samples dir
        with self.assertRaises(AssertionError):
            self.assert_samples_dir_integrity(default_runner_samples_dir)

        # Download datasets to the default runner samples dir (which
        # should be created on this occasion)
        # Default samples dir does not exist anymore
        # Check that the default samples dir is populated
        tools.download_datasets()
        self.assert_samples_dir_integrity(default_runner_samples_dir)

        # Clean-up default samples dir
        shutil.rmtree(default_runner_samples_dir)

        # Restore initial state:
        # - initial samples dir contents if previously present
        # - initial KHIOPS_SAMPLES_DIR if set
        # - initial runner
        if tmp_initial_samples_dir is not None and os.path.isdir(
            tmp_initial_samples_dir
        ):
            shutil.copytree(
                tmp_initial_samples_dir,
                default_runner_samples_dir,
                dirs_exist_ok=True,
            )

            # Remove temporary directory
            shutil.rmtree(tmp_initial_samples_dir)
        if initial_khiops_samples_dir is not None:
            os.environ["KHIOPS_SAMPLES_DIR"] = initial_khiops_samples_dir
        kh.set_runner(initial_runner)

    def assert_samples_dir_integrity(self, samples_dir):
        """Checks that the samples dir has the expected structure"""
        expected_dataset_names = [
            "Accidents",
            "AccidentsSummary",
            "Adult",
            "Customer",
            "CustomerExtended",
            "Iris",
            "Letter",
            "Mushroom",
            "NegativeAirlineTweets",
            "SpliceJunction",
            "WineReviews",
        ]
        self.assertTrue(os.path.isdir(samples_dir))
        for ds_name in expected_dataset_names:
            self.assertIn(ds_name, os.listdir(samples_dir))

    @unittest.skipIf(
        platform.system() != "Linux", "Skipping test for non-Linux platform"
    )
    def test_runner_has_mpiexec_on_linux(self):
        """Test that local runner has executable mpiexec on Linux if MPI is installed"""
        # Check package is installed on supported platform:
        # Check /etc/os-release for Linux version
        linux_distribution = None
        openmpi_found = None
        with open(
            os.path.join(os.sep, "etc", "os-release"), encoding="ascii"
        ) as os_release_info:
            for entry in os_release_info:
                if entry.startswith("NAME"):
                    linux_distribution = entry.split("=")[-1].strip('"\n').lower()
                    break

        # Check if OpenMPI is installed on the Debian Linux OS
        if linux_distribution == "ubuntu":
            with subprocess.Popen(
                ["dpkg", "-l", "openmpi-bin"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
            ) as openmpi_query:
                stdout, _ = openmpi_query.communicate()
                if openmpi_query.returncode != 0:
                    openmpi_found = False
                for line in stdout.splitlines():
                    # openmpi installed
                    if all(field in line for field in ("ii", "openmpi")):
                        openmpi_found = True
                        break
                else:
                    openmpi_found = False

        # Check if openmpi is installed on the CentOS / Rocky Linux OS
        elif linux_distribution == "rocky linux":
            with subprocess.Popen(
                ["yum", "list", "installed", "openmpi"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                universal_newlines=True,
            ) as openmpi_query:
                stdout, _ = openmpi_query.communicate()
                if openmpi_query.returncode != 0:
                    openmpi_found = False
                for line in stdout.splitlines():
                    # openmpi installed
                    if line.startswith("openmpi"):
                        openmpi_found = True
                        break
                else:
                    openmpi_found = False
        else:
            self.skipTest("Skipping test: platform not Ubuntu or Rocky Linux")
        if openmpi_found:
            runner = kh.get_runner()
            if not runner.mpi_command_args:
                self.fail("MPI support found, but MPI command args not set")
            mpiexec_path = runner.mpi_command_args[0]
            self.assertTrue(os.path.exists(mpiexec_path))
            self.assertTrue(os.path.isfile(mpiexec_path))
            self.assertTrue(os.access(mpiexec_path, os.X_OK))
        else:
            self.skipTest("Skipping test: MPI support is not installed")

    def test_environment_error_on_bogus_khiops_env_script(self):
        """Test that error is raised on reading erroneous khiops_env script"""

        with tempfile.TemporaryDirectory() as temp_dir:

            # Create temporary khiops_env binary dir
            # Note: The "bin" subdir is needed for Windows.
            temp_khiops_env_dir = os.path.join(temp_dir, "bin")
            os.makedirs(temp_khiops_env_dir)

            # Create temporary khiops_env path
            temp_khiops_env_file_path = os.path.join(temp_khiops_env_dir, "khiops_env")

            if platform.system() == "Windows":
                temp_khiops_env_file_path += ".cmd"

            # Replace the khiops_env with a script that fails showing an error message
            with open(
                temp_khiops_env_file_path, "w", encoding="utf-8"
            ) as temp_khiops_env_file:
                test_error_message = "Test Khiops environment error"
                if platform.system() == "Windows":
                    temp_khiops_env_file.write("@echo off\r\n")
                    temp_khiops_env_file.write(f"echo {test_error_message}>&2\r\n")
                    temp_khiops_env_file.write("exit /b 1")
                else:
                    temp_khiops_env_file.write("#!/bin/bash\n")
                    temp_khiops_env_file.write(f'>&2 echo "{test_error_message}"\n')
                    temp_khiops_env_file.write("exit 1")

            # Make the temporary khiops_env file executable
            os.chmod(
                temp_khiops_env_file_path,
                os.stat(temp_khiops_env_file_path).st_mode | stat.S_IEXEC,
            )

            if platform.system() == "Windows":
                # Because of a Windows specific implementation
                # mocking the new kniops_env location is different from changing
                # the PATH environment variable
                import sysconfig

                with (
                    patch.object(
                        sysconfig, "get_path", return_value=temp_khiops_env_dir
                    ),
                    self.assertRaises(KhiopsEnvironmentError) as context,
                ):
                    _ = KhiopsLocalRunner()
            else:
                # On every other platform, prepending the temporary folder to the PATH
                # is enough to mock the new kniops_env location

                # Store initial PATH
                original_path_env_var = os.environ["PATH"]

                # Prepend path to temporary khiops_env to PATH
                os.environ["PATH"] = (
                    temp_khiops_env_dir + os.pathsep + original_path_env_var
                )

                # Create new KhiopsLocalRunner and capture the exception
                with self.assertRaises(KhiopsEnvironmentError) as context:
                    _ = KhiopsLocalRunner()

                # Restore initial PATH
                os.environ["PATH"] = original_path_env_var

        # Check that the script error message matches the expected one
        expected_msg_prefix = (
            "Error initializing the environment for Khiops from the "
            f"{temp_khiops_env_file_path} script. "
        )
        output_msg = str(context.exception)
        self.assertTrue(output_msg.startswith(expected_msg_prefix))

    @unittest.skipIf(
        platform.system() != "Linux", "Skipping test for non-Linux platform"
    )
    def test_runner_environment_for_openmpi5(self):
        """Test if KHIOPS_MPI_HOME is actually exported
        and HOME is corrected for OpenMPI 5+"""

        # Store initial HOME, then delete it from the environment
        initial_home = os.environ.pop("HOME", "")

        # Trigger the environment initialization
        _ = kh.get_runner().khiops_version

        khiops_env = _build_khiops_process_environment()

        # Check `KHIOPS_MPI_HOME` is correctly exported for OpenMPI 5+
        self.assertIsNotNone(os.environ.get("KHIOPS_MPI_HOME"))

        # Check HOME is corrected in the new process environment
        self.assertIn("HOME", khiops_env)
        self.assertEqual(
            khiops_env["KHIOPS_MPI_HOME"],
            khiops_env["HOME"],
        )

        # Restore initial HOME in the environment
        if initial_home:
            os.environ["HOME"] = initial_home

    def test_runner_environment_initialization(self):
        """Test that local runner initializes/ed its environment properly

        !!! note

            To test a real initialization this test should be executed alone.
        """

        # Obtain the current runner
        runner = kh.get_runner()

        # Check that MODL* files as set in the runner exist and are executable
        self.assertTrue(os.path.isfile(runner.khiops_path))
        self.assertTrue(os.access(runner.khiops_path, os.X_OK))
        self.assertTrue(os.path.isfile(runner.khiops_coclustering_path))
        self.assertTrue(os.access(runner.khiops_coclustering_path, os.X_OK))

        # Check that mpiexec is set correctly in the runner:
        if runner.mpi_command_args:
            mpiexec_path = runner.mpi_command_args[0]
            self.assertTrue(os.path.exists(mpiexec_path))
            self.assertTrue(os.path.isfile(mpiexec_path))
            self.assertTrue(os.access(mpiexec_path, os.X_OK))

        # Check that runner creation sets `KHIOPS_API_MODE` to `true`
        # Store original KHIOPS_API_MODE if any, then delete it from the
        # environment if present
        original_khiops_api_mode = os.environ.get("KHIOPS_API_MODE")
        if original_khiops_api_mode is not None:
            del os.environ["KHIOPS_API_MODE"]

        # Create fresh runner
        _ = KhiopsLocalRunner()

        # Get KHIOPS_API_MODE as set after runner initialization
        env_khiops_api_mode = os.environ.get("KHIOPS_API_MODE")

        # Restore original KHIOPS_API_MODE, if any
        if original_khiops_api_mode is not None:
            os.environ["KHIOPS_API_MODE"] = original_khiops_api_mode

        self.assertEqual(env_khiops_api_mode, "true")

    def test_explicit_runner_environment_is_isolated_and_reaches_subprocesses(self):
        """Test explicit runner environments reach both subprocess boundaries"""
        initial_process_environment = os.environ.copy()
        isolated_environment = initial_process_environment.copy()
        isolated_environment.update(
            {
                "KHIOPS_PROC_NUMBER": "7",
                "KHIOPS_MEMORY_LIMIT": "256",
                "KHIOPS_TMP_DIR": "/isolated/tmp",
                "HOME": "/isolated/home",
            }
        )

        # Portable path to the Python interpreter
        tool_path = sys.executable

        mock_popen = MagicMock()
        mock_popen.return_value.__enter__.return_value.communicate.return_value = (
            "KHIOPS_MPI_HOME /isolated/mpi\n"
            f"KHIOPS_PATH {tool_path}\n"
            f"KHIOPS_COCLUSTERING_PATH {tool_path}\n"
            "KHIOPS_MPI_COMMAND mpiexec\n"
            "KHIOPS_API_MODE false\n",
            "",
        )
        mock_popen.return_value.__enter__.return_value.returncode = 0

        with patch.object(
            runner_module, "_infer_khiops_installation_method", return_value="conda"
        ):
            with patch.object(
                KhiopsLocalRunner,
                "_infer_khiops_env_from_path",
                return_value="/bin/echo",
            ):
                with patch.object(KhiopsLocalRunner, "_check_tools"):
                    with patch.object(
                        KhiopsLocalRunner, "_initialize_default_samples_dir"
                    ):
                        with patch.object(
                            runner_module.subprocess, "Popen", mock_popen
                        ):
                            runner = KhiopsLocalRunner(environment=isolated_environment)
                            runner.raw_run("khiops", [], use_mpi=False)

        self.assertEqual(os.environ, initial_process_environment)
        self.assertEqual(runner._environment["KHIOPS_MPI_COMMAND"], "mpiexec")
        self.assertEqual(runner._environment["KHIOPS_API_MODE"], "true")
        self.assertEqual(
            mock_popen.call_args_list[0].kwargs["env"], isolated_environment
        )
        final_environment = mock_popen.call_args_list[1].kwargs["env"]
        self.assertEqual(final_environment["KHIOPS_API_MODE"], "true")
        self.assertEqual(final_environment["KHIOPS_PROC_NUMBER"], "7")
        self.assertEqual(final_environment["KHIOPS_MEMORY_LIMIT"], "256")
        self.assertEqual(final_environment["KHIOPS_TMP_DIR"], "/isolated/tmp")
        self.assertEqual(final_environment["HOME"], "/isolated/home")

    def test_command_line_options_include_progression_file(self):
        """Test batch command options enable Khiops progression output."""
        command_line_options = CommandLineOptions()

        self.assertEqual(
            command_line_options.build_command_line_options("scenario._kh"),
            ["-b", "-i", "scenario._kh", "-p", "/dev/stdout"],
        )

    def test_windows_khiops_11_0_2_uses_blocking_subprocess(self):
        """Test Windows Khiops 11.0.2 does not track progression asynchronously."""
        runner = object.__new__(KhiopsLocalRunner)
        runner._environment = {}
        runner._mpi_command_args = []
        runner._khiops_version = KhiopsVersion("11.0.2")
        runner._progress_events = None

        progression_output = (
            "2026-10-30 16:52:56     progression_start\n"
            "2026-10-30 16:52:56     Completed task  15\n"
            "2026-10-30 16:52:56     progression_stop\n"
        )
        mock_popen = MagicMock()
        mocked_process = mock_popen.return_value.__enter__.return_value
        mocked_process.communicate.return_value = (progression_output, "")
        mocked_process.returncode = 0

        with patch.object(runner_module.platform, "system", return_value="Windows"):
            with patch.object(
                runner_module,
                "_build_khiops_process_environment",
                return_value={},
            ):
                with patch.object(
                    KhiopsLocalRunner, "_tool_path", return_value="khiops"
                ):
                    with patch.object(
                        runner_module.subprocess, "Popen", mock_popen
                    ):
                        return_code, stdout, stderr = runner._run(
                            "khiops",
                            "scenario._kh",
                            CommandLineOptions(),
                            False,
                        )

        self.assertEqual(return_code, 0)
        self.assertEqual(stdout, progression_output)
        self.assertEqual(stderr, "")
        self.assertEqual(runner._progress_events, [])
        mocked_process.communicate.assert_called_once_with()
        mocked_process.wait.assert_not_called()
        self.assertEqual(
            mock_popen.call_args.args[0],
            ["khiops", "-b", "-i", "scenario._kh"],
        )

    def test_khiops_and_khiops_coclustering_are_run_with_mpi(self):
        """Test that MODL and MODL_Coclustering are run with MPI"""

        # Get current runner
        runner = kh.get_runner()
        # no need to mock return call to khiops_version task as runner khiops_version is preset with static compatible version
        runner._khiops_version = get_compatible_khiops_version()

        # Get path to the Iris dataset
        iris_data_dir = fs.get_child_path(runner.samples_dir, "Iris")

        # Create the subprocess.Popen mock
        # Mock run_khiops_in_subprocess to return a successful subprocess wait result
        # with empty stdout and stderr (not using communicate() to avoid blocking for
        # progress tracking)
        # Windows with Khiops <= 11.0.2 uses communicate() as a compatibility fallback.
        mock_popen = MagicMock()
        mocked_process = mock_popen.return_value.__enter__.return_value
        # mock khiops.check_database() return code (O) and return stdout/stderr values (empty string)
        mocked_process.communicate.return_value = ("", "")
        mocked_process.stdout = io.StringIO()
        mocked_process.stderr = io.StringIO()
        mocked_process.returncode = 0
        mocked_process.wait.return_value = 0
        windows_without_progress = (
            platform.system() == "Windows"
            and runner.khiops_version <= KhiopsVersion("11.0.2")
        )
        mock_popen.return_value.__enter__.return_value.returncode = 0

        # Run Khiops through an API function, using the mocked Popen, to capture
        # its arguments
        with patch("subprocess.Popen", mock_popen):
            kh.check_database(
                fs.get_child_path(iris_data_dir, "Iris.kdic"),
                "Iris",
                fs.get_child_path(iris_data_dir, "Iris.txt"),
            )

        self.assertEqual(runner._progress_events, [])
        if windows_without_progress:
            mocked_process.communicate.assert_called_once_with()
            mocked_process.wait.assert_not_called()
        else:
            mocked_process.communicate.assert_not_called()
            mocked_process.wait.assert_called_once_with()

        # Check that the mocked Popen call arguments list starts with the MPI
        # arguments, followed by the Khiops command
        expected_command_args = runner.mpi_command_args + [runner.khiops_path]
        self.assertTrue(len(mock_popen.call_args.args) > 0)
        self.assertTrue(len(mock_popen.call_args.args[0]) > len(expected_command_args))
        self.assertEqual(
            mock_popen.call_args.args[0][: len(expected_command_args)],
            expected_command_args,
        )

        # Run Khiops Coclustering through an API function, using the mocked Popen
        # to capture its arguments
        # Nest context managers for Python 3.8 compatibility
        mocked_process.communicate.reset_mock()
        # mock khiops.train_coclustering() return code (O) and return stdout/stderr values (empty string) - same as check_database() above
        mocked_process.wait.reset_mock()
        with patch("subprocess.Popen", mock_popen):
            with tempfile.TemporaryDirectory() as temp_dir:
                kh.train_coclustering(
                    fs.get_child_path(iris_data_dir, "Iris.kdic"),
                    "Iris",
                    fs.get_child_path(iris_data_dir, "Iris.txt"),
                    ["SepalLength", "PetalLength"],
                    fs.get_child_path(temp_dir, "IrisCoclusteringResults.khcj"),
                )

        self.assertEqual(runner._progress_events, [])
        if windows_without_progress:
            mocked_process.communicate.assert_called_once_with()
            mocked_process.wait.assert_not_called()
        else:
            mocked_process.communicate.assert_not_called()
            mocked_process.wait.assert_called_once_with()

        # Check that the mocked Popen call arguments list starts with the MPI
        # arguments, followed by the Khiops Coclustering command
        expected_command_args = runner.mpi_command_args + [
            runner.khiops_coclustering_path
        ]
        self.assertTrue(len(mock_popen.call_args.args) > 0)
        self.assertTrue(len(mock_popen.call_args.args[0]) > len(expected_command_args))
        self.assertEqual(
            mock_popen.call_args.args[0][: len(expected_command_args)],
            expected_command_args,
        )


class KhiopsMultitableFitTests(unittest.TestCase):
    """Test if Khiops estimator can be fitted on multi-table data"""

    def setUp(self):
        KhiopsTestHelper.skip_expensive_test(self)

    def test_estimator_multiple_create_and_fit_does_not_raise_exception(self):
        """Test if estimator can be fitted from dataframes several times"""
        # Set-up a dataframe-based dataset
        (
            root_table_data,
            secondary_table_data,
        ) = KhiopsTestHelper.get_two_table_data(
            "SpliceJunction", "SpliceJunction", "SpliceJunctionDNA"
        )
        (splice_junction_df, y), _ = KhiopsTestHelper.prepare_data(
            root_table_data, "Class"
        )
        (splice_junction_dna_df, _), _ = KhiopsTestHelper.prepare_data(
            secondary_table_data, "SampleId", primary_table=splice_junction_df
        )
        dataset = {
            "main_table": (splice_junction_df, ["SampleId"]),
            "additional_data_tables": {
                "SpliceJunctionDNA": (
                    splice_junction_dna_df,
                    ["SampleId"],
                ),
            },
        }

        # Train classifier
        output_dir = os.path.join("resources", "tmp", "test_multitable_fit_predict")
        khiops_classifier = KhiopsClassifier(output_dir=output_dir)
        try:
            for _ in range(2):
                khiops_classifier.fit(X=dataset, y=y)
        # Remove data files created during the test
        finally:
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)


class DockerKhiopsEdgeCases(unittest.TestCase):
    """Test for KhiopsDocker runner edge cases"""

    def test_shared_dir_edge_cases(self):
        """Test that the existence check for shared_dir is done only for local paths"""
        with self.assertRaises(KhiopsEnvironmentError) as ctx:
            KhiopsDockerRunner("localhost://", "NONEXISTENT/DIRECTORY")
        self.assertRegex(str(ctx.exception), "^'shared_dir' does not exist.")
