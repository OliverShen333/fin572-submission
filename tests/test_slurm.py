"""Scheduler completion, receipt visibility and readiness checks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fmbuffer.runner import slurm
from fmbuffer.runner.contracts import Task


class SchedulerReceipts(unittest.TestCase):
    def run_controller(self, visible, state="COMPLETED", child=False):
        task = Task("compute", "compute", "fmbuffer.example", (), (), (), ())
        tasks = {task.name: task}
        if child:
            tasks["consumer"] = task._replace(name="consumer", parents=(task.name,))
        elapsed = [0]

        def sleep(seconds):
            elapsed[0] += seconds

        def submit(batch, *args):
            return "41" if batch == ["compute"] else "42"

        def accounting(ids, command="sacct"):
            return {} if command == "squeue" else {job: state for job in ids}

        with tempfile.TemporaryDirectory() as folder:
            workdir = Path(folder)
            (workdir / "logs").mkdir()
            with patch.object(slurm, "current", side_effect=lambda task, *args: visible(task.name, elapsed[0])), \
                 patch.object(slurm, "submit", side_effect=submit) as submitted, \
                 patch.object(slurm, "accounting", side_effect=accounting), \
                 patch.object(slurm.time, "monotonic", side_effect=lambda: elapsed[0]), \
                 patch.object(slurm.time, "sleep", side_effect=sleep), \
                 patch.object(slurm.subprocess, "run") as cancelled:
                try:
                    slurm.run(tasks, workdir, workdir, lambda name: dict(cpus=1, memory_mib=1, minutes=1),
                              dict(array_running=8, array_width=8, total_cpus=8), 8)
                except RuntimeError:
                    self.assertTrue(cancelled.called)
                    raise
                return elapsed[0], submitted.call_args_list

    def test_completed_task_waits_for_receipt_visibility(self):
        elapsed, _ = self.run_controller(lambda name, seconds: seconds >= 10)
        self.assertEqual(elapsed, 10)

    def test_missing_or_invalid_receipt_has_bounded_wait(self):
        with self.assertRaisesRegex(RuntimeError, "Invalid receipt"):
            self.run_controller(lambda name, seconds: False)

    def test_failed_task_does_not_wait_for_receipt(self):
        with self.assertRaisesRegex(RuntimeError, "FAILED"):
            self.run_controller(lambda name, seconds: False, state="FAILED")

    def test_consumer_waits_for_valid_parent_receipt(self):
        elapsed, submitted = self.run_controller(lambda name, seconds: name == "compute" and seconds >= 10
                                               or name == "consumer" and seconds >= 15, child=True)
        self.assertEqual(elapsed, 15)
        self.assertEqual([call.args[0] for call in submitted], [["compute"], ["consumer"]])

    def test_ready_batch_has_no_scheduler_dependency_on_departed_job(self):
        task = Task("consumer", "compute", "fmbuffer.example", (), (), (), ("compute",))
        with tempfile.TemporaryDirectory() as folder:
            workdir = Path(folder)
            (workdir / "logs").mkdir()
            with patch.object(slurm.subprocess, "check_output", return_value="42\n") as command:
                slurm.submit([task.name], {task.name: task}, {"compute": "41_0"}, (1, 1, 1),
                             workdir, workdir, dict(array_running=8))
            self.assertFalse(any(arg.startswith("--dependency") for arg in command.call_args.args[0]))
