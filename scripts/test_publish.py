"""Exercise release controls without contacting crates.io or starting Cargo."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import subprocess
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import publish


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        packages = [
            {"name": name, "version": "0.1.0", "publish": None}
            for name in ("gemmstone-core", "gemmstone")
        ]
        metadata = json.dumps({"packages": packages})
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("publish.subprocess.check_output", return_value=metadata))
        self.run_command = stack.enter_context(patch("publish.subprocess.run"))
        self.index = stack.enter_context(patch("publish.urlopen"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.errors = stack.enter_context(redirect_stderr(io.StringIO()))

    def test_default_checks_then_dry_runs_the_workspace(self):
        self.assertEqual(publish.main([]), 0)
        commands = [call.args[0] for call in self.run_command.call_args_list]
        self.assertIn(["cargo", "test", "--workspace", "--all-features"], commands[:-1])
        self.assertTrue(all(call.kwargs["check"] for call in self.run_command.call_args_list))
        self.assertEqual([cmd for cmd in commands if cmd[1] == "publish"], [commands[-1]])
        self.assertEqual(commands[-1], [
            "cargo", "publish", "--workspace", "--registry", "crates-io",
            "--all-features", "--dry-run", "--allow-dirty",
        ])

    def test_failed_checks_stop_publication(self):
        self.run_command.side_effect = subprocess.CalledProcessError(1, "cargo fmt")
        self.assertEqual(publish.main(["--publish"]), 1)
        self.run_command.assert_called_once_with(
            ["cargo", "fmt", "--all", "--check"], cwd=publish.ROOT, check=True
        )

    def test_interrupted_upload_suggests_resuming(self):
        with patch("publish.check_workspace"):
            self.run_command.side_effect = subprocess.CalledProcessError(101, "cargo publish")
            self.assertEqual(publish.main(["--publish"]), 101)
        self.assertIn("--resume --publish", self.errors.getvalue())
        self.run_command.assert_called_once()

    def test_resume_skips_only_exact_versions(self):
        self.index.side_effect = [
            io.BytesIO(b'{"vers":"0.1.0","yanked":false}'),
            io.BytesIO(b'{"vers":"0.0.1","yanked":false}'),
        ]
        self.assertEqual(publish.main(["--publish", "--resume"]), 0)
        self.assertEqual(self.index.call_args_list[0].args[0].full_url,
                         "https://index.crates.io/ge/mm/gemmstone-core")
        command = self.run_command.call_args.args[0]
        self.assertEqual(command[-2:], ["--exclude", "gemmstone-core"])
        self.assertNotIn("--dry-run", command)
        self.assertNotIn("--allow-dirty", command)

    def test_resume_alone_only_previews(self):
        self.index.side_effect = [
            io.BytesIO(b'{"vers":"0.1.0","yanked":false}'),
            HTTPError("url", 404, "Not Found", {}, None),
        ]
        self.assertEqual(publish.main(["--resume"]), 0)
        command = self.run_command.call_args.args[0]
        self.assertIn("--dry-run", command)
        self.assertEqual(command[-2:], ["--exclude", "gemmstone-core"])

    def test_finished_release_is_a_no_op(self):
        self.index.side_effect = [io.BytesIO(b'{"vers":"0.1.0","yanked":false}') for _ in range(2)]
        self.assertEqual(publish.main(["--resume", "--publish"]), 0)
        self.run_command.assert_not_called()

    def test_resume_rejects_yanked_versions(self):
        self.index.return_value = io.BytesIO(b'{"vers":"0.1.0","yanked":true}')
        self.assertEqual(publish.main(["--resume", "--publish"]), 1)
        self.assertIn("yanked", self.errors.getvalue())
        self.run_command.assert_not_called()

    def test_index_failure_stops_publication(self):
        self.index.side_effect = HTTPError("url", 429, "Too Many Requests", {}, None)
        self.assertEqual(publish.main(["--resume", "--publish"]), 1)
        self.run_command.assert_not_called()
