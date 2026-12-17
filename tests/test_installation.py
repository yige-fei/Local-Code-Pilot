import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from server import agent_bridge
from tools import repository_search


class InstallationTests(unittest.TestCase):
    def load(self, parent):
        with patch.dict(os.environ, {"LCP_TOOLBOX_ROOT": str(parent), "UNRELATED": "ignored"}):
            return runpy.run_path(agent_bridge.__file__)

    def test_source_is_current_checkout(self):
        self.assertEqual(repository_search.REPOSITORIES, {"localcodepilot": Path(__file__).resolve().parents[1]})

    def test_custom_parent_and_fixed_command(self):
        parent = Path("/owner/Tool Box")
        config = self.load(parent)
        lab = parent / "langchain-harness-lab"
        args = config["supervisor_command"]("--workspace /", 3, 4)
        self.assertEqual(args[:3], [str(lab / ".venv/bin/python"), "-I", str(lab / "supervisor_5b.py")])
        self.assertEqual(args[-2:], ["--", "--workspace /"])
        self.assertEqual(config["WORKSPACE_LABEL"], str(parent / "sam-toolkit-mcp/examples"))
        self.assertEqual(set(config["ENV"]), {"PATH", "HOME", "LANG"})

    def test_invalid_parent_disables_only_agent(self):
        for value in ("", "relative", "/", '/bad"quote', "/bad\npath"):
            self.assertIn("Invalid", self.load(value)["installation_problem"]())

    def test_missing_symlink_and_wrong_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            config = self.load(parent)
            check = config["installation_problem"]
            self.assertIn("not installed", check())
            python = config["LAB_PYTHON"]
            python.parent.mkdir(parents=True)
            python.touch()
            config["SUPERVISOR"].touch()
            self.assertIn("python.org", check())
            check.__globals__["FRAMEWORK_PYTHON"] = python
            python.chmod(0o700)
            with patch.dict(check.__globals__, harness_problem=lambda: None):
                self.assertIsNone(check())
            (parent / "alias").symlink_to(parent)
            self.assertIn("symlink", self.load(parent / "alias")["installation_problem"]())
