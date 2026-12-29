"""Unit tests for GitHub Actions and Dockerfile GPU-check template generators."""

from __future__ import annotations

import unittest

from gpuvet.ci_templates import SUPPORTED_TEMPLATES, render_ci_template


class TestCITemplates(unittest.TestCase):
    def test_renders_github_actions_and_dockerfile_templates(self) -> None:
        gha = render_ci_template("github-actions", python_version="3.11", runner="ubuntu-latest")
        self.assertIn("upload-sarif@v3", gha)
        self.assertIn('python-version: "3.11"', gha)
        self.assertIn("runs-on: ubuntu-latest", gha)

        docker = render_ci_template("dockerfile", base_image="nvidia/cuda:12.8.0-base-ubuntu24.04")
        self.assertIn("FROM nvidia/cuda:12.8.0-base-ubuntu24.04", docker)
        self.assertIn("HEALTHCHECK", docker)

    def test_rejects_unknown_template_kind(self) -> None:
        self.assertEqual(SUPPORTED_TEMPLATES, ("github-actions", "dockerfile"))
        with self.assertRaises(ValueError):
            render_ci_template("jenkins")


if __name__ == "__main__":
    unittest.main()
