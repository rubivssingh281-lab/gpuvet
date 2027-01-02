"""Unit tests for bash, zsh, PowerShell, and fish completion generators."""

from __future__ import annotations

import unittest

from gpuvet.completions import DEFAULT_SUBCOMMANDS, generate_completion


class TestCompletions(unittest.TestCase):
    def test_generates_all_supported_shells(self) -> None:
        bash = generate_completion("bash")
        self.assertIn("complete -F _gpuvet_completions gpuvet", bash)
        self.assertIn("doctor", bash)

        zsh = generate_completion("zsh")
        self.assertIn("#compdef gpuvet", zsh)
        self.assertIn('"install-cmd"', zsh)

        ps = generate_completion("powershell")
        self.assertIn("Register-ArgumentCompleter", ps)
        self.assertIn("'explain'", ps)

        fish = generate_completion("fish")
        self.assertIn("complete -c gpuvet -f", fish)
        self.assertIn("gguf-offload", fish)

    def test_custom_subcommands_and_invalid_shell(self) -> None:
        custom = generate_completion("bash", subcommands=("doctor", "score"))
        self.assertIn('compgen -W "doctor score"', custom)
        self.assertGreater(len(DEFAULT_SUBCOMMANDS), 20)
        with self.assertRaises(ValueError):
            generate_completion("tcsh")


if __name__ == "__main__":
    unittest.main()
