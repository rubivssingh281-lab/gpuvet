"""Zero-dependency shell completion generators for bash, zsh, and PowerShell."""

from __future__ import annotations

DEFAULT_SUBCOMMANDS: tuple[str, ...] = (
    "doctor",
    "heal",
    "rollback",
    "run",
    "snapshot",
    "diff",
    "precommit",
    "badge",
    "bench",
    "monitor",
    "processes",
    "sanitize",
    "estimate",
    "lock",
    "precision",
    "bundle",
    "hardware",
    "init",
    "baseline",
    "compat",
    "envs",
    "bandwidth",
    "explain",
    "install-cmd",
    "score",
    "power",
    "dist-audit",
    "ci-template",
    "cache-audit",
    "batch-plan",
    "export",
    "kv-cache",
    "metrics",
    "finetune-plan",
    "completion",
    "ui",
)


def generate_completion(shell: str, *, subcommands: tuple[str, ...] | None = None) -> str:
    """Return a shell completion script for ``bash``, ``zsh``, or ``powershell``."""
    cmds = subcommands or DEFAULT_SUBCOMMANDS
    target = shell.strip().lower()
    joined = " ".join(cmds)

    if target == "bash":
        return (
            "_gpuvet_completions() {\n"
            '  local cur="${COMP_WORDS[COMP_CWORD]}"\n'
            '  if [[ "${COMP_CWORD}" -eq 1 ]]; then\n'
            f'    COMPREPLY=( $(compgen -W "{joined}" -- "$cur") )\n'
            "  fi\n"
            "}\n"
            "complete -F _gpuvet_completions gpuvet\n"
        )

    if target == "zsh":
        items = " ".join(f'"{c}"' for c in cmds)
        return (
            "#compdef gpuvet\n"
            "_gpuvet() {\n"
            f"  local -a commands=({items})\n"
            "  if (( CURRENT == 2 )); then\n"
            "    compadd -a commands\n"
            "  fi\n"
            "}\n"
            "compdef _gpuvet gpuvet\n"
        )

    if target == "powershell":
        ps_items = ", ".join(f"'{c}'" for c in cmds)
        return (
            "Register-ArgumentCompleter -Native -CommandName gpuvet -ScriptBlock {\n"
            "  param($wordToComplete, $commandAst, $cursorPosition)\n"
            f"  $cmds = @({ps_items})\n"
            '  $cmds | Where-Object { $_ -like "$wordToComplete*" } | ForEach-Object {\n'
            "    [System.Management.Automation.CompletionResult]::new("
            "$_, $_, 'ParameterValue', $_)\n"
            "  }\n"
            "}\n"
        )

    raise ValueError(f"Unsupported shell: {shell!r}. Expected bash, zsh, or powershell.")
