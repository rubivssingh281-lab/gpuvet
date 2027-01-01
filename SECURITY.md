# Security Policy

## Security Design Principles

- **Local-First & Zero Telemetry:** `gpuvet` never phones home or uploads hardware/environment data.
- **Localhost-Only UI:** `gpuvet ui` binds strictly to `127.0.0.1` by default and requires explicit user checkbox/button confirmation for any mutating action.
- **Redacted Support Bundles:** `gpuvet bundle` automatically masks local usernames and home directory paths before writing ZIP archives.
- **Read-Only Audits:** Diagnostic commands (`doctor`, `cache-audit`, `hardware`, `envs`, `power`) never mutate OS registry keys, global `PATH`, or installed packages.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, command injection, path traversal in bundle/UI endpoints, or unintended credential exposure), please report it privately via GitHub Security Advisories or email `rubivssingh281@gmail.com` instead of opening a public issue. We aim to acknowledge reports within 48 hours.
