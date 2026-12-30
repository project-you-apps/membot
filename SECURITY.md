# Security policy

## Reporting a vulnerability

Please report security problems privately, not in a public issue.

- **Email:** andy@project-you.app
- **Or:** GitHub's private vulnerability reporting for this repository
  (the **Security** tab, then **Report a vulnerability**).

Please include the version or commit you checked, what an attacker can do, and the steps or code
lines that show it. You don't need a working exploit.

## What to expect

- We aim to acknowledge a report within **3 to 5 business days**.
- We will tell you whether we can reproduce it, and keep you informed while we fix it.
- We are happy to work to your disclosure timeline. When a fix is released we publish a GitHub
  Security Advisory and, where it applies, request a CVE, and we credit you in the advisory and the
  changelog the way you ask (or not at all, if you prefer).

## Supported versions

Fixes go into the latest release on `main`. Releases are tagged (`v0.9.0` onward; see
[CHANGELOG.md](CHANGELOG.md)), and a running server reports its version in `get_status` and
`/v1/version`. Membot is small and moves quickly, so please check the current `main` before
reporting; older copies are not patched separately.

## Before you deploy

[SECURITY-DEFAULTS.md](SECURITY-DEFAULTS.md) explains Membot's defaults (loopback only, read-only,
paths limited to the cartridge directories) and what each setting you change exposes. Read it
before putting a Membot server anywhere other people can reach.

## Thanks

- Dmitry Sergeev (https://github.com/SergeevDmitry), found with mcp-scanner
  (https://github.com/devlab-group/mcp-scanner): read-only mode did not block every tool that
  writes, and path arguments were not limited to the cartridge directories (fixed 2026-12-29);
  and, reading that fix, that `POST /v1/notes` bypassed it over HTTP (fixed in 0.9.0).
