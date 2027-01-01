# Security Policy

## Reporting a Vulnerability

Do **not** report security issues through public Issues or Discussions.

Use [GitHub private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on [`SkyLaTry/yodia-smart-router`](https://github.com/SkyLaTry/yodia-smart-router) (Security tab → “Report a vulnerability”), or email [support@yodia.org](mailto:support@yodia.org).

Please include:

- Affected version or commit
- Component / environment
- Reproduction steps (minimal PoC when possible)
- Impact and any known mitigations

Do **not** include real API keys, tokens, or personal data — use redacted test values.

## Supported versions

- **`main`** and the latest GitHub Release receive security fixes.
- Older tags: best-effort; prefer upgrading.

## Scope

This repository is the **Yodia Smart Router / Engine** (Apache-2.0), not the Yodia desktop.
Desktop security reports belong on [`SkyLaTry/Yodia`](https://github.com/SkyLaTry/Yodia)
(Security tab → “Report a vulnerability”) or email [support@yodia.org](mailto:support@yodia.org).

Default bind is **loopback** `:18765` (OpenAI-compat) with ExactPath on UDS (Linux/macOS) or localhost TCP.
There is **no auth** on the local proxy by default — treat it as a trusted machine service.
Never paste vault keys, `YSR_ONLINE_API_KEY`, or personal tokens into Issues.
