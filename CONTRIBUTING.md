# Contributing to Yodia Smart Router

YSR is the Apache-2.0 engine half of the Yodia license split (the desktop app
is AGPL-3.0-or-later and lives in its own repo). Contributions to this repo
are licensed under Apache-2.0 — see [LICENSE](./LICENSE).

Read [`AGENTS.md`](./AGENTS.md) before changing engine behavior. It is the
binding contract here (model-agnostic routing, ExactPath, the engine CDN
channel, thinking/streaming semantics), and changes that violate it will be
closed.

## Ways to contribute

- **Bug reports and feature requests** — open an issue with your OS, GPU and
  VRAM, the YSR version, and (for engine problems) the relevant slice of the
  `~/.yodia-smart-router` logs.
- **Security issues** — follow [SECURITY.md](./SECURITY.md), not public issues.
- **Performance work** — this repo measures instead of guessing: bring
  `engine roofline` / `npm run test:engine` / `scripts/profile-decode.sh`
  numbers and your host specs. See [docs/RESEARCH.md](./docs/RESEARCH.md) for
  how results are recorded here.

## Development

The router is TypeScript on npm (`package-lock.json`); the ExactPath engine
builds with CMake.

```bash
npm ci
npm run build          # tsc → dist/
npm run test           # node --test over the built tests
npm run dev:serve      # tsx, live router
npm run dev:mcp        # tsx, MCP server
npm run engine:build   # cmake → engine/build (ExactPath)
npm run test:engine    # engine self-test
```

After TypeScript edits run `npm run build`: Yodia copies `dist/` when it
ensures the sidecar, so source-only changes do not refresh the managed AppData
copy. Keep commits source-only — build output (`dist/`, `engine/build/`) is
not part of the tree.

## Pull requests

- One behavior change per PR; explain the problem and why the fix works.
- Use conventional titles — the history reads `fix(ysr): …`, `docs: …`,
  `feat: …`.
- Behavior changes need tests (`router/src/*.test.ts`, executed by
  `npm run test`).
- Engine or routing changes: state the host (GPU, VRAM, quant) and paste the
  self-test / roofline numbers you saw.
- Keep the CLI scriptable — the router is a service other software consumes.

## License

By submitting a contribution you agree that it is provided under the terms in
[LICENSE](./LICENSE) (Apache-2.0), with attribution notices retained as
described in [NOTICE.md](./NOTICE.md).
