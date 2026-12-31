# ExactPath baseline: ggml-org/llama.cpp

```bash
../../scripts/fetch-llama-cpp.sh
../../scripts/build-ye-llama.sh
```

Patches live in `../patches/` (applied in-tree after fetch). Do not vendor the
full llama.cpp tree in git — clone on demand; build artifacts go to
`../build-ye-llama/` (gitignored).
