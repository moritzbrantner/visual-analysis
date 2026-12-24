# Agent instructions

<!-- verification-harness:start -->
## Verification harness
Run the installed `moenarch-verification-harness` skill's `audit` command before changing verification surfaces.
Early selection is advisory; `full` remains the handoff gate. See `.harness/README.md`.
<!-- verification-harness:end -->

The `.harness/` profile is a draft. Activating it needs an explicit maintainer decision.

## Layout

- `crates/{image,video,vision}/<family>` holds the code. `lib.rs` declares modules and re-exports the public API; new code goes into the module that owns the subject. `surface.rs` is the operation interface of the package.
- `<family>-cli`, `<family>-server`, `crates/bindings/<family>-wasm` and `packages/` are thin shells over that surface. Keep behaviour out of them.
- `site/` is the GitHub Pages workbench.

## Boundaries

Read `CONTEXT.md` and `docs/OWNERSHIP.md` before changing package boundaries, and `docs/SOURCE_DEVELOPMENT.md` before touching dependencies on other repositories.

- The package set is fixed by the ownership inventory: 27 families plus two posture libraries. No ComfyUI or spatial packages.
- Manifests use registry coordinates only: no sibling paths, no Git dependencies, no rust-packages test support. Source mode replaces only the declared `moenarch-foundation` packages, through ignored Cargo configuration.
- Scene algorithms belong to `scenedetect-core`; `video-analysis-detectors::canonical` is the adapter. `text-core` is used for data contracts only. Other cross-domain behaviour belongs in an adapter or in the consuming application.
- The apps use `@moritzbrantner/analysis-workbench` from `platform-packages`, pinned once in the `catalog` of the root `package.json`. Change the workbench there, not here.
- A task that needs more than this repository plus two upstream ones is a boundary problem, unless broader scope was assigned.
- Never publish, tag, bump versions or remove rust-packages source without separate exact authorization. Do not start a release to unblock feature work.
- No private-repository tokens or authenticated Git fallback in hosted CI.
- A file extracted from rust-packages that you change for the first time must be added to `docs/repository-split/post-extraction-adaptations.json`; the structural check names it.

## Verification

```bash
bash scripts/bootstrap-source-deps.sh                                  # once: pinned sources, source mode
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets -- -D warnings
python3 scripts/check_visual_extraction.py --check                     # structure and registry coordinates
bun run boundary:check                                                 # capability boundary
```

- Changes to video crates or `site/`: also `bash scripts/check-audit-regressions.sh` (needs FFmpeg) and `python tests/browser/vision_races.py`. `docs/AUDIT_REGRESSION_FENCES.md` explains the fences.
- The default build skips code behind `onnx`, `local-onnx`, `ocr` and `ffmpeg-tests`. Test a changed crate with `--all-features`.
- Keep model downloads out of deterministic tests; native model tests are `#[ignore]`d and opt-in.
- Allocation, lifetime, output and work-count assertions block. Wall-clock benchmark results are evidence only.
- `bun run structural:prepare` skips the registry query. It is for iteration, not a gate.
