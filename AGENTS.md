# Agent instructions

<!-- verification-harness:start -->
## Verification harness
Run the installed `moenarch-verification-harness` skill's `audit` command before changing verification surfaces.
Early selection is advisory; `full` remains the handoff gate. See `.harness/README.md`.
<!-- verification-harness:end -->

Read `CONTEXT.md`, `docs/PROVENANCE.md`, `docs/OWNERSHIP.md`, `docs/SOURCE_DEVELOPMENT.md`, and the checked inventories before changing package boundaries or cross-repository dependencies.

## Boundaries

- Keep exactly the 27 source families plus the two migrated library-only posture crates classified in the ownership inventory.
- Do not add ComfyUI or spatial packages, spatial reverse dependencies, sibling repository paths, moving Git dependencies, or rust-packages test support to committed package manifests.
- Keep exact registry coordinates in package manifests. Normal source development temporarily replaces only the declared `moenarch-foundation` packages through the managed, ignored Cargo configuration.
- Do not add NLP or scene-detection repositories to the normal source workspace. Existing `text-core` usage is a compatibility/data-contract surface; `scenedetect-core` crosses through explicit detector adapters. New cross-domain behavior belongs in an adapter or consuming application.
- The declared foundation worktree must exist at its exact pinned revision before source activation. `bash scripts/bootstrap-source-deps.sh` fetches the declared pins into the sibling directories when they are absent and refuses a sibling at another revision; an outer coding workspace may provide them instead. Do not add private-repository tokens or authenticated Git fallback to hosted CI.
- Ordinary feature work is source-first. Do not publish crates, bump package versions, create tags, or start a release train merely to unblock development.
- Keep package versions stable during source work when compatibility permits; a dedicated release task owns version bumps, publication, and registry-only verification.
- If a consumer task expands beyond the consumer plus two upstream repositories, treat that as an architecture boundary problem unless broader migration scope was explicitly assigned.
- Treat `scenedetect-core` as the canonical owner of shared scene algorithms; keep `video-analysis-detectors::canonical` as the integration seam rather than copying scene algorithms into visual core.
- The app packages use the shared workbench `@moritzbrantner/analysis-workbench` from `platform-packages`, pinned once in the `catalog` of the root `package.json`. Change the workbench there, not here.
- Never publish, tag, release, remove monolith source, or merge the bootstrap without a separate exact authorization.
- Registry-only dependency verification is release evidence; it is not required before exact source-mode implementation evidence is useful.

## Verification

Run the tests, lints and builds that cover the change, and preserve the
structural ownership checks.

For the video audit scope, run `bash scripts/check-audit-regressions.sh` after
activating the declared Foundation source graph. Browser request-isolation tests
run with `python tests/browser/vision_races.py` (Playwright 1.57.0 and Chromium).
Keep model downloads out of deterministic tests; native ONNX/model acceptance
remains a separate opt-in gate. Wall-clock benchmark comparisons are evidence,
not a portable pass/fail threshold. Allocation, lifetime, output, and work-count
assertions are blocking regression fences. The draft Harness is not promoted by
this maintenance policy.

## Structural checks

```bash
python3 scripts/check_visual_extraction.py --check  # authoritative structural and registry-coordinate audit
```

`bun run structural:prepare` checks the static inventory without querying the
registry. Use it for focused iteration; it is not an authoritative gate.

The `.harness/` profile is draft and non-authoritative. Activating it requires
an explicit maintainer decision.
