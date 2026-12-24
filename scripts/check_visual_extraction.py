#!/usr/bin/env python3
"""Structural-only verification for the visual-analysis bootstrap."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = "b8b29cf8db0b86ed1b133a18155adf24992f9483"
# moenarch crates use caret X.Y ranges so Cargo can unify one version across
# consumers (owner decision 2026-12-01); Cargo.lock pins the exact build.
EXPECTED_EXTERNAL = {
    "audio-contracts": ("moenarch-audio-contracts", "0.2"),
    "data-inversion-core": ("moenarch-data-inversion-core", "0.2"),
    "math-geometry-2d": ("moenarch-math-geometry-2d", "0.2"),
    "math-linear": ("moenarch-math-linear", "0.2"),
    "media-core": ("moenarch-media-core", "0.2"),
    "model-runtime": ("moenarch-model-runtime", "0.1"),
    "numbers-core": ("moenarch-numbers-core", "0.2"),
    "runtime-core": ("moenarch-runtime-core", "0.2"),
    "runtime-onnx": ("moenarch-runtime-onnx", "0.1"),
    "scenedetect-core": ("scenedetect-core", "=0.1.0"),
    "tensor-data": ("moenarch-tensor-data", "0.2"),
    "text-core": ("moenarch-text-core", "0.1"),
}
# The operation workbench of the 27 apps, built in platform-packages.
WORKBENCH = "@moritzbrantner/analysis-workbench"
WORKBENCH_PIN = re.compile(r"github:moritzbrantner/platform-packages#[0-9a-f]{40}")
REQUIRED_REGISTRY_PACKAGES = (
    ("moenarch-audio-contracts", "0.2.0"),
    ("scenedetect-core", "0.1.0"),
)
FORBIDDEN_DEPENDENCIES = {
    "three-d-processing-core",
    "video-analysis-test-support",
}
# Library-only packages moved in after the bootstrap (rust-packages#179).
MIGRATED_LIBRARY_MANIFESTS = {
    "crates/video/video-analysis-posture/Cargo.toml",
    "crates/video/video-analysis-posture-io/Cargo.toml",
}
FORBIDDEN_PATH_PARTS = {
    "comfyui",
    "three-d",
    "video-analysis-gaussian-splatting",
    "video-analysis-mvs",
    "video-analysis-radiance-fields",
    "video-analysis-radiance-io",
    "video-analysis-radiance-pipeline",
    "video-analysis-reconstruction",
    "video-analysis-sfm",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def dependency_tables(document: dict):
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        yield document.get(section, {})
    for target in document.get("target", {}).values():
        if isinstance(target, dict):
            for section in ("dependencies", "dev-dependencies", "build-dependencies"):
                yield target.get(section, {})


def registry_errors() -> list[str]:
    """Fail closed unless every exact bootstrap prerequisite is registry-visible."""

    errors: list[str] = []
    for package, version in REQUIRED_REGISTRY_PACKAGES:
        request = urllib.request.Request(
            f"https://crates.io/api/v1/crates/{package}/{version}",
            headers={
                "Accept": "application/json",
                "User-Agent": (
                    "visual-analysis-structural-gate/0.1 "
                    "(https://github.com/moritzbrantner/visual-analysis)"
                ),
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                document = json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                errors.append(f"required registry package absent: {package}={version}")
            else:
                errors.append(
                    f"required registry package unverifiable: {package}={version} "
                    f"(HTTP {error.code})"
                )
            continue
        except (OSError, ValueError) as error:
            errors.append(
                f"required registry package unverifiable: {package}={version} "
                f"({type(error).__name__})"
            )
            continue

        crate_version = document.get("version", {})
        if crate_version.get("num") != version:
            errors.append(
                f"required registry package returned wrong version: {package}={version}"
            )
        elif crate_version.get("yanked") is True:
            errors.append(f"required registry package is yanked: {package}={version}")
    return errors


def post_extraction_adaptations(errors: list[str]) -> set[str]:
    path = ROOT / "docs/repository-split/post-extraction-adaptations.json"
    if not path.is_file():
        return set()

    document = load_json(path)
    if document.get("schema_version") != 1:
        errors.append("post-extraction adaptations must use schema version 1")
    if document.get("base_extraction_sha") != SOURCE_SHA:
        errors.append("post-extraction adaptations use the wrong extraction SHA")

    raw_paths = document.get("paths")
    if not isinstance(raw_paths, list) or not all(isinstance(item, str) for item in raw_paths):
        errors.append("post-extraction adaptations paths must be a string list")
        return set()
    paths = set(raw_paths)
    if len(paths) != len(raw_paths):
        errors.append("post-extraction adaptations contain duplicate paths")
    return paths


def validate() -> list[str]:
    errors: list[str] = []
    cargo_manifests = sorted((ROOT / "crates").rglob("Cargo.toml"))
    source_bun_manifests = sorted(
        path
        for path in (ROOT / "packages").glob("*/package.json")
    )
    migrated_manifests = {
        str(path.relative_to(ROOT)) for path in cargo_manifests
    } & MIGRATED_LIBRARY_MANIFESTS
    if migrated_manifests != MIGRATED_LIBRARY_MANIFESTS:
        errors.append(
            "missing migrated library manifests: "
            + ", ".join(sorted(MIGRATED_LIBRARY_MANIFESTS - migrated_manifests))
        )
    if len(cargo_manifests) != 108 + len(MIGRATED_LIBRARY_MANIFESTS):
        errors.append(f"expected 110 Cargo manifests, found {len(cargo_manifests)}")
    if len(source_bun_manifests) != 54:
        errors.append(f"expected 54 source Bun manifests, found {len(source_bun_manifests)}")

    for path in [*cargo_manifests, *source_bun_manifests]:
        relative = path.relative_to(ROOT)
        if any(part in FORBIDDEN_PATH_PARTS for part in relative.parts):
            errors.append(f"excluded ownership path present: {relative}")

    root_manifest = tomllib.loads((ROOT / "Cargo.toml").read_text())
    workspace_dependencies = root_manifest["workspace"]["dependencies"]
    for key, (package, version) in EXPECTED_EXTERNAL.items():
        value = workspace_dependencies.get(key)
        if not isinstance(value, dict):
            errors.append(f"missing external dependency {key}")
            continue
        if value.get("package", key) != package or value.get("version") != version:
            errors.append(f"{key} must resolve as {package} {version}")
        if "path" in value or "git" in value:
            errors.append(f"{key} must be registry-only")

    for manifest in cargo_manifests:
        document = tomllib.loads(manifest.read_text())
        for dependencies in dependency_tables(document):
            for key, value in dependencies.items():
                if key in FORBIDDEN_DEPENDENCIES:
                    errors.append(
                        f"forbidden spatial/test-support edge in {manifest.relative_to(ROOT)}: {key}"
                    )
                if isinstance(value, dict):
                    if "git" in value:
                        errors.append(f"Git dependency in {manifest.relative_to(ROOT)}: {key}")
                    dependency_path = value.get("path")
                    if dependency_path:
                        resolved = (manifest.parent / dependency_path).resolve()
                        try:
                            resolved.relative_to(ROOT.resolve())
                        except ValueError:
                            errors.append(
                                f"cross-repository path dependency in {manifest.relative_to(ROOT)}: {key}"
                            )

    app_manifests = sorted((ROOT / "packages").glob("*-app/package.json"))
    if len(app_manifests) != 27:
        errors.append(f"expected 27 visual apps, found {len(app_manifests)}")
    for manifest in app_manifests:
        document = load_json(manifest)
        dependencies = document.get("dependencies", {})
        if dependencies.get(WORKBENCH) != "catalog:":
            errors.append(f"{manifest.relative_to(ROOT)} does not use the shared {WORKBENCH}")
    pin = load_json(ROOT / "package.json")["workspaces"].get("catalog", {}).get(WORKBENCH, "")
    if not WORKBENCH_PIN.fullmatch(pin):
        errors.append(f"{WORKBENCH} must be pinned to a platform-packages commit, not {pin!r}")
    stale_ui = []
    stale_ui_roots = (ROOT / "crates", ROOT / "docs", ROOT / "packages")
    for search_root in stale_ui_roots:
        for path in search_root.rglob("*"):
            if path.is_file() and path.suffix in {".json", ".md", ".toml", ".ts", ".tsx"}:
                if "@moritzbrantner/video-analysis-ui" in path.read_text(errors="ignore"):
                    stale_ui.append(str(path.relative_to(ROOT)))
    if stale_ui:
        errors.append("rust-packages UI dependency remains: " + ", ".join(stale_ui))

    scene_text = "\n".join(
        path.read_text()
        for source in (
            ROOT / "crates/video/video-analysis-core/src",
            ROOT / "crates/video/video-analysis-detectors/src",
        )
        for path in sorted(source.rglob("*.rs"))
    )
    for declaration in (
        r"struct\s+ContentScorer",
        r"struct\s+AdaptiveDetector\s*\{",
        r"struct\s+ThresholdDetector\s*\{",
        r"struct\s+HistogramDetector\s*\{",
        r"struct\s+HashDetector\s*\{",
    ):
        if re.search(declaration, scene_text):
            errors.append(f"canonical scene implementation copied: {declaration}")
    if "scenedetect_core::" not in scene_text:
        errors.append("canonical scenedetect-core adapter seam is absent")

    ownership = load_json(ROOT / "docs/repository-split/package-ownership.json")
    inventory = ownership.get("inventory", {})
    expected_inventory = {
        "families": 27,
        "cargo_source_packages": 108,
        "bun_source_packages": 54,
        "migrated_library_packages": len(MIGRATED_LIBRARY_MANIFESTS),
    }
    if inventory != expected_inventory:
        errors.append(f"ownership inventory mismatch: {inventory!r}")
    if ownership.get("extraction_sha") != SOURCE_SHA:
        errors.append("ownership inventory does not freeze the actual extraction SHA")

    release = load_json(ROOT / "docs/repository-split/release-plan.json")
    if release.get("publication_authorized") is not False:
        errors.append("bootstrap release inventory must not authorize publication")
    if release.get("package_count") != 108 + len(MIGRATED_LIBRARY_MANIFESTS):
        errors.append("release inventory must enumerate 110 Cargo packages")

    identity = load_json(ROOT / "docs/repository-split/source-byte-identity.json")
    if identity.get("source_commit") != SOURCE_SHA:
        errors.append("byte-identity inventory uses the wrong source SHA")

    post_adapted = post_extraction_adaptations(errors)
    identity_records = {
        record.get("path"): record
        for record in identity.get("files", [])
        if isinstance(record, dict) and isinstance(record.get("path"), str)
    }
    for path in sorted(post_adapted):
        record = identity_records.get(path)
        if record is None:
            errors.append(f"post-extraction adaptation is not in source inventory: {path}")
        elif record.get("status") != "byte-identical":
            errors.append(
                f"post-extraction adaptation must reference a byte-identical bootstrap file: {path}"
            )
        if not (ROOT / path).is_file():
            errors.append(f"post-extraction adaptation is absent: {path}")

    identical = 0
    adapted = 0
    for record in identity.get("files", []):
        path = ROOT / record["path"]
        if not path.is_file():
            errors.append(f"inventoried source file is absent: {record['path']}")
            continue
        if record["status"] == "byte-identical":
            identical += 1
            if record["path"] not in post_adapted:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual != record["source_sha256"]:
                    errors.append(f"byte identity changed: {record['path']}")
        elif record["status"] == "adapted":
            adapted += 1
        else:
            errors.append(f"unknown identity status for {record['path']}")
    if identical != identity.get("byte_identical_count"):
        errors.append("byte-identical count does not match file records")
    if adapted != identity.get("adapted_count"):
        errors.append("adapted count does not match file records")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--preparation-only",
        action="store_true",
        help="run static extraction checks without asserting registry readiness",
    )
    args = parser.parse_args()
    errors = validate()
    if not args.preparation_only:
        errors.extend(registry_errors())
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    if args.preparation_only:
        print(
            "visual extraction preparation checks passed; "
            "authoritative registry gate was not evaluated"
        )
    else:
        print("visual extraction authoritative structural checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
