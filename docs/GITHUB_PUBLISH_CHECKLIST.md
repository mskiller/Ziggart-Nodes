# GitHub Publish Checklist — `v1.11.1`

Follow these steps from the `Ziggart-Nodes` repository root before pushing and creating the `v1.11.1` GitHub release.

## 1. Run Unit Tests

```bash
pytest
```

Verify all tests pass cleanly without live ComfyUI or network side effects.

## 2. Verify Clean Working Tree & Gitignored Directories

Check that user data and downloaded binaries (`wildcards/`, `bin/`, `.cache/`) remain untracked/ignored:

```bash
git status
```

Confirm none of `wildcards/` (except `.gitkeep`), `bin/`, or `.cache/` appear as untracked/staged files.

## 3. Stage, Commit, and Tag `v1.11.1`

```bash
git add -A
git status
git commit -m "Release v1.11.1: hardening, cross-manager VRAM eviction, 3D/Avatar/Mocap fixes & docs"
git tag -a v1.11.1 -m "Ziggart Nodes v1.11.1"
```

## 4. Push Branch & Tag to GitHub

```bash
git push origin main --tags
```

## 5. Create GitHub Release

```bash
gh release create v1.11.1 --title "Ziggart Nodes v1.11.1" --notes-file docs/RELEASE_NOTES_v1.11.1.md
```
