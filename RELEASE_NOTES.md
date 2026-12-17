Standalone portable release for Windows x64 featuring NVIDIA RTX GPU acceleration and universal CPU fallback.

> **Which file do I download?** **`…-windows-lite.zip`** (~144 MB, recommended): it downloads the AI components your PC needs on first start. **`…-windows-full.7z`** (~1.55 GB): everything included, for PCs without internet. The other files (`…-update-only.zip`, `update.json`) are used by DupeClean's updater.

### What's New in v2.2.2
- **Automatic in-app updates even when runtime libraries change.** Future updates that upgrade Python, Qt, or PyTorch can now download and apply themselves directly inside DupeClean while preserving your `data/` folder.
- **Safer `lite` component verification.** On startup, DupeClean now verifies that `lib/torch` matches the bundled component catalog and refreshes mismatched packs automatically instead of failing on old libraries.
- **Clearer manual update guidance.** When an update must be downloaded manually (such as upgrading from v2.2.0 to Python 3.12), the prompt points to the `lite` package and advises extracting into a new folder and copying your `data/` folder into it.

---

📜 **Full version history:** [CHANGELOG.md](https://github.com/MarcSant71/DupeClean/blob/main/CHANGELOG.md)
