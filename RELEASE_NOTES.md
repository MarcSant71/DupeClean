Standalone portable release for Windows x64 featuring NVIDIA RTX GPU acceleration and universal CPU fallback.

> **Which file do I download?** **`…-windows-lite.zip`** (~144 MB, recommended): it downloads the AI components your PC needs on first start. **`…-windows-full.7z`** (~1.55 GB): everything included, for PCs without internet. The other files (`…-update-only.zip`, `update.json`) are used by DupeClean's updater.

### What's New in v2.2.3
- **Reference folders now show only matches with the reference.** When at least one folder is marked as Reference, results list only groups that contain a file from a Reference folder. Duplicates found only among the other folders are no longer mixed in; to find those, scan again without a Reference folder.
- **Faster scans with a Reference folder.** Duplicate Files no longer reads files whose size or first bytes match nothing in the Reference folder, and Similar Images and Similar Videos compare each file only with the Reference files instead of with every other file. Results are the same, with less disk reading and faster grouping.

---

📜 **Full version history:** [CHANGELOG.md](https://github.com/MarcSant71/DupeClean/blob/main/CHANGELOG.md)
