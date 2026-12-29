# AiTawan installers (AiTawan Solution)

Build scripts, installer scripts and build outputs of both programs. The source code is **not** here:

| Folder | Builds | Reads the source from (default) | Change with |
|---|---|---|---|
| `platform\` | AiTawan Platform (`AiTawan-Platform-Setup-<ver>.exe`) | `..\..\AiTawan_Platform` | `set AITAWAN_PLATFORM_SRC=...` |
| `trainer\`  | AiTawan Trainer (installation media + `packs\`) | `..\..\AiTawan_Trainer` | `set AITAWAN_TRAINER_SRC=...` |

```bat
cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\platform
build.bat                 :: dev build (PyInstaller) + tests + smoke test
build.bat release         :: Nuitka + tests + smoke test + signing + installer + SHA256

cd /d E:\dev\AiTawan_V2.0.0.0\AiTawan_Installer\trainer
build_trainer.bat                         :: internal test media
build_trainer.bat release <approval-ref>  :: customer media
```

Outputs are created inside each folder (`build\`, `dist\`, `Output\`) and are not source files.
Tests of the build scripts: `python -m pytest -q tests` in each folder.

Details: `platform\docs\RELEASE.md`, `trainer\docs\distribution.md`. User guides (Thai): `platform\docs\INSTALL_TH.md`,
`trainer\docs\INSTALL_TRAINER_TH.md` (PDF: `python make_docs_pdf.py`).

Branding: product names "AiTawan Platform" / "AiTawan Trainer", publisher "AiTawan Solution", logo `assets\app.ico`
(from `aitawan_icon.png`). Internal names (`C:\AiTawan-Plugins`, `C:\ProgramData\AiTawan`, AppId, mutex) are unchanged so
existing installations upgrade in place.
