"""Import a classification dataset laid out as one folder per class::

    src/ok/*.jpg
    src/ng/scratch_01.png      (sub-folders inside a class folder are allowed)
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from aitawan_dataset.format import IMAGE_EXTENSIONS, Project
from aitawan_dataset.importers.common import ImportError_, ImportResult, ImportSession


def import_folders(project: Project, src: Path, *, overwrite: bool = False, prefix: str = "",
                   dataset_name: str | None = None) -> ImportResult:
    src = Path(src).resolve()
    if not src.is_dir():
        raise ImportError_(f"source folder not found: {src}")
    class_dirs = sorted(d for d in src.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not class_dirs:
        raise ImportError_(f"no class folders found in {src}")

    session = ImportSession(project, name=dataset_name, overwrite=overwrite, prefix=prefix)
    session.add_task("classify")
    total = 0
    for cdir in class_dirs:
        images = sorted(p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            session.result.note("class folder without images ignored", cdir.name)
            continue
        cls_name = session.ensure_image_class(cdir.name)
        for image in images:
            rel = str(PurePosixPath(cdir.name) / image.relative_to(cdir).as_posix())
            session.add(image, rel, classification=[cls_name])
            total += 1
    if total == 0:
        raise ImportError_(f"no images found in the class folders of {src}")
    return session.finish()
