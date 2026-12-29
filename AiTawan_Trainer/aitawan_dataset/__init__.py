"""aitawan-dataset: dataset format, validation, import/export and train/val/test split.

Pure Python + numpy + Pillow + pydantic. No GPU, no PyTorch, no AiTawan platform imports.
"""

from aitawan_dataset.format import (
    FORMAT_ID,
    Annotation,
    DatasetInfo,
    ObjectAnn,
    Project,
)

__version__ = "1.0.1.0"

__all__ = ["FORMAT_ID", "Annotation", "DatasetInfo", "ObjectAnn", "Project", "__version__"]
