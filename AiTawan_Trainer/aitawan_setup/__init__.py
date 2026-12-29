"""aitawan_setup: install-time and support tools for the AiTawan Trainer.

Pure standard library (runs inside the embedded runtime right after extraction, and also without
PyTorch). PyTorch is imported lazily only by the GPU checks of ``doctor``.
"""

__version__ = "1.0.1.0"
