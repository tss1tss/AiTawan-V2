"""aitawan_trainer: training engine for the AiTawan Trainer (docs/engine-gui-design.md).

Layers:
    protocol  config, run folder, events, fingerprint   - no torch (GUI imports this)
    engine    sampler, schedule, early stop, checkpoints, TrainLoop - no torch
    torch_backend / tasks                                 - PyTorch (imported only by the trainer process)
"""

__version__ = "1.0.1.0"

PRODUCT_NAME = "AiTawan Trainer"          # names the user sees (package / folders keep "aitawan")
PLATFORM_NAME = "AiTawan Platform"
COMPANY_NAME = "AiTawan Solution"
