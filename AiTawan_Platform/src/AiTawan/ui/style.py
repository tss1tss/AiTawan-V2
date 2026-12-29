"""Shared widget styles of the UI (no Engine imports - AGENTS.md rule 2)."""

from __future__ import annotations

from AiTawan.ui.icon_registry import icon_registry

ACCENT = "#00BCD4"


def checkbox_qss() -> str:
    """Check boxes that are clearly clickable on light and dark backgrounds:
    a white box with a strong border, cyan with a dark check mark when ticked."""
    check = icon_registry.find_ui_icon_path("check")
    image = f'image: url("{check.as_posix()}");' if check is not None else ""
    return f"""
        QCheckBox {{ spacing: 8px; font-weight: 600; }}
        QCheckBox::indicator {{
            width: 18px; height: 18px; border: 2px solid #607D8B; border-radius: 4px; background: #FFFFFF;
        }}
        QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
        QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; {image} }}
        QCheckBox::indicator:disabled {{ background: #CFD8DC; border-color: #90A4AE; }}
    """


def on_off_checkbox(cb) -> None:
    """Show "On" / "Off" next to the box so its state is readable at a glance."""
    def _text(state: bool) -> None:
        cb.setText("On" if state else "Off")

    _text(cb.isChecked())
    cb.toggled.connect(_text)


__all__ = ["checkbox_qss", "on_off_checkbox"]
