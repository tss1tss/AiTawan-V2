"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def _no_engine_polling_in_ui_tests():
    """MainWindow polls the Engine for the node list after start-up; tests have no Engine."""
    try:
        from AiTawan.ui.main_window import MainWindow
    except Exception:  # PySide6 missing: non-UI test run
        yield
        return
    old = MainWindow.AUTO_SYNC_LIBRARY
    MainWindow.AUTO_SYNC_LIBRARY = False
    yield
    MainWindow.AUTO_SYNC_LIBRARY = old
