from pathlib import Path


def test_streamlit_ui_command_binds_only_to_loopback() -> None:
    from main import streamlit_ui_argv

    assert streamlit_ui_argv() == [
        "streamlit",
        "run",
        "src/ui/app.py",
        "--server.address",
        "127.0.0.1",
    ]


def test_streamlit_app_adds_project_root_before_loading_pages() -> None:
    source = Path("src/ui/app.py").read_text(encoding="utf-8")

    assert "PROJECT_ROOT = Path(__file__).resolve().parents[2]" in source
    assert "sys.path.insert(0, str(PROJECT_ROOT))" in source
