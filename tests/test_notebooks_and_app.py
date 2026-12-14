import ast
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_STRINGS = (
    "openai/clip",
    "CLIPTextModel",
    "CLIPTokenizer",
    "CompVis/stable-diffusion-v1-4",
)


def test_notebooks_valid_nbformat_and_zero_openai():
    nb_paths = [
        REPO_ROOT / "notebooks" / "01_prepare_cache.ipynb",
        REPO_ROOT / "notebooks" / "02_train_and_ablate.ipynb",
        REPO_ROOT / "notebooks" / "03_evaluate_and_demo.ipynb",
    ]
    for path in nb_paths:
        assert path.exists(), f"Missing notebook: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4
        assert len(data.get("cells", [])) >= 3
        text = path.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN_STRINGS:
            assert forbidden not in text, f"Forbidden token {forbidden!r} found in {path}"


def test_app_py_ast_and_src_imports():
    app_path = REPO_ROOT / "app.py"
    assert app_path.exists()
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    for required in ("src.dit", "src.sampler", "src.vae", "src.encoders"):
        assert required in imports, f"app.py missing import from {required}"


def test_zero_openai_references_across_codebase():
    scan_paths = (
        list((REPO_ROOT / "src").glob("*.py"))
        + list((REPO_ROOT / "configs").glob("*.yaml"))
        + [REPO_ROOT / "app.py"]
    )
    for path in scan_paths:
        text = path.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN_STRINGS:
            assert forbidden not in text, f"Forbidden token {forbidden!r} found in {path}"


def test_hf_space_bundle_and_zerogpu_examples():
    app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "spaces.GPU" in app_src
    assert "_ensure_runtime_device" in app_src
    assert "HF_MODEL_REPO" in app_src
    assert "GENERATE_EXAMPLES" in app_src
    assert "MORPH_EXAMPLES" in app_src
    assert "run_on_click=True" in app_src

    hf_dir = REPO_ROOT / "hf_space"
    assert (hf_dir / "README.md").exists()
    assert (hf_dir / "MODEL_CARD.md").exists()
    assert "spaces" in (hf_dir / "requirements.txt").read_text(encoding="utf-8")
    assert "ffmpeg" in (hf_dir / "packages.txt").read_text(encoding="utf-8")

    pub_src = (REPO_ROOT / "scripts" / "publish_to_hf.py").read_text(encoding="utf-8")
    ast.parse(pub_src)
    for forbidden in FORBIDDEN_STRINGS:
        assert forbidden not in pub_src
