from __future__ import annotations

import ast
import importlib
import py_compile
import subprocess
import sys
from pathlib import Path

import pytest

from scry.frozen_study.config import (
    ALL_QWEN35_TAGS,
    BUNDLED_WEIGHT_FILES,
    MODEL_HUB_IDS,
    get_data_cache_dir,
    get_repo_root,
    resolve_model_id,
    resolve_weight_path,
)


def test_canonical_huggingface_hub_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RBW_MODEL_DIR", raising=False)
    for tag, expected in {
        "qwen35_0.8b": "Qwen/Qwen3.5-0.8B",
        "qwen35_2b": "Qwen/Qwen3.5-2B",
        "qwen35_4b": "Qwen/Qwen3.5-4B",
        "qwen35_9b": "Qwen/Qwen3.5-9B",
        "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
        "mistral7b_v03": "mistralai/Mistral-7B-Instruct-v0.3",
        "bge_m3": "BAAI/bge-m3",
    }.items():
        env_key = "RBW_MODEL_" + tag.upper().replace(".", "_").replace("-", "_")
        monkeypatch.delenv(env_key, raising=False)
        assert MODEL_HUB_IDS[tag] == expected
        assert resolve_model_id(tag) == expected


def test_env_var_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    local_dir = tmp_path / "Qwen3.5-4B"
    local_dir.mkdir()
    monkeypatch.setenv("RBW_MODEL_DIR", str(tmp_path))
    assert resolve_model_id("qwen35_4b") == str(local_dir.resolve())

    direct_dir = tmp_path / "custom_qwen"
    direct_dir.mkdir()
    monkeypatch.setenv("RBW_MODEL_QWEN35_4B", str(direct_dir))
    assert resolve_model_id("qwen35_4b") == str(direct_dir.resolve())

    monkeypatch.setenv("RBW_DATA_CACHE", str(tmp_path / "cache"))
    assert get_data_cache_dir("phase2") == (tmp_path / "cache" / "phase2").resolve()


def test_zero_hardcoded_machine_paths() -> None:
    root = get_repo_root()
    scan_targets = [
        *(root / "src").rglob("*.py"),
        *(root / "scripts").rglob("*.py"),
        *(root / "tests").rglob("*.py"),
        *(root / "paper").rglob("*.py"),
        root / "reproduce.py",
    ]
    forbidden_prefix = "/ho" + "me/"
    forbidden_cache = "/cac" + "he/huggingface"
    for p in scan_targets:
        if p.resolve() == Path(__file__).resolve():
            continue
        text = p.read_text(encoding="utf-8")
        assert forbidden_prefix not in text, f"Hardcoded home path found in {p}"
        assert forbidden_cache not in text, f"Hardcoded cache path found in {p}"


def test_zero_hardcoded_paths_or_identity_in_bundled_artifacts() -> None:
    import gzip

    art_dir = get_repo_root() / "artifacts"
    forbidden = (
        "/ho" + "me/",
        "/cac" + "he/huggingface",
        "rep" + "ne",
        "fiu" + "mano",
        "an" + "tof",
    )
    checked = 0
    for p in sorted(art_dir.rglob("*.json.gz")):
        raw = gzip.open(p, "rt", encoding="utf-8").read().lower()
        for tok in forbidden:
            assert tok not in raw, f"Forbidden token found inside decompressed artifact {p}"
        checked += 1
    for p in sorted(art_dir.rglob("*.json")):
        raw = p.read_text(encoding="utf-8").lower()
        for tok in forbidden:
            assert tok not in raw, f"Forbidden token found inside artifact {p}"
        checked += 1
    assert checked >= 50


def test_all_python_files_compile_and_cli_lists_work() -> None:
    root = get_repo_root()
    py_files = (
        list((root / "src").rglob("*.py"))
        + list((root / "scripts").rglob("*.py"))
        + list((root / "paper").rglob("*.py"))
        + [root / "reproduce.py"]
    )
    for p in py_files:
        py_compile.compile(str(p), doraise=True)

    for mod in (
        "scry.frozen_study",
        "scry.frozen_study.config",
        "scry.frozen_study.stats",
        "scry.frozen_study.retrieval",
        "scry.frozen_study.prefill",
    ):
        importlib.import_module(mod)

    for script in ("reproduce.py", "scripts/frozen/run_phase2_suite.py", "scripts/frozen/run_phase3_suite.py"):
        out = subprocess.run(
            [sys.executable, str(root / script), "--list"],
            check=True,
            capture_output=True,
            text=True,
        )
        assert len(out.stdout.strip()) > 20


def test_no_missing_archive_path_in_gzip_open_calls() -> None:
    root = get_repo_root()
    mode_literals = {"r", "rb", "rt", "w", "wb", "wt", "a", "ab", "at", "x", "xb", "xt"}
    for p in (root / "src").rglob("*.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "open"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "gzip"
            ):
                assert len(node.args) >= 1, f"Empty gzip.open() call in {p}:{node.lineno}"
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    assert first.value not in mode_literals, (
                        f"Mode string passed as filename in gzip.open() at {p}:{node.lineno}"
                    )


def test_citation_cff_present_and_well_formed() -> None:
    cff_path = get_repo_root() / "CITATION.cff"
    assert cff_path.is_file(), "Root CITATION.cff file is missing"
    text = cff_path.read_text(encoding="utf-8")
    for required_key in (
        "cff-version: 1.2.0",
        "message:",
        "title:",
        "authors:",
        "family-names: Fiumano",
        "given-names: Antonio",
        "license: Apache-2.0",
        "preferred-citation:",
    ):
        assert required_key in text, f"Missing '{required_key}' in CITATION.cff"
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        return
    parsed = yaml.safe_load(text)
    assert isinstance(parsed, dict)
    assert str(parsed["cff-version"]) == "1.2.0"
    assert parsed["license"] == "Apache-2.0"
    assert isinstance(parsed.get("preferred-citation"), dict)
    assert parsed["preferred-citation"]["type"] == "article"


def test_bundled_weights_resolve_for_all_models() -> None:
    for tag in BUNDLED_WEIGHT_FILES:
        path = resolve_weight_path(tag, verify_sha256=True)
        assert path.is_file(), f"Missing bundled probe weight for {tag}: {path}"
    exp_a1 = (
        get_repo_root()
        / "src"
        / "scry"
        / "frozen_study"
        / "experiments"
        / "phase2"
        / "exp_batch1_pass0_a1_a2.py"
    )
    assert "resolve_weight_path(" in exp_a1.read_text(encoding="utf-8")


def test_capture_c_qmax_branch_no_deprecated_past_key_values_warning() -> None:
    import types
    import warnings
    import torch
    from scry.frozen_study.prefill.hooks import capture_c_qmax_branch

    class _DummyCacheLayer:
        def __init__(self, keys: torch.Tensor) -> None:
            self.keys = keys

    class _DummyCache:
        def __init__(self, keys: torch.Tensor) -> None:
            self.layers = {0: _DummyCacheLayer(keys)}

    class _DummyAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 4
            self.num_key_value_groups = 1
            self.scaling = 0.5
            self.q_proj = torch.nn.Linear(8, 16, bias=False)
            self.q_norm = torch.nn.Identity()

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            cache: object | None = None,
            **kwargs: object,
        ) -> tuple[torch.Tensor, None]:
            if "past_key_values" in kwargs:
                warnings.warn(
                    "Both past_key_values and cache were passed",
                    FutureWarning,
                )
            return hidden_states, None

    attn = _DummyAttn().eval()

    class _DummyBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = attn

        def forward(
            self,
            input_ids: torch.Tensor,
            cache: object | None = None,
            cache_position: torch.Tensor | None = None,
            **kwargs: object,
        ) -> object:
            bsz, q_len = input_ids.shape
            hs = torch.zeros(bsz, q_len, 8)
            cos = torch.ones(bsz, q_len, 4)
            sin = torch.zeros(bsz, q_len, 4)
            self.attn(hs, (cos, sin), attention_mask=None, cache=cache, cache_position=cache_position)
            return types.SimpleNamespace(cache=cache)

    dummy_model = types.SimpleNamespace(model=_DummyBackbone())
    dummy_cache = _DummyCache(torch.zeros(1, 2, 6, 4))

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        r_qm, raw_mass = capture_c_qmax_branch(
            model=dummy_model,
            cache=dummy_cache,
            ids_br=[10, 11],
            snap_len=4,
            qs_r=0,
            qe_r=2,
            p_idx_t=torch.tensor([0, 1, 2], dtype=torch.long),
            attn_layers=[(0, attn)],
            device=torch.device("cpu"),
            is_qwen35=True,
            return_raw_mass=True,
        )
    assert r_qm.shape == (2, 3)
    assert raw_mass is not None and raw_mass.shape == (2,)
    assert torch.allclose(r_qm.sum(dim=-1), torch.ones(2), atol=1e-5)
