"""Phase 5 unit tests for decoupled plotting and booktabs LaTeX table exports."""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

from src.config import PLOTS_DIR, PROJECT_ROOT, RESULTS_DIR
from src.plot_results import generate_all_outputs

EXPECTED_PLOT_STEMS: tuple[str, ...] = (
    "fig1_roc_auc_curves",
    "fig2_2way_tvd_curves",
    "fig3_auc_advantage",
    "fig4_structural_diagnostics",
)

EXPECTED_TABLE_FILES: tuple[str, ...] = (
    "table_adult_small.tex",
    "table_adult_large.tex",
    "table_edad.tex",
    "table_structural_diagnostics.tex",
)


def test_plot_results_reads_only_csvs() -> None:
    """src/plot_results.py must read strictly from results/ without pipeline imports."""
    src_path = PROJECT_ROOT / "src" / "plot_results.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_modules = {"src.data", "src.surrogate", "src.privbayes", "src.metrics"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden_modules, (
                    f"Forbidden import '{alias.name}' in src/plot_results.py"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in forbidden_modules, (
                f"Forbidden from-import '{mod}' in src/plot_results.py"
            )


def test_generate_all_outputs_clean_no_warnings(tmp_path: Path) -> None:
    """generate_all_outputs produces all PDFs, PNGs, and LaTeX tables with zero warnings."""
    tmp_plots = tmp_path / "plots"
    tmp_tables = tmp_path / "tables"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        manifest = generate_all_outputs(
            results_dir=RESULTS_DIR,
            plots_dir=tmp_plots,
            tables_dir=tmp_tables,
        )

    assert len(caught) == 0, f"Unexpected warnings during plotting: {[str(w.message) for w in caught]}"
    assert len(manifest["plots"]) == 8
    assert len(manifest["tables"]) == 4

    for stem in EXPECTED_PLOT_STEMS:
        for ext in ("pdf", "png"):
            path = tmp_plots / f"{stem}.{ext}"
            assert path.exists(), f"Missing generated plot: {path}"
            assert path.stat().st_size > 10_000, f"Plot file suspiciously small: {path}"

    for table_name in EXPECTED_TABLE_FILES:
        t_path = tmp_tables / table_name
        assert t_path.exists(), f"Missing generated table: {t_path}"
        assert t_path.stat().st_size > 300


def test_committed_plots_and_tables_exist_and_valid() -> None:
    """Committed plots and booktabs LaTeX tables exist and follow bolding rules."""
    for stem in EXPECTED_PLOT_STEMS:
        for ext in ("pdf", "png"):
            path = PLOTS_DIR / f"{stem}.{ext}"
            assert path.exists(), f"Missing committed plot: {path}"
            assert path.stat().st_size > 10_000

    tables_dir = RESULTS_DIR / "tables"
    for table_name in EXPECTED_TABLE_FILES:
        t_path = tables_dir / table_name
        assert t_path.exists(), f"Missing committed table: {t_path}"
        content = t_path.read_text(encoding="utf-8")
        assert "\\toprule" in content
        assert "\\midrule" in content
        assert "\\bottomrule" in content
        assert "\\textbf{" in content

        for line in content.splitlines():
            if "Oracle (Non-Private DAG)" in line:
                assert "\\textbf{" not in line, (
                    f"Non-private Oracle row must never be bolded in {table_name}: {line}"
                )
