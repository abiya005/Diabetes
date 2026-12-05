"""End-to-end smoke test: every stage, table and figure on a small sample (about 1 minute)."""
import json

import pandas as pd
import pytest

import dfr.models as models
from dfr import figures, run, tables
from tests.conftest import D15, D21

EXPECTED = ["overall.csv", "groups.csv", "gaps.csv", "robust.csv", "mitigation.csv",
            "compute.csv", "seed0_delong.csv", "seed0_permutation.csv", "seed0_bootstrap.csv"]


@pytest.fixture(scope="module")
def small_run(tmp_path_factory, monkeypatch_module):
    tmp = tmp_path_factory.mktemp("smoke")
    pd.read_csv(D15).sample(6000, random_state=1).to_csv(tmp / "s15.csv", index=False)
    pd.read_csv(D21).sample(3000, random_state=1).to_csv(tmp / "s21.csv", index=False)
    monkeypatch_module.setattr(models, "N_ITER", 2)
    out = tmp / "results"
    run.main(str(tmp / "s15.csv"), str(tmp / "s21.csv"), str(out), n_seeds=2, n_boot=20, n_perm=20)
    return tmp, out


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_all_result_files_written(small_run):
    _, out = small_run
    for name in EXPECTED:
        assert (out / name).exists(), name
    assert set(pd.read_csv(out / "overall.csv").seed) == {0, 1}


def test_tables_and_figures_build(small_run):
    tmp, out = small_run
    paper = tmp / "paper_outputs"
    tables.main(str(out), str(paper))
    figures.main(str(out), str(paper))
    macros = json.loads((paper / "numbers.json").read_text())
    assert "AUCXGB" in macros and "NDedup" in macros
    assert len(list(paper.glob("fig*.pdf"))) == 5
    assert len(list(paper.glob("tab_*.tex"))) == 9
