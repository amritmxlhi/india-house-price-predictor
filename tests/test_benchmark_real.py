import pytest

from src import benchmark_real


@pytest.mark.skipif(not benchmark_real.CSV.exists(), reason="real dataset not present")
def test_real_benchmark_beats_baseline(tmp_path):
    summary = benchmark_real.run(out_dir=tmp_path)
    results = summary["results"]
    assert results["Gradient boosting"]["mae"] < results["Median price"]["mae"]
    assert results["Gradient boosting"]["r2"] > 0.5
    assert (tmp_path / "real_data_benchmark.json").exists()
