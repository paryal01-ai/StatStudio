import polars as pl

from statstudio.stats import doe, quality


def test_variable_sample_size_p_chart():
    frame = pl.DataFrame({"defects": [2, 3, 5], "n": [50, 60, 70]})
    result = quality.spc_chart(frame, "defects", "p", sample_size_column="n")
    table = result.tables[0].frame
    assert "N" in table.columns
    assert table["UCL"].nunique() > 1


def test_doe_lack_of_fit_table():
    factors = [doe.Factor("A"), doe.Factor("B")]
    table = doe.central_composite(factors, center_points=4)
    table.add_column("Response", [1.0, 2.0, 1.5, 3.0, 2.5, 2.2, 2.1, 2.3, 2.0, 2.0, 2.1, 1.9])
    result = doe.analyze_design(table, "Response", order=2)
    titles = [item.title for item in result.tables]
    assert "Lack of Fit" in titles
