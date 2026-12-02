from __future__ import annotations

import importlib
import inspect
import math
from dataclasses import dataclass, fields
from datetime import date, datetime
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class AnalysisSpec:
    module: str
    function: str
    data: str = "df"
    exclude: tuple[str, ...] = ()


ANALYSIS_SPECS: dict[str, AnalysisSpec] = {
    "descriptive": AnalysisSpec("descriptive", "describe"),
    "frequency": AnalysisSpec("descriptive", "frequency_table"),
    "grouped_summary": AnalysisSpec("descriptive", "grouped_summary"),
    "t_test_one": AnalysisSpec("hypothesis", "one_sample_t_test"),
    "t_test_two": AnalysisSpec("hypothesis", "two_sample_t_test"),
    "t_test_paired": AnalysisSpec("hypothesis", "paired_t_test"),
    "anova": AnalysisSpec("hypothesis", "anova_oneway"),
    "kruskal": AnalysisSpec("hypothesis", "kruskal_test"),
    "mann_whitney": AnalysisSpec("hypothesis", "mann_whitney_test"),
    "wilcoxon": AnalysisSpec("hypothesis", "wilcoxon_test"),
    "chi_square": AnalysisSpec("hypothesis", "chi_square_test"),
    "proportion": AnalysisSpec("hypothesis", "proportion_test"),
    "normality": AnalysisSpec("hypothesis", "normality_test"),
    "levene": AnalysisSpec("hypothesis", "levene_test"),
    "fit_y_by_x": AnalysisSpec("hypothesis", "fit_y_by_x"),
    "two_way_anova": AnalysisSpec("hypothesis", "two_way_anova"),
    "repeated_measures_anova": AnalysisSpec("hypothesis", "repeated_measures_anova"),
    "contingency": AnalysisSpec("hypothesis", "contingency_table"),
    "posthoc": AnalysisSpec("hypothesis", "posthoc_test"),
    "sign_test": AnalysisSpec("hypothesis", "sign_test"),
    "one_sample_wilcoxon": AnalysisSpec("hypothesis", "one_sample_wilcoxon"),
    "mood_median": AnalysisSpec("hypothesis", "mood_median_test"),
    "friedman": AnalysisSpec("hypothesis", "friedman_test"),
    "runs_test": AnalysisSpec("hypothesis", "runs_test"),
    "equivalence": AnalysisSpec("hypothesis", "equivalence_test"),
    "linear_regression": AnalysisSpec("regression", "linear_regression", exclude=("formula",)),
    "polynomial_regression": AnalysisSpec("regression", "polynomial_regression"),
    "logistic_regression": AnalysisSpec("regression", "logistic_regression"),
    "glm": AnalysisSpec("regression", "glm_regression"),
    "mixed_model": AnalysisSpec("regression", "mixed_model"),
    "stepwise_regression": AnalysisSpec("regression", "stepwise_regression"),
    "gee": AnalysisSpec("regression", "gee_regression"),
    "cart": AnalysisSpec("predictive", "cart"),
    "random_forest": AnalysisSpec("predictive", "random_forest"),
    "neural": AnalysisSpec("predictive", "neural_network"),
    "xgboost": AnalysisSpec("predictive", "xgboost_model"),
    "svm": AnalysisSpec("predictive", "svm_model"),
    "naive_bayes": AnalysisSpec("predictive", "naive_bayes"),
    "automl": AnalysisSpec("predictive", "automl"),
    "control_chart": AnalysisSpec("quality", "spc_chart"),
    "capability": AnalysisSpec("quality", "capability"),
    "process_screening": AnalysisSpec("quality", "process_screening"),
    "gage_rr": AnalysisSpec("quality", "gage_rr"),
    "variance_components": AnalysisSpec("variance_components", "variance_components"),
    "attribute_agreement": AnalysisSpec("quality", "attribute_agreement"),
    "pareto": AnalysisSpec("quality", "pareto_chart"),
    "kaplan_meier": AnalysisSpec("survival", "kaplan_meier"),
    "logrank": AnalysisSpec("survival", "logrank_test"),
    "cox": AnalysisSpec("survival", "cox_regression"),
    "cox_regression": AnalysisSpec("survival", "cox_regression"),
    "cumulative_incidence": AnalysisSpec("survival", "cumulative_incidence"),
    "cause_specific_logrank": AnalysisSpec("survival", "_cause_specific_logrank"),
    "weibull_aft": AnalysisSpec("survival", "weibull_aft"),
    "interval_censored_weibull": AnalysisSpec("survival", "interval_censored_weibull"),
    "reliability_zero_failures": AnalysisSpec("survival", "reliability_zero_failures", data="none"),
    "ts_summary": AnalysisSpec("timeseries", "time_series_summary"),
    "acf_pacf": AnalysisSpec("timeseries", "acf_pacf"),
    "stationarity": AnalysisSpec("timeseries", "stationarity_tests"),
    "decomposition": AnalysisSpec("timeseries", "decomposition"),
    "stl": AnalysisSpec("timeseries", "stl_decomposition"),
    "arima": AnalysisSpec("timeseries", "arima_forecast"),
    "exponential_smoothing": AnalysisSpec("timeseries", "exponential_smoothing"),
    "forecast": AnalysisSpec("timeseries", "forecast"),
    "correlation": AnalysisSpec("correlation", "correlation_matrix"),
    "covariance": AnalysisSpec("correlation", "covariance_matrix"),
    "pca": AnalysisSpec("multivariate", "pca"),
    "kmeans": AnalysisSpec("multivariate", "kmeans_clustering"),
    "hierarchical_clustering": AnalysisSpec("multivariate", "hierarchical_clustering"),
    "discriminant": AnalysisSpec("multivariate", "discriminant_analysis"),
    "canonical_correlation": AnalysisSpec("multivariate", "canonical_correlation"),
    "factor_analysis": AnalysisSpec("multivariate", "factor_analysis"),
    "manova": AnalysisSpec("multivariate", "manova"),
    "distribution_fit": AnalysisSpec("distributions", "fit_distribution"),
    "distribution_id": AnalysisSpec("distributions", "distribution_id"),
    "distribution_summary": AnalysisSpec("distributions", "distribution_summary"),
    "tolerance_interval": AnalysisSpec("tolerance", "tolerance_interval"),
    "tolerance_sample_size": AnalysisSpec("tolerance", "sample_size_tolerance", data="none"),
    "power_t": AnalysisSpec("power", "power_t_test", data="none"),
    "power_t_sample_size": AnalysisSpec("power", "sample_size_t_test", data="none"),
    "power_proportion": AnalysisSpec("power", "sample_size_proportion", data="none"),
    "power_anova": AnalysisSpec("power", "sample_size_anova", data="none"),
    "power_paired_t": AnalysisSpec("power", "sample_size_paired_t", data="none"),
    "power_equivalence": AnalysisSpec("power", "sample_size_equivalence", data="none"),
    "power_variance": AnalysisSpec("power", "sample_size_variance", data="none"),
    "power_curve": AnalysisSpec("power", "power_curve", data="none"),
    "doe_analysis": AnalysisSpec("doe", "analyze_design", data="table"),
    "custom_doe_analysis": AnalysisSpec("custom_doe", "analyze_custom_design", data="table"),
    "custom_prediction_profiler": AnalysisSpec("custom_doe", "prediction_profiler", data="table"),
    "custom_response_simulation": AnalysisSpec("custom_doe", "simulate_response", data="table"),
    "prediction_profiler": AnalysisSpec("doe", "prediction_profiler", data="table"),
    "regression_prediction_profiler": AnalysisSpec("regression", "prediction_profiler"),
    "regression_multi_response_optimization": AnalysisSpec("regression", "multi_response_optimize"),
    "doe_diagnostics": AnalysisSpec("doe", "design_diagnostics", data="table"),
    "response_simulation": AnalysisSpec("simulator", "simulate_response", data="table"),
    "mixture_analysis": AnalysisSpec("optimal_doe", "analyze_mixture", data="table"),
    "bayesian_linear_regression": AnalysisSpec("bayesian", "bayesian_linear_regression"),
    "bayesian_hierarchical_regression": AnalysisSpec("bayesian", "bayesian_hierarchical_regression"),
    "bayesian_logistic_regression": AnalysisSpec("bayesian", "bayesian_logistic_regression"),
    "bayesian_two_sample": AnalysisSpec("bayesian", "bayesian_two_sample"),
    "bayesian_anova": AnalysisSpec("bayesian", "bayesian_oneway_anova"),
    "bayesian_optimization": AnalysisSpec("bayesian_optimization", "bayesian_optimize"),
}


def literal(value: Any) -> str:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return "float('nan')" if math.isnan(value) else ("float('inf')" if value > 0 else "float('-inf')")
    if isinstance(value, dict):
        return "{" + ", ".join(f"{literal(key)}: {literal(item)}" for key, item in value.items()) + "}"
    if isinstance(value, (list, tuple, set)):
        items = ", ".join(literal(item) for item in value)
        if isinstance(value, tuple):
            return f"({items}{',' if len(value) == 1 else ''})"
        if isinstance(value, set):
            return "{" + items + "}"
        return "[" + items + "]"
    if isinstance(value, (datetime, date)):
        if isinstance(value, datetime):
            return f"datetime.fromisoformat({value.isoformat()!r})"
        return f"date.fromisoformat({value.isoformat()!r})"
    return repr(value)


def _function_spec(spec: AnalysisSpec):
    module = importlib.import_module(f"statstudio.stats.{spec.module}")
    function = getattr(module, spec.function)
    return function, inspect.signature(function)


def _call_params(spec: AnalysisSpec, params: dict[str, Any]) -> dict[str, Any]:
    function, signature = _function_spec(spec)
    del function
    parameters = list(signature.parameters.values())
    data_parameters = 0 if spec.data == "none" else 1
    allowed = {parameter.name for parameter in parameters[data_parameters:] if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)}
    return {
        key: value
        for key, value in (params or {}).items()
        if key in allowed and key not in spec.exclude
    }


def analysis_code(result, table_expression: str = "table") -> str:
    analysis_type = getattr(result, "analysis_type", "")
    params = dict(getattr(result, "params", {}) or {})
    if analysis_type == "plot":
        replay = params.pop("_replay_plots", None)
        kind = params.pop("kind", "histogram")
        title = params.pop("title", "")
        if replay:
            return (
                "from statstudio.stats.results import AnalysisResult, PlotSpec\n"
                f"_plot_data = {table_expression}.plot_df()\n"
                f"_replay = {literal(replay)}\n"
                "result = AnalysisResult(title='Graph', analysis_type='plot', "
                f"source_table={table_expression}.name, params={literal(params)})\n"
                "for _item in _replay:\n"
                "    _data = _plot_data\n"
                "    _facet = _item.get('facet')\n"
                "    if _facet:\n"
                "        _value = _item.get('facet_value')\n"
                "        if _value is None or (isinstance(_value, float) and _value != _value):\n"
                "            _data = _data.filter(pl.col(_facet).is_null())\n"
                "        else:\n"
                "            _data = _data.filter(pl.col(_facet) == _value)\n"
                "    if _item.get('data') is not None:\n"
                "        _data = pl.DataFrame(_item.get('data'), schema=_item.get('columns'), orient='row', strict=False)\n"
                "    _ids = _item.get('row_ids') or list(range(_data.height))\n"
                "    result.plots.append(PlotSpec(kind=_item.get('kind', 'histogram'), "
                "params=dict(_item.get('params') or {}), title=_item.get('title', ''), data=_data, row_ids=_ids))\n"
            )
        return (
            f"_plot_data = {table_expression}.plot_df()\n"
            f"figure = plots.build_figure(PlotSpec(kind={literal(kind)}, "
            f"params={literal(params)}, title={literal(title)}, "
            f"data=_plot_data, row_ids=list(range(_plot_data.height))))"
        )
    if analysis_type == "multi_response_optimization":
        responses = list(params.get("responses") or [])
        goals = params.get("goals") or {}
        order = int(params.get("order", 2))
        starts = int(params.get("starts", 20))
        seed = int(params.get("seed", 42))
        label = str(params.get("response") or ", ".join(responses))
        return (
            "from statstudio.stats import desirability, doe\n"
            f"_mr_order = {order}\n"
            f"_mr_models = {{}}\n"
            f"_mr_goals = {literal(goals)}\n"
            f"_mr_factors = []\n"
            f"for _mr_response in {literal(responses)}:\n"
            f"    _mr_model, _mr_factors, _ = doe.fit_design_model({table_expression}, _mr_response, _mr_order)\n"
            f"    _mr_models[_mr_response] = _mr_model\n"
            f"result = desirability.multi_response_optimize("
            f"_mr_models, _mr_factors, _mr_goals, {literal(label)}, {starts}, {seed}, order=_mr_order)"
        )
    spec = ANALYSIS_SPECS.get(analysis_type)
    if spec is None:
        return f"# No replay code is available for analysis type {analysis_type!r}."
    if spec.data != "none" and str(table_expression).strip() in {"", "None"}:
        return "# No source table is available for this replay."
    try:
        kwargs = _call_params(spec, params)
    except Exception as exc:
        return f"# Could not generate replay code: {exc}"
    args: list[str] = []
    if spec.data == "df":
        args.append(f"df={table_expression}.analysis_df(honor_modeling=True)")
    elif spec.data == "table":
        args.append(f"table={table_expression}")
    args.extend(f"{key}={literal(value)}" for key, value in kwargs.items())
    call = f"stats.{spec.module}.{spec.function}(" + ", ".join(args) + ")"
    return f"result = {call}"


def _table(name: str) -> str:
    return f"_tables[{literal(name)}]"




def operation_code(
    operation: str,
    params: dict[str, Any],
    sources: Sequence[str],
    result_table: str,
    *,
    source_expression: str | None = None,
    target_expression: str | None = None,
) -> str:
    params = dict(params or {})
    sources = list(sources or [])
    target = target_expression if target_expression is not None else _table(result_table)
    source = source_expression if source_expression is not None else (_table(sources[0]) if sources else target)
    if operation == "new_table":
        return f'{target} = DataTable(pl.DataFrame({{"Column 1": []}}), {literal(result_table)})'
    if operation == "sample":
        name = params.get("sample", result_table)
        return f'{target} = load_sample({literal(name)}); {target}.name = {literal(result_table)}'
    if operation == "custom_design":
        spec = params.get("spec", {})
        return (
            "from statstudio.stats import custom_doe\n"
            f"{target} = custom_doe.build_custom_design(custom_doe.CustomDesignSpec.from_dict({literal(spec)}))\n"
            f"{target}.name = {literal(result_table)}"
        )
    if operation == "doe_design":
        spec = params.get("spec", {})
        factors = spec.get("factors") or []
        replicates = int(spec.get("replicates", 1))
        centers = int(spec.get("centers", 0))
        randomize = bool(spec.get("randomize", True))
        seed = int(spec.get("seed", 42))
        resolution = spec.get("resolution", "IV")
        levels = int(spec.get("levels", 3))
        runs = int(spec.get("runs", 16))
        alpha = spec.get("alpha")
        optimal_runs = int(spec.get("optimal_runs", 12))
        criterion = str(spec.get("criterion", "D")).upper()
        return (
            "from statstudio.stats import doe, optimal_doe\n"
            f"_doe_factor_specs = {literal(factors)}\n"
            "_doe_factors = [\n"
            "    doe.Factor(\n"
            "        name=item['name'],\n"
            "        low=float(item.get('low', -1.0)),\n"
            "        high=float(item.get('high', 1.0)),\n"
            "        units=str(item.get('units', '')),\n"
            "    )\n"
            "    for item in _doe_factor_specs\n"
            "]\n"
            f"_doe_names = [item['name'] for item in {literal(factors)}]\n"
            f"_doe_type = {literal(spec.get('design_type'))}\n"
            "if _doe_type == 'Full Factorial':\n"
            f"    {target} = doe.full_factorial(_doe_factors, {replicates}, {centers}, {randomize}, {seed})\n"
            "elif _doe_type == '3-Level Factorial':\n"
            f"    {target} = doe.factorial_levels(_doe_factors, {levels}, {replicates}, {randomize}, {seed})\n"
            "elif _doe_type == 'Fractional Factorial':\n"
            f"    {target} = doe.fractional_factorial(_doe_factors, {literal(resolution)}, {replicates}, {centers}, {randomize}, {seed})\n"
            "elif _doe_type == 'Plackett-Burman Screening':\n"
            f"    {target} = doe.screening_design(_doe_factors, {runs}, {centers}, {randomize}, {seed})\n"
            "elif _doe_type == 'Central Composite':\n"
            f"    {target} = doe.central_composite(_doe_factors, {literal(alpha)}, max(1, {centers}), {replicates}, {randomize}, {seed})\n"
            "elif _doe_type == 'Box-Behnken':\n"
            f"    {target} = doe.box_behnken(_doe_factors, max(1, {centers}), {replicates}, {randomize}, {seed})\n"
            "elif _doe_type == 'D-Optimal':\n"
            f"    {target} = optimal_doe.optimal_design(_doe_factors, {optimal_runs}, {literal(criterion)}, 20, {seed})\n"
            "elif _doe_type == 'Mixture':\n"
            f"    {target} = optimal_doe.mixture_design(_doe_names, {levels}, 1.0, {seed})\n"
            "else:\n"
            "    raise ValueError(f'Unknown DOE design type: {_doe_type}')\n"
            f"{target}.name = {literal(result_table)}"
        )
    if operation == "import_file":
        path = params.get("path", "")
        sheet = params.get("sheet_name", 0)
        options = params.get("options")
        option_code = ""
        if isinstance(options, dict) and options:
            from statstudio.io.file_import import CSVOptions

            allowed = {field.name for field in fields(CSVOptions)}
            safe_options = [
                f"{key}={literal(value)}"
                for key, value in options.items()
                if str(key) in allowed
            ]
            if safe_options:
                option_code = f", options=CSVOptions({', '.join(safe_options)})"
        return f'{target} = read_file({literal(path)}{option_code}, sheet_name={literal(sheet)}); {target}.name = {literal(result_table)}'
    if operation == "load_table":
        return f'{target} = load_table({literal(params.get("path", ""))}); {target}.name = {literal(result_table)}'
    if operation == "clipboard":
        text = str(params.get("text", ""))
        return f'{target} = DataTable(parse_clipboard_frame({literal(text)}), {literal(result_table)})'
    if operation == "odbc":
        profile = params.get("profile") or {}
        query = str(params.get("query", ""))
        name = str(params.get("name") or result_table)
        return (
            f'_odbc_profile = OdbcProfile.from_dict({literal(profile)})\n'
            f'{target} = import_query(_odbc_profile, {literal(query)}, {literal(name)})\n'
            f'{target}.name = {literal(result_table)}'
        )
    if operation == "join":
        right = _table(sources[1]) if len(sources) > 1 else target
        on = params.get("on")
        if on:
            keys = f"on={literal(on)}"
        else:
            keys = f"left_on={literal(params.get('left_on'))}, right_on={literal(params.get('right_on'))}"
        return (
            f'{target} = merge_tables({source}, {right}, how={literal(params.get("how", "inner"))}, '
            f'{keys}, name={literal(result_table)})'
        )
    if operation == "append":
        tables = ", ".join(_table(name) for name in sources)
        return f'{target} = append_tables([{tables}], name={literal(result_table)})'
    if operation == "split":
        index = int(params.get("index", 0))
        return (
            f'_split = transform.split_table({source}, {literal(params.get("column", ""))}); '
            f'{target} = _split[{index}]; {target}.name = {literal(result_table)}'
        )
    if operation == "stack":
        return (
            f'{target} = transform.stack_table({source}, id_columns={literal(params.get("id_columns", []))}, '
            f'value_columns={literal(params.get("value_columns", []))}, variable_name={literal(params.get("variable_name", "Variable"))}, '
            f'value_name={literal(params.get("value_name", "Value"))}, name={literal(result_table)})'
        )
    if operation == "unstack":
        return (
            f'{target} = transform.unstack_table({source}, index_columns={literal(params.get("index_columns", []))}, '
            f'column_column={literal(params.get("column_column", ""))}, value_column={literal(params.get("value_column", ""))}, '
            f'aggregate={literal(params.get("aggregate", "mean"))}, name={literal(result_table)})'
        )
    if operation == "transpose":
        return f'{target} = transform.transpose_table({source}, name={literal(result_table)})'
    if operation == "subset":
        return f'{target} = transform.subset_columns({source}, {literal(params.get("columns", []))}, name={literal(result_table)})'
    if operation == "subset_rows":
        return f'{target} = {source}.subset(rows={literal(params.get("rows", []))}, name={literal(result_table)})'
    if operation == "recode":
        return (
            f'{target} = transform.recode_column({source}, {literal(params.get("column", ""))}, '
            f'{literal(params.get("mapping", {}))}, default={literal(params.get("default"))}, '
            f'new_name={literal(params.get("new_name"))}, keep_unmapped={literal(params.get("keep_unmapped", True))}); '
            f'{target}.name = {literal(result_table)}'
        )
    if operation == "replace_missing":
        return (
            f'{target} = transform.replace_missing({source}, {literal(params.get("column", ""))}, '
            f'value={literal(params.get("value"))}, new_name={literal(params.get("new_name"))}); '
            f'{target}.name = {literal(result_table)}'
        )
    if operation == "boxcox":
        return f'{target}, _lambda = transform.boxcox_column({source}, {literal(params.get("column", ""))}, new_name={literal(params.get("new_name"))}, shift={literal(params.get("shift"))}); {target}.name = {literal(result_table)}'
    if operation == "rank":
        return f'{target} = transform.rank_column({source}, {literal(params.get("column", ""))}, new_name={literal(params.get("new_name"))}, method={literal(params.get("method", "average"))}); {target}.name = {literal(result_table)}'
    if operation == "bin":
        return f'{target} = transform.bin_column({source}, {literal(params.get("column", ""))}, {literal(params.get("bins", 5))}, labels={literal(params.get("labels"))}, new_name={literal(params.get("new_name"))}); {target}.name = {literal(result_table)}'
    if operation == "text_to_columns":
        return f'{target} = transform.text_to_columns({source}, {literal(params.get("column", ""))}, {literal(params.get("separator", ","))}, new_names={literal(params.get("new_names"))}); {target}.name = {literal(result_table)}'
    if operation == "add_rows":
        return f'add_rows({source}, {literal(params.get("count", 1))})'
    if operation == "add_column":
        return f'transform.add_empty_column({source}, {literal(params.get("name", ""))}, {literal(params.get("data_type", "numeric"))}, {literal(params.get("default"))})'
    if operation == "formula":
        return f'transform.add_formula_column({source}, {literal(params.get("name", ""))}, {literal(params.get("formula", ""))})'
    if operation == "set_formula":
        return f'{source}.set_formula({literal(params.get("column", ""))}, {literal(params.get("formula"))})'
    if operation == "standardize":
        return f'transform.standardize_columns({source}, {literal(params.get("columns", []))}, suffix={literal(params.get("suffix", "_z"))})'
    if operation == "filter":
        return f'{source}.set_filter({literal(params.get("expression"))})'
    if operation == "clear_filter":
        return f'{source}.set_filter(None)'
    if operation in {"exclude_rows", "include_rows"}:
        return f'{source}.set_excluded({literal(params.get("rows", []))}, {operation == "exclude_rows"})'
    if operation in {"hide_rows", "unhide_rows"}:
        return f'{source}.set_hidden({literal(params.get("rows", []))}, {operation == "hide_rows"})'
    if operation == "clear_exclusions":
        return f'{source}.clear_exclusions()'
    if operation == "delete_rows":
        return f'transform.delete_rows({source}, {literal(params.get("rows", []))})'
    if operation == "duplicate_rows":
        return f'transform.duplicate_rows({source}, {literal(params.get("rows", []))})'
    if operation == "move_column":
        return f'transform.move_column({source}, {literal(params.get("column", ""))}, {literal(params.get("offset", 0))})'
    if operation == "find_replace":
        return (
            f'transform.find_replace({source}, {literal(params.get("columns", []))}, {literal(params.get("find", ""))}, '
            f'{literal(params.get("replace", ""))}, regex={literal(params.get("regex", False))}, '
            f'match_case={literal(params.get("match_case", True))}, whole_cell={literal(params.get("whole_cell", False))})'
        )
    if operation == "rename_column":
        return f'{source}.rename_column({literal(params.get("old", ""))}, {literal(params.get("new", ""))})'
    if operation == "delete_column":
        return f'{source}.drop_columns({literal(params.get("columns", []))})'
    if operation == "hide_column":
        return f'{source}.hidden_columns.add({literal(params.get("column", ""))})'
    if operation == "rename_table":
        old = params.get("old", "")
        return f'if {literal(old)} in _tables:\n    {target} = _tables.pop({literal(old)}); {target}.name = {literal(result_table)}'
    if operation == "duplicate_table":
        return f'{target} = {source}.copy({literal(result_table)})'
    if operation == "delete_table":
        return f'_tables.pop({literal(params.get("name", result_table))}, None)'
    if operation == "cell_edit":
        return (
            f'{source}.set_cells([({literal(params.get("row"))}, {literal(params.get("column"))}, '
            f'{literal(params.get("value"))})], strict=True)'
        )
    if operation == "column_manager":
        changes = dict(params.get("changes") or {})
        return (
            f"_column_changes = {literal(changes)}\n"
            "for _column, _mapping in (_column_changes.get('recodes') or {}).items():\n"
            f"    if _mapping and _column in {source}.data.columns:\n"
            f"        _recoded = transform.recode_column({source}, _column, _mapping, keep_unmapped=True)\n"
            f"        {source}.replace_column(_column, _recoded.data[_column])\n"
            "for _column, _values in (_column_changes.get('specs') or {}).items():\n"
            f"    if _column not in {source}.specs:\n"
            "        continue\n"
            f"    _spec = {source}.specs[_column]\n"
            "    if _values.get('data_type') and _values['data_type'] != _spec.data_type:\n"
            f"        {source}.convert_column(_column, _values['data_type'], _values.get('modeling_type'))\n"
            "    else:\n"
            "        _spec.data_type = _values.get('data_type', _spec.data_type)\n"
            "        _spec.modeling_type = _values.get('modeling_type', _spec.modeling_type)\n"
            "    _spec.units = _values.get('units', _spec.units)\n"
            "    _spec.notes = _values.get('notes', _spec.notes)\n"
            "    _spec.format = _values.get('format', _spec.format)\n"
            "    _spec.missing_values = list(_values.get('missing_values', _spec.missing_values))\n"
            f"{source}.recompute_formulas()\n"
            f"{source}.modified = True"
        )
    if operation == "paste":
        records = list(params.get("records") or [])
        columns = list(params.get("columns") or [])
        start_row = int(params.get("start_row", 0) or 0)
        start_col = int(params.get("start_col", 0) or 0)
        use_names = bool(params.get("use_names", False))
        return (
            f"_paste_frame = pl.DataFrame({literal(records)}, schema={literal(columns)}, orient='row', strict=False)\n"
            f"transform.paste_frame({source}, _paste_frame, {start_row}, {start_col}, {use_names})"
        )
    if operation == "assign_blocks":
        count = int(params.get("count", 2) or 2)
        return f'{target} = __import__("statstudio.stats.doe", fromlist=["assign_blocks"]).assign_blocks({source}, {count}); {target}.name = {literal(result_table)}'
    if operation == "sort":
        spec = [[str(column), bool(ascending)] for column, ascending in params.get("spec", [])]
        return f'{source}.sort_by({literal(spec)})'
    return f"# No replay code is available for operation {operation!r}."


CREATION_OPERATIONS = {
    "new_table",
    "sample",
    "custom_design",
    "doe_design",
    "import_file",
    "load_table",
    "clipboard",
    "odbc",
    "join",
    "append",
    "split",
    "stack",
    "unstack",
    "transpose",
    "subset",
    "assign_blocks",
    "subset_rows",
    "recode",
    "replace_missing",
    "boxcox",
    "rank",
    "bin",
    "text_to_columns",
    "duplicate_table",
}

INPLACE_OPERATIONS = {
    "add_rows",
    "add_column",
    "formula",
    "set_formula",
    "standardize",
    "filter",
    "clear_filter",
    "exclude_rows",
    "include_rows",
    "hide_rows",
    "unhide_rows",
    "clear_exclusions",
    "delete_rows",
    "duplicate_rows",
    "move_column",
    "find_replace",
    "rename_column",
    "delete_column",
    "hide_column",
    "cell_edit",
    "sort",
    "column_manager",
    "paste",
}


def import_prelude() -> str:
    return "\n".join(
        [
            "import polars as pl",
            "import numpy as np",
            "from datetime import date, datetime",
            "from statstudio import plots, stats",
            "from statstudio.core.table import DataTable, add_rows",
            "from statstudio.core import transform",
            "from statstudio.core.joins import merge_tables, append_tables",
            "from statstudio.io.file_import import CSVOptions, parse_clipboard_frame, read_file",
            "from statstudio.io.sample_data import load_sample",
            "from statstudio.io.odbc import OdbcProfile, import_query",
            "from statstudio.io.table_io import load_table",
            "from statstudio.stats.results import AnalysisResult, PlotSpec",
        ]
    )


def script_prelude(project_path: str | None, initial: list[str]) -> str:
    lines = [import_prelude()]
    if project_path:
        lines.extend(
            [
                "from statstudio.core.project import Project as _Project",
                f"_project = _Project.load({literal(project_path)})",
                "_tables = {name: _project.get_table(name).copy() for name in " + literal(initial) + " if _project.find_table(name)}",
            ]
        )
    else:
        lines.extend(
            [
                "try:",
                "    sdk",
                "except NameError as exc:",
                "    raise RuntimeError('Save the project or provide a project path to export a standalone script.') from exc",
                "_tables = {name: sdk.dataset(name).copy() for name in " + literal(initial) + "}",
            ]
        )
    return "\n".join(lines)


def cumulative_script(project, project_path: str | None = None) -> str:
    journal = list(project.journal)
    created = {
        entry.result_table
        for entry in journal
        if entry.kind == "data_prep" and entry.result_table and entry.operation in CREATION_OPERATIONS
    }
    for entry in journal:
        if entry.operation == "rename_table" and entry.result_table:
            params = entry.params or {}
            if params.get("old") in created:
                created.add(entry.result_table)
    seeded = {table.name for table in project.tables if table.name not in created}
    initial = [table.name for table in project.tables if table.name in seeded]
    rename_aliases: dict[str, str] = {}
    for entry in journal:
        if entry.operation == "rename_table" and entry.result_table in seeded:
            old_name = (entry.params or {}).get("old")
            if old_name and old_name not in seeded:
                rename_aliases[str(old_name)] = entry.result_table
    alias_lines = [
        f"_tables[{literal(old_name)}] = _tables[{literal(new_name)}]"
        for old_name, new_name in rename_aliases.items()
    ]
    lines = [
        "# Generated by StatStudio. Run in the StatStudio Python console or with `statstudio run`.",
        script_prelude(project_path, initial),
        "",
        *alias_lines,
        "# Tables without a recorded creation step are seeded from their current state.",
        "",
    ]

    def _comment(text: object) -> str:
        return str(text).replace("\r", " ").replace("\n", " ")

    for entry in journal:
        if getattr(entry, "undone", False):
            lines.append(f"# [{entry.sequence}] {_comment(entry.title or entry.operation)} (undone)")
            lines.append("")
            continue
        if (
            entry.kind == "data_prep"
            and entry.operation in INPLACE_OPERATIONS
            and entry.result_table in seeded
        ):
            lines.append(
                f"# [{entry.sequence}] {_comment(entry.title or entry.operation)} "
                "(already reflected in the seeded table snapshot)"
            )
            lines.append("")
            continue
        lines.append(f"# [{entry.sequence}] {_comment(entry.title or entry.operation)}")
        code_text = entry.code or "# no code recorded"
        lines.extend(code_text.splitlines())
        if entry.kind == "analysis":
            if "figure = " in code_text:
                lines.append("print('Rendered graph:', figure)")
            elif "result = " in code_text:
                lines.append("print(getattr(result, 'summary', '') or getattr(result, 'title', 'Analysis complete'))")
        lines.append("")
    if project_path:
        lines.insert(1, f"# Project: {_comment(project_path)}")
    return "\n".join(lines).rstrip() + "\n"


def linked_script_body(script) -> str:
    return (script.code or "").strip() + "\n"


def standalone_linked_script(script, table_path: str) -> str:
    lines = [
        "# Generated by StatStudio. Requires the table file next to this script.",
        import_prelude(),
        f"table = load_table({literal(table_path)})",
        "",
        linked_script_body(script),
    ]
    return "\n".join(lines)
