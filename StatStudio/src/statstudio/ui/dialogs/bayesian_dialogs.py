from __future__ import annotations

import polars as pl

from statstudio.core import dtypes
from statstudio.core.table import DataTable
from statstudio.stats import bayesian
from statstudio.stats.results import AnalysisResult
from statstudio.ui.dialogs.base import BaseDialog, combo_value
from statstudio.ui.dialogs.stats_dialogs import (
    binary_columns,
    low_cardinality_columns,
    numeric_columns,
)


class _BayesianDialog(BaseDialog):
    def _sampling_page(self) -> None:
        self.add_page("MCMC / Inference")
        self.draws = self.add_int("Draws per chain", 500, 100, 20000)
        self.tune = self.add_int("Tuning steps", 500, 0, 20000)
        self.chains = self.add_int("Chains", 2, 1, 8)
        self.target_accept = self.add_float("Target acceptance", 0.9, 0.5, 0.999, 3)
        self.seed = self.add_int("Random seed", 42, 0, 2_000_000_000)
        self.hdi_prob = self.add_float("Credible interval mass", 0.95, 0.5, 0.999, 3)

    def _sampling_kwargs(self) -> dict:
        return {
            "draws": self.draws.value(),
            "tune": self.tune.value(),
            "chains": self.chains.value(),
            "target_accept": self.target_accept.value(),
            "seed": self.seed.value(),
            "hdi_prob": self.hdi_prob.value(),
        }

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        for key, attribute in (("response", "response_combo"), ("group", "group_combo"), ("factor", "factor_combo")):
            if key not in params or not hasattr(self, attribute):
                continue
            combo = getattr(self, attribute)
            index = combo.findData(params[key])
            if index < 0:
                index = combo.findText(str(params[key]))
            if index >= 0:
                combo.setCurrentIndex(index)
            params.pop(key, None)
        super().apply_params(params)


class BayesianLinearRegressionDialog(_BayesianDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Bayesian Linear Regression", parent)
        self.add_label("Requires the optional PyMC and ArviZ backend. Coefficients use weakly informative priors.")
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[-1] if numeric else None)
        default = [column for column in numeric[:-1]][: min(3, max(0, len(numeric) - 1))]
        self.predictors = self.add_multi("Predictors", numeric, default or numeric[: min(3, len(numeric))])
        self.add_page("Priors")
        self.prior_scale = self.add_float("Coefficient prior SD", 2.5, 0.001, 1000.0, 3)
        self.sigma_prior = self.add_float("Residual sigma prior", 1.0, 0.001, 1000.0, 3)
        self._sampling_page()

    def _request(self):
        response = combo_value(self.response_combo) or ""
        predictors = [name for name in self.predictors.checked_items() if name != response]
        if not predictors:
            raise ValueError("Choose at least one predictor.")
        return self.df, response, predictors, self.prior_scale.value(), self.sigma_prior.value(), self._sampling_kwargs()

    def make_job(self):
        df, response, predictors, prior_scale, sigma_prior, sampling = self._request()
        return lambda token, progress: bayesian.bayesian_linear_regression(
            df,
            response,
            predictors,
            prior_scale=prior_scale,
            sigma_prior=sigma_prior,
            **sampling,
        )

    def compute(self) -> AnalysisResult:
        df, response, predictors, prior_scale, sigma_prior, sampling = self._request()
        return self.finish(
            bayesian.bayesian_linear_regression(
                df,
                response,
                predictors,
                prior_scale=prior_scale,
                sigma_prior=sigma_prior,
                **sampling,
            )
        )


class BayesianLogisticRegressionDialog(_BayesianDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Bayesian Logistic Regression", parent)
        self.add_label("Requires the optional PyMC and ArviZ backend. The response must have two levels.")
        binary = binary_columns(table)
        numeric = numeric_columns(table)
        response_default = binary[0] if binary else None
        self.response_combo = self.add_combo("Binary response", binary, default=response_default)
        self.event_level_combo = self.add_combo("Event level (positive class)", [])
        self.response_combo.currentIndexChanged.connect(self._sync_event_levels)
        predictor_columns = [column for column in numeric if column != response_default]
        default = predictor_columns[: min(3, len(predictor_columns))]
        self.predictors = self.add_multi("Predictors", predictor_columns, default)
        self._sync_event_levels()
        self.add_page("Priors")
        self.prior_scale = self.add_float("Coefficient prior SD", 2.5, 0.001, 1000.0, 3)
        self._sampling_page()

    def _sync_event_levels(self, *_args) -> None:
        response = combo_value(self.response_combo)
        previous = combo_value(self.event_level_combo)
        levels: list[str] = []
        if response and response in self.df.columns:
            try:
                levels = sorted(self.df[response].drop_nulls().cast(pl.Utf8).unique().to_list())
            except Exception:
                levels = []
        self.event_level_combo.blockSignals(True)
        self.event_level_combo.clear()
        self.event_level_combo.addItems(levels)
        if previous in levels:
            self.event_level_combo.setCurrentText(previous)
        elif levels:
            self.event_level_combo.setCurrentIndex(len(levels) - 1)
        self.event_level_combo.blockSignals(False)

    def _request(self):
        response = combo_value(self.response_combo) or ""
        predictors = [name for name in self.predictors.checked_items() if name != response]
        if not predictors:
            raise ValueError("Choose at least one predictor.")
        return self.df, response, predictors, self.prior_scale.value(), combo_value(self.event_level_combo), self._sampling_kwargs()

    def make_job(self):
        df, response, predictors, prior_scale, event_level, sampling = self._request()
        return lambda token, progress: bayesian.bayesian_logistic_regression(
            df,
            response,
            predictors,
            prior_scale=prior_scale,
            event_level=event_level,
            **sampling,
        )

    def compute(self) -> AnalysisResult:
        df, response, predictors, prior_scale, event_level, sampling = self._request()
        return self.finish(
            bayesian.bayesian_logistic_regression(
                df,
                response,
                predictors,
                prior_scale=prior_scale,
                event_level=event_level,
                **sampling,
            )
        )


class BayesianTwoSampleDialog(_BayesianDialog):
    MAX_GROUP_LEVELS = 50

    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Bayesian Two-Sample Comparison", parent)
        self.add_label(
            "Requires the optional PyMC and ArviZ backend. Choose a grouping column and, when it has "
            "more than two levels, choose the two levels to compare."
        )
        numeric = numeric_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[-1] if numeric else None)
        self.group_combo = self.add_combo("Group", [])
        self.group_a_combo = self.add_combo("Group A", [])
        self.group_a_combo.setToolTip("First group level to compare when Group has more than two levels.")
        self.group_b_combo = self.add_combo("Group B", [])
        self.group_b_combo.setToolTip("Second group level to compare when Group has more than two levels.")
        self._form.setRowVisible(self.group_a_combo, False)
        self._form.setRowVisible(self.group_b_combo, False)
        self._improvement_form = self._form
        self.improvement_check = self.add_bool("Calculate probability of improvement", False)
        self.improvement_pct = self.add_float("Improvement threshold (% of baseline)", 10.0, 0.0, 10000.0, 2)
        self.improvement_pct.setToolTip(
            "Posterior probability that improvement exceeds this percentage of the baseline group mean."
        )
        self.improvement_direction_combo = self.add_combo(
            "Improvement direction",
            ["Group 2 over Group 1", "Group 1 over Group 2"],
            default="Group 2 over Group 1",
        )
        self.group_combo.currentIndexChanged.connect(self._sync_group_levels)
        self.group_a_combo.currentIndexChanged.connect(lambda *_args: self._group_level_changed("a"))
        self.group_b_combo.currentIndexChanged.connect(lambda *_args: self._group_level_changed("b"))
        self.response_combo.currentIndexChanged.connect(self._refresh_group_choices)
        self.improvement_check.toggled.connect(self._update_improvement_controls)
        self._refresh_group_choices()
        self._update_improvement_controls()
        self.add_page("Priors")
        self.prior_scale = self.add_float("Difference prior scale", 1.0, 0.001, 1000.0, 3)
        self.sigma_prior = self.add_float("Sigma prior scale", 1.0, 0.001, 1000.0, 3)
        self._sampling_page()

    def _update_improvement_controls(self, *_args) -> None:
        enabled = self.improvement_check.isChecked()
        for widget in (self.improvement_pct, self.improvement_direction_combo):
            widget.setEnabled(enabled)
            label = self._improvement_form.labelForField(widget)
            if label is not None:
                label.setEnabled(enabled)

    def _group_candidates(self) -> tuple[pl.DataFrame, list[str]]:
        frame = self.df
        response = combo_value(self.response_combo)
        scored: list[tuple[bool, int, int, str]] = []
        for position, column in enumerate(frame.columns):
            if column == response:
                continue
            try:
                levels = int(frame[column].n_unique())
            except Exception:
                continue
            if 2 <= levels <= self.MAX_GROUP_LEVELS:
                scored.append((dtypes.is_numeric(frame[column].dtype), levels, position, column))
        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return frame, [column for *_prefix, column in scored]

    def _refresh_group_choices(self, *_args) -> None:
        _frame, candidates = self._group_candidates()
        previous = combo_value(self.group_combo)
        selected = previous if previous in candidates else (candidates[0] if candidates else None)
        self.group_combo.blockSignals(True)
        self.group_combo.clear()
        for column in candidates:
            self.group_combo.addItem(column, column)
        if selected is not None:
            index = self.group_combo.findData(selected)
            if index >= 0:
                self.group_combo.setCurrentIndex(index)
        self.group_combo.blockSignals(False)
        self._sync_group_levels()

    def _group_levels(self, group: str | None = None, response: str | None = None) -> list[str]:
        group = group if group is not None else combo_value(self.group_combo)
        response = response if response is not None else combo_value(self.response_combo)
        if not group:
            return []
        try:
            frame = self.df
            if group not in frame.columns:
                return []
            columns = [group, response] if response and response in frame.columns else [group]
            subset = frame.select(columns)
            if response and response in subset.columns:
                subset = subset.with_columns(
                    pl.when(pl.col(response).cast(pl.Float64, strict=False).is_finite())
                    .then(pl.col(response).cast(pl.Float64, strict=False))
                    .otherwise(None)
                    .alias(response)
                )
            return sorted(subset.drop_nulls().get_column(group).cast(pl.Utf8).unique().to_list())
        except Exception:
            return []

    def _sync_group_levels(self, *_args) -> None:
        levels = self._group_levels()
        previous_a = combo_value(self.group_a_combo)
        previous_b = combo_value(self.group_b_combo)
        show_levels = len(levels) > 2
        self._improvement_form.setRowVisible(self.group_a_combo, show_levels)
        self._improvement_form.setRowVisible(self.group_b_combo, show_levels)
        for combo in (self.group_a_combo, self.group_b_combo):
            combo.blockSignals(True)
            combo.clear()
            for level in levels:
                combo.addItem(level, level)
            combo.blockSignals(False)
        if levels:
            selected_a = previous_a if previous_a in levels else levels[0]
            selected_b = previous_b if previous_b in levels else next(
                (level for level in levels if level != selected_a),
                levels[0],
            )
            if selected_b == selected_a:
                selected_b = next((level for level in levels if level != selected_a), selected_a)
            for combo, selected in ((self.group_a_combo, selected_a), (self.group_b_combo, selected_b)):
                index = combo.findData(selected)
                if index >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(index)
                    combo.blockSignals(False)
        self._sync_improvement_levels()

    def _group_level_changed(self, changed: str) -> None:
        levels = self._group_levels()
        if len(levels) < 2:
            self._sync_improvement_levels()
            return
        selected_a = combo_value(self.group_a_combo)
        selected_b = combo_value(self.group_b_combo)
        if selected_a == selected_b:
            target = self.group_b_combo if changed == "a" else self.group_a_combo
            replacement = next((level for level in levels if level != selected_a), None)
            if replacement is not None:
                index = target.findData(replacement)
                if index >= 0:
                    target.blockSignals(True)
                    target.setCurrentIndex(index)
                    target.blockSignals(False)
        self._sync_improvement_levels()

    def _comparison_levels(self) -> list[str]:
        levels = self._group_levels()
        if len(levels) <= 2:
            return levels
        selected_a = combo_value(self.group_a_combo)
        selected_b = combo_value(self.group_b_combo)
        if selected_a and selected_b and selected_a != selected_b:
            return sorted([selected_a, selected_b])
        return []

    def _analysis_frame(self, group: str, levels: list[str]) -> pl.DataFrame:
        frame = self.df
        try:
            return frame.filter(pl.col(group).cast(pl.Utf8).is_in(levels))
        except Exception:
            return frame

    def _set_group_levels(self, levels: list[str]) -> None:
        if len(levels) < 2:
            return
        for combo, selected in zip((self.group_a_combo, self.group_b_combo), levels[:2]):
            index = combo.findData(selected)
            if index < 0:
                index = combo.findText(str(selected))
            if index >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(index)
                combo.blockSignals(False)
        if combo_value(self.group_a_combo) == combo_value(self.group_b_combo):
            self._group_level_changed("a")

    def _sync_improvement_levels(self, *_args) -> None:
        levels = self._comparison_levels()
        selected = 1 if self._improvement_direction() == "group1" else 0
        self.improvement_direction_combo.blockSignals(True)
        self.improvement_direction_combo.clear()
        if len(levels) == 2:
            self.improvement_direction_combo.addItems(
                [f"{levels[1]} over {levels[0]}", f"{levels[0]} over {levels[1]}"]
            )
        else:
            self.improvement_direction_combo.addItems(["Group 2 over Group 1", "Group 1 over Group 2"])
        self.improvement_direction_combo.setCurrentIndex(selected)
        self.improvement_direction_combo.blockSignals(False)

    def _improvement_direction(self) -> str:
        return "group1" if self.improvement_direction_combo.currentIndex() == 1 else "group2"

    def apply_params(self, params: dict | None) -> None:
        params = dict(params or {})
        improvement_pct = params.pop("improvement_pct", None)
        improvement_direction = params.pop("improvement_direction", "group2")
        comparison_levels = params.pop("levels", None)
        response = params.pop("response", None)
        group = params.pop("group", None)
        self.improvement_check.setChecked(improvement_pct is not None)
        if improvement_pct is not None:
            self.improvement_pct.setValue(float(improvement_pct))
        direction = str(improvement_direction or "group2").strip().lower().replace("_", " ")
        group_one = direction in {"group1", "group 1", "first", "1"} or "group 1 over group 2" in direction
        if response is not None:
            index = self.response_combo.findData(response)
            if index < 0:
                index = self.response_combo.findText(str(response))
            if index >= 0:
                self.response_combo.blockSignals(True)
                self.response_combo.setCurrentIndex(index)
                self.response_combo.blockSignals(False)
        self._refresh_group_choices()
        if group is not None:
            index = self.group_combo.findData(group)
            if index < 0:
                index = self.group_combo.findText(str(group))
            if index >= 0:
                self.group_combo.setCurrentIndex(index)
        if isinstance(comparison_levels, (list, tuple)):
            self._set_group_levels([str(level) for level in comparison_levels if level is not None])
        super().apply_params(params)
        self._sync_improvement_levels()
        self.improvement_direction_combo.setCurrentIndex(1 if group_one else 0)
        self._update_improvement_controls()

    def _request(self):
        response = combo_value(self.response_combo) or ""
        group = combo_value(self.group_combo) or ""
        if not group:
            raise ValueError("Choose a grouping column.")
        if group == response:
            raise ValueError("The group column must be different from the response.")
        levels = self._comparison_levels()
        if len(levels) != 2:
            raise ValueError("Choose two different levels from the grouping column.")
        enabled = self.improvement_check.isChecked()
        return (
            self._analysis_frame(group, levels),
            response,
            group,
            self.prior_scale.value(),
            self.sigma_prior.value(),
            self.improvement_pct.value() if enabled else None,
            self._improvement_direction(),
            self._sampling_kwargs(),
        )

    def make_job(self):
        df, response, group, prior_scale, sigma_prior, improvement_pct, improvement_direction, sampling = self._request()
        return lambda token, progress: bayesian.bayesian_two_sample(
            df,
            response,
            group,
            prior_scale=prior_scale,
            sigma_prior=sigma_prior,
            improvement_pct=improvement_pct,
            improvement_direction=improvement_direction,
            **sampling,
        )

    def compute(self) -> AnalysisResult:
        df, response, group, prior_scale, sigma_prior, improvement_pct, improvement_direction, sampling = self._request()
        return self.finish(
            bayesian.bayesian_two_sample(
                df,
                response,
                group,
                prior_scale=prior_scale,
                sigma_prior=sigma_prior,
                improvement_pct=improvement_pct,
                improvement_direction=improvement_direction,
                **sampling,
            )
        )


class BayesianANOVADialog(_BayesianDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Bayesian One-Way ANOVA", parent)
        self.add_label("Requires the optional PyMC and ArviZ backend. Group effects are deviations from the overall mean.")
        numeric = numeric_columns(table)
        groups = low_cardinality_columns(table)
        self.response_combo = self.add_combo("Response", numeric, default=numeric[-1] if numeric else None)
        self.factor_combo = self.add_combo("Factor", groups, default=groups[0] if groups else None)
        self.add_page("Priors")
        self.prior_scale = self.add_float("Group-effect prior scale", 1.0, 0.001, 1000.0, 3)
        self.sigma_prior = self.add_float("Sigma prior scale", 1.0, 0.001, 1000.0, 3)
        self._sampling_page()

    def _request(self):
        response = combo_value(self.response_combo) or ""
        factor = combo_value(self.factor_combo) or ""
        if not factor:
            raise ValueError("Choose a factor column.")
        if factor == response:
            raise ValueError("The factor column must be different from the response.")
        return self.df, response, factor, self.prior_scale.value(), self.sigma_prior.value(), self._sampling_kwargs()

    def make_job(self):
        df, response, factor, prior_scale, sigma_prior, sampling = self._request()
        return lambda token, progress: bayesian.bayesian_oneway_anova(
            df,
            response,
            factor,
            prior_scale=prior_scale,
            sigma_prior=sigma_prior,
            **sampling,
        )

    def compute(self) -> AnalysisResult:
        df, response, factor, prior_scale, sigma_prior, sampling = self._request()
        return self.finish(
            bayesian.bayesian_oneway_anova(
                df,
                response,
                factor,
                prior_scale=prior_scale,
                sigma_prior=sigma_prior,
                **sampling,
            )
        )


class BayesianHierarchicalRegressionDialog(_BayesianDialog):
    def __init__(self, table: DataTable, parent=None) -> None:
        super().__init__(table, "Bayesian Hierarchical Regression", parent)
        self.add_label(
            "Requires the optional PyMC and ArviZ backend. Group effects are partially pooled around the "
            "overall intercept; each group needs at least two complete observations."
        )
        numeric = numeric_columns(table)
        groups = low_cardinality_columns(table)
        response_default = numeric[-1] if numeric else None
        group_default = groups[0] if groups else None
        self.response_combo = self.add_combo("Response", numeric, default=response_default)
        predictor_columns = [column for column in numeric if column not in {response_default, group_default}]
        default = predictor_columns[: min(3, len(predictor_columns))]
        self.predictors = self.add_multi("Predictors", numeric, default or predictor_columns[:3])
        self.group_combo = self.add_combo("Group", groups, default=group_default)
        self.group_combo.setToolTip("Grouping column for random intercepts (and optional random slopes).")
        self.random_slope = self.add_bool("Random slopes for predictors", False)
        self.random_slope.setToolTip("Let each group have its own predictor slopes, partially pooled around the overall effect.")
        self.add_page("Priors")
        self.prior_scale = self.add_float("Coefficient prior SD", 2.5, 0.001, 1000.0, 3)
        self.group_prior_scale = self.add_float("Group prior scale", 1.0, 0.001, 1000.0, 3)
        self.sigma_prior = self.add_float("Residual sigma prior", 1.0, 0.001, 1000.0, 3)
        self._sampling_page()

    def _request(self):
        response = combo_value(self.response_combo) or ""
        group = combo_value(self.group_combo) or ""
        if not group:
            raise ValueError("Choose a grouping column.")
        if group == response:
            raise ValueError("The grouping column must be different from the response.")
        predictors = [
            name for name in self.predictors.checked_items() if name not in {response, group}
        ]
        if not predictors:
            raise ValueError("Choose at least one predictor.")
        return (
            self.df,
            response,
            predictors,
            group,
            self.random_slope.isChecked(),
            self.prior_scale.value(),
            self.group_prior_scale.value(),
            self.sigma_prior.value(),
            self._sampling_kwargs(),
        )

    def make_job(self):
        df, response, predictors, group, random_slope, prior_scale, group_prior_scale, sigma_prior, sampling = self._request()
        return lambda token, progress: bayesian.bayesian_hierarchical_regression(
            df,
            response,
            predictors,
            group,
            random_slope=random_slope,
            prior_scale=prior_scale,
            group_prior_scale=group_prior_scale,
            sigma_prior=sigma_prior,
            **sampling,
        )

    def compute(self) -> AnalysisResult:
        df, response, predictors, group, random_slope, prior_scale, group_prior_scale, sigma_prior, sampling = self._request()
        return self.finish(
            bayesian.bayesian_hierarchical_regression(
                df,
                response,
                predictors,
                group,
                random_slope=random_slope,
                prior_scale=prior_scale,
                group_prior_scale=group_prior_scale,
                sigma_prior=sigma_prior,
                **sampling,
            )
        )
