from dataclasses import replace
from datetime import date
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data_preprocessor import build_preprocessor, prepare_training_data
from src.demo_data import DEMO_CUTOFF_COLUMN, DEMO_HORIZON_DAYS, DEMO_LABELS_THROUGH, make_demo_dataset
from src.model_training import reliability_table, scoring_eligibility, select_threshold, train_models
from src.training_contract import DatasetPreparationError, TrainingContract


def mapping(contract=None):
    return {
        "customer_id": "customer_id",
        "churn_target": "churned",
        "positive_label": "Yes",
        "features": ["inactive_days", "support_tickets", "subscription_plan"],
        "training_contract": contract or TrainingContract(),
    }


def time_fixture():
    first = date(2024, 1, 1)
    cutoffs = pd.date_range(first, periods=20, freq="15D")
    cohort_size = 40
    dates = np.repeat(cutoffs.strftime("%Y-%m-%d"), cohort_size)
    n = len(dates)
    rng = np.random.default_rng(4)
    inactive_days = np.tile(np.arange(cohort_size), len(cutoffs)) + rng.normal(0, 0.1, n)
    days_to_churn = np.where(inactive_days >= 19.5, rng.integers(1, 21, n), 0)
    y = (days_to_churn > 0) & (days_to_churn <= 20)
    data = pd.DataFrame({
        "customer_id": np.arange(n),
        "observation_date": dates,
        "inactive_days": inactive_days,
        "support_tickets": rng.integers(1, 8, n),
        "subscription_plan": np.where(np.arange(n) % 3, "Standard", "Plus"),
        "days_to_churn_event": days_to_churn,
        "churned": np.where(y, "Yes", "No"),
    })
    contract = TrainingContract(
        observation_column="observation_date", horizon_days=20,
        labels_through=(cutoffs[-1] + pd.Timedelta(days=20)).date(), confirmed=True,
        verified_label_horizon_days=20,
    )
    return data, contract


class TrainingContractTests(unittest.TestCase):
    def test_stratified_holdout_and_development_folds(self):
        prepared = prepare_training_data(make_demo_dataset(), mapping())
        self.assertEqual(prepared["strategy"], "stratified")
        self.assertEqual((len(prepared["X_train"]), len(prepared["X_test"])), (192, 48))
        self.assertTrue(prepared["X_train"].index.intersection(prepared["X_test"].index).empty)
        validated = []
        for fit, valid in prepared["cv_folds"]:
            self.assertFalse(set(fit) & set(valid))
            self.assertEqual(set(prepared["y_train"].iloc[fit]), {0, 1})
            self.assertEqual(set(prepared["y_train"].iloc[valid]), {0, 1})
            validated.extend(valid)
        self.assertEqual(sorted(validated), list(range(192)))

    def test_grouped_stratification_keeps_customers_disjoint(self):
        data = make_demo_dataset()
        data["customer_id"] = data["customer_id"].floordiv(3)
        prepared = prepare_training_data(data, mapping())
        self.assertEqual(prepared["strategy"], "customer-grouped")
        self.assertFalse(set(prepared["groups_train"]) & set(prepared["groups_test"]))
        for fit, valid in prepared["cv_folds"]:
            groups = prepared["groups_train"]
            self.assertFalse(set(groups.iloc[fit]) & set(groups.iloc[valid]))
            self.assertEqual(set(prepared["y_train"].iloc[valid]), {0, 1})

    def test_chronological_split_purges_overlapping_windows_and_customers(self):
        data, contract = time_fixture()
        data.loc[0, "customer_id"] = data.loc[len(data) - 1, "customer_id"]
        data.loc[1, "customer_id"] = data.loc[6 * 40 + 1, "customer_id"]
        prepared = prepare_training_data(data, mapping(contract))
        self.assertEqual(prepared["strategy"], "chronological")
        dates = prepared["observations_train"]
        horizon = pd.Timedelta(days=contract.horizon_days)
        self.assertLess(dates.max() + horizon, prepared["observations_test"].min())
        self.assertGreater(prepared["holdout_gap_removed"], 40)
        self.assertFalse(set(prepared["groups_train"]) & set(prepared["groups_test"]))
        for fit, valid in prepared["cv_folds"]:
            self.assertLess(dates.iloc[fit].max() + horizon, dates.iloc[valid].min())
            groups = prepared["groups_train"]
            self.assertFalse(set(groups.iloc[fit]) & set(groups.iloc[valid]))

    def test_observations_with_incomplete_followup_are_excluded(self):
        data, contract = time_fixture()
        earlier = replace(contract, labels_through=contract.labels_through - pd.Timedelta(days=1))
        data.loc[data.index[-1], "churned"] = "Yes"
        prepared = prepare_training_data(data, mapping(earlier))
        self.assertEqual(prepared["immature_rows_removed"], 40)
        self.assertEqual(prepared["observations_test"].max().date(), date(2024, 9, 27))

    def test_incomplete_and_invalid_dated_contracts_fail(self):
        data, contract = time_fixture()
        for update, expected in (
            ({"horizon_days": None}, "horizon"),
            ({"horizon_days": 366}, "1 to 365"),
            ({"labels_through": None}, "complete"),
            ({"snapshot_cutoff": date(2024, 1, 1)}, "either"),
        ):
            with self.subTest(update=update), self.assertRaisesRegex(DatasetPreparationError, expected):
                prepare_training_data(data, mapping(replace(contract, **update)))
        data.loc[0, "observation_date"] = "03/02/2024"
        with self.assertRaisesRegex(DatasetPreparationError, "valid observation date"):
            prepare_training_data(data, mapping(contract))

    def test_horizon_change_requires_labels_with_matching_horizon_and_fresh_confirmation(self):
        data, verified = time_fixture()
        wrong_window = replace(verified, horizon_days=15)
        with self.assertRaisesRegex(DatasetPreparationError, "source label horizon must match"):
            prepare_training_data(data, mapping(wrong_window))

        unconfirmed = replace(wrong_window, verified_label_horizon_days=15, confirmed=False)
        with self.assertRaisesRegex(DatasetPreparationError, "Verify the selected label"):
            prepare_training_data(data, mapping(unconfirmed))

        # Regenerate a shorter-horizon label from a simulated event offset.
        days_to_churn = data["days_to_churn_event"]
        regenerated = data.assign(churned=np.where((days_to_churn > 0) & (days_to_churn <= 15), "Yes", "No"))
        self.assertFalse(data["churned"].equals(regenerated["churned"]))
        prepared = prepare_training_data(regenerated, mapping(replace(unconfirmed, confirmed=True)))
        self.assertEqual(prepared["contract"].horizon_days, 15)

    def test_temporal_validation_fails_with_an_infeasible_gap_and_does_not_fall_back(self):
        data, contract = time_fixture()
        contract = replace(contract, horizon_days=180, labels_through=date(2026, 12, 31), verified_label_horizon_days=180)
        with self.assertRaisesRegex(DatasetPreparationError, "cutoff dates|both churn classes"):
            prepare_training_data(data, mapping(contract))

    def test_known_outcome_and_role_columns_are_blocked(self):
        data, contract = time_fixture()
        for column in ("churned", "customer_id", "observation_date", "status_after_observation", "churn_prob"):
            selected = mapping(contract)
            selected["features"].append(column)
            with self.subTest(column=column), self.assertRaisesRegex(DatasetPreparationError, "outcome"):
                prepare_training_data(data.assign(status_after_observation=1, churn_prob=1), selected)

    def test_one_shared_cutoff_remains_stratified(self):
        contract = TrainingContract(
            snapshot_cutoff=date(2024, 1, 1), horizon_days=30, labels_through=date(2024, 2, 1),
            confirmed=True, verified_label_horizon_days=30,
        )
        self.assertEqual(prepare_training_data(make_demo_dataset(), mapping(contract))["strategy"], "stratified")


class FoldAndEvaluationTests(unittest.TestCase):
    def test_feature_selection_and_types_use_only_fit_rows(self):
        y = np.tile([0, 1], 20)
        rows = pd.DataFrame({
            "usage": np.linspace(1, 40, 40).astype(object),
            "tier": np.resize(["A", "B", "C", "D"], 40),
            "arbitrary_proxy": np.where(y, "X", "Z"),
            "late_field": [None] * 40,
        })
        rows.loc[39, "usage"] = "late text"
        rows.loc[39, "late_field"] = "appears later"
        fitted = build_preprocessor().fit(rows.iloc[:30], y[:30])
        self.assertEqual(fitted.numeric_, ["usage"])
        self.assertIn("arbitrary_proxy", fitted.dropped_)
        self.assertIn("late_field", fitted.dropped_)
        self.assertEqual(fitted.transform(rows.iloc[30:]).shape[0], 10)

    def test_threshold_uses_f1_and_picks_higher_threshold_on_ties(self):
        labels = [1, 0, 0, 1]
        threshold, f1 = select_threshold(labels, [0.9, 0.8, 0.7, 0.6])
        self.assertAlmostEqual(threshold, 0.9)
        self.assertAlmostEqual(f1, 2 / 3)
        self.assertEqual(select_threshold([0, 1, 0, 1], [0.1, 0.65, 0.6, 0.8]), (0.65, 1.0))

    def test_probability_reliability_bins_preserve_counts_and_boundaries(self):
        table = reliability_table([0, 1, 0, 1], [0, 0.1, 0.85, 1])
        self.assertEqual(table["Records"].tolist(), [2, 2])
        np.testing.assert_allclose(table["Observed churn rate"], [0.5, 0.5])
        np.testing.assert_allclose(table["Average score"], [0.05, 0.925])

    def test_holdout_changes_do_not_change_model_choice_threshold_or_fitted_schema(self):
        data, contract = time_fixture()
        prepared = prepare_training_data(data, mapping(contract))
        original_fit = Pipeline.fit
        original_threshold = select_threshold
        held_out_indices = set(prepared["X_test"].index)
        fitting_indices = []

        def track_fit(pipeline, X, y=None, **kwargs):
            if "model" in pipeline.named_steps:
                fitting_indices.append(set(X.index))
                self.assertTrue(held_out_indices.isdisjoint(X.index))
            return original_fit(pipeline, X, y, **kwargs)

        with (
            patch.object(Pipeline, "fit", track_fit),
            patch("src.model_training.select_threshold", wraps=original_threshold) as threshold_call,
        ):
            reference = train_models(prepared)
        self.assertEqual(len(fitting_indices), 3 * len(prepared["cv_folds"]) + 1)
        threshold_call.assert_called_once()
        labels, _ = threshold_call.call_args.args
        expected_valid = sorted(pos for _, valid in prepared["cv_folds"] for pos in valid)
        pd.testing.assert_series_equal(labels, prepared["y_train"].iloc[expected_valid])
        np.testing.assert_array_equal(
            reference["probabilities"], reference["best_model"].predict_proba(prepared["X_test"])[:, 1],
        )
        self.assertEqual(reference["metadata"]["probability_calibration"], {
            "fitted": False, "assessment_data": "holdout",
        })
        changed = prepared.copy()
        changed["X_test"] = prepared["X_test"].assign(inactive_days="-999", subscription_plan="unseen")
        changed["y_test"] = 1 - prepared["y_test"]
        outcome = train_models(changed)
        self.assertEqual(reference["best_model_name"], outcome["best_model_name"])
        self.assertEqual(reference["threshold"], outcome["threshold"])
        self.assertEqual(reference["metadata"]["features"], outcome["metadata"]["features"])
        pd.testing.assert_frame_equal(reference["comparison"], outcome["comparison"])
        self.assertNotEqual(reference["metrics"]["average_precision"], outcome["metrics"]["average_precision"])
        self.assertEqual(set(reference["comparison"]["Model"]), {"Logistic Regression", "Random Forest", "XGBoost"})
        self.assertTrue(reference["metadata"]["scoring_eligibility"]["eligible"])
        self.assertAlmostEqual(reference["baseline"]["training_prevalence"], prepared["y_train"].mean())
        self.assertEqual(reference["confusion_matrix"].sum(), len(prepared["y_test"]))
        self.assertEqual(reference["calibration"]["Records"].sum(), len(prepared["y_test"]))
        self.assertLess(reference["metrics"]["brier"], reference["baseline"]["brier"])
        json.dumps(reference["metadata"], allow_nan=False)

    def test_eligibility_gate_blocks_weak_or_undersupported_models(self):
        prepared = {
            "synthetic": False, "contract": TrainingContract(confirmed=True),
            "strategy": "chronological", "customer_id": "customer_id",
        }
        support = {"0": 25, "1": 25}
        comparison = {"CV AP gain": 0.10}
        strong = {"average_precision": 0.7, "brier": 0.17, "recall": 0.5, "precision": 0.65}
        baseline = {"average_precision": 0.5, "brier": 0.25}
        self.assertTrue(scoring_eligibility(prepared, support, support, comparison, strong, baseline)["eligible"])
        self.assertFalse(scoring_eligibility(
            prepared, support, {"0": 25, "1": 19}, comparison, strong, baseline,
        )["eligible"])
        self.assertFalse(scoring_eligibility(
            prepared, support, support, comparison, {**strong, "average_precision": 0.51}, baseline,
        )["eligible"])
        self.assertFalse(scoring_eligibility(
            prepared, support, support, comparison, {**strong, "brier": 0.25}, baseline,
        )["eligible"])
        self.assertFalse(scoring_eligibility(
            prepared, support, support, comparison, {**strong, "recall": 0}, baseline,
        )["eligible"])

    def test_random_labels_fail_operational_scoring_even_with_sufficient_support(self):
        data, contract = time_fixture()
        rng = np.random.default_rng(418)
        random_events = rng.choice([0, 10], len(data))
        data["days_to_churn_event"] = random_events
        data["churned"] = np.where(random_events == 0, "No", "Yes")
        results = train_models(prepare_training_data(data, mapping(contract)))
        metadata = results["metadata"]
        partition = metadata["validation"]
        self.assertGreaterEqual(min(partition["validation_customers_by_class"].values()), 20)
        self.assertGreaterEqual(min(partition["holdout_customers_by_class"].values()), 20)
        self.assertFalse(metadata["scoring_eligibility"]["eligible"])
        self.assertTrue(any("Average precision" in reason for reason in metadata["scoring_eligibility"]["reasons"]))

    def test_demo_records_stay_ineligible_even_with_attestation(self):
        contract = TrainingContract(
            observation_column=DEMO_CUTOFF_COLUMN, horizon_days=DEMO_HORIZON_DAYS,
            labels_through=DEMO_LABELS_THROUGH, confirmed=True,
            verified_label_horizon_days=DEMO_HORIZON_DAYS,
        )
        prepared = prepare_training_data(make_demo_dataset(), {**mapping(contract), "synthetic": True})
        results = train_models(prepared)
        self.assertFalse(results["metadata"]["scoring_eligibility"]["eligible"])
        self.assertEqual(results["metadata"]["scoring_eligibility"]["reasons"], [
            "Built-in synthetic data supports demonstration only.",
        ])

    def test_builtin_labels_cannot_be_attested_for_another_horizon(self):
        contract = TrainingContract(
            observation_column=DEMO_CUTOFF_COLUMN, horizon_days=15,
            labels_through=DEMO_LABELS_THROUGH, confirmed=True, verified_label_horizon_days=15,
        )
        with self.assertRaisesRegex(DatasetPreparationError, "original 30-day window"):
            prepare_training_data(make_demo_dataset(), {**mapping(contract), "synthetic": True})
