import os
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from dashboard import dataset_workspace as workspace
from src.analytics import calculate_overview, prepare_analytics_data
from src.column_mapper import suggest_columns, suggest_features
from src.data_preprocessor import DatasetPreparationError, build_preprocessor, prepare_training_data
from src.data_validator import validate_dataset
from src.demo_data import make_demo_dataset


APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def predictive_mapping():
    return {
        "customer_id": "customer_id",
        "churn_target": "churned",
        "positive_label": "Yes",
        "features": ["inactive_days", "support_tickets", "subscription_plan"],
        "mode": "predictive",
    }


class AnalyticsTests(unittest.TestCase):
    def test_validation_reports_duplicates_and_missing_values(self):
        report = validate_dataset(pd.DataFrame({"usage": [1, 1, None], "plan": ["Pro", "Pro", "Plus"]}))
        self.assertEqual(report["total_rows"], 3)
        self.assertEqual(report["missing_values"], 1)
        self.assertEqual(report["duplicate_rows"], 1)
        self.assertEqual(report["numeric_columns"], ["usage"])

    def test_column_mapping_suggests_roles_and_omits_identifiers(self):
        data = make_demo_dataset().assign(email="sample@example.test")
        roles = suggest_columns(data)
        self.assertEqual(roles, {"customer_id": "customer_id", "churn_target": "churned"})
        features = suggest_features(data, roles["customer_id"], roles["churn_target"])
        self.assertIn("subscription_plan", features)
        self.assertTrue({"customer_id", "churned", "email"}.isdisjoint(features))

    def test_analytics_distinguishes_unlabeled_and_historical_data(self):
        data = make_demo_dataset()
        mapping = predictive_mapping()
        overview = calculate_overview(prepare_analytics_data(data, mapping))
        self.assertEqual(overview["churned"], int(data["churned"].eq("Yes").sum()))
        mapping.update(churn_target=None, positive_label=None, mode="analytical")
        self.assertEqual(calculate_overview(prepare_analytics_data(data, mapping)), {"total_records": 240})

    def test_preprocessing_builds_disjoint_splits_and_transforms(self):
        prepared = prepare_training_data(make_demo_dataset(), predictive_mapping())
        train, test = prepared["X_train"], prepared["X_test"]
        self.assertEqual((len(train), len(test)), (192, 48))
        self.assertTrue(train.index.intersection(test.index).empty)
        transformed = build_preprocessor(train).fit(train).transform(test)
        self.assertEqual(transformed.shape[0], len(test))

    def test_preprocessing_rejects_repeated_customer_ids(self):
        data = make_demo_dataset()
        data.loc[1, "customer_id"] = data.loc[0, "customer_id"]
        with self.assertRaisesRegex(DatasetPreparationError, "Repeated customer IDs"):
            prepare_training_data(data, predictive_mapping())


class WorkspaceTests(unittest.TestCase):
    def open_workspace(self, *, address="0.0.0.0", flag="0"):
        get_option = st.get_option
        self.enterContext(patch.object(st, "get_option", side_effect=lambda key: (
            address if key == "server.address" else get_option(key)
        )))
        with patch.dict(os.environ, {"CHURNIQ_LOCAL_UPLOADS": flag}):
            app = AppTest.from_file(str(APP), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertIn("ChurnIQ", [title.value for title in app.title])
            app.sidebar.radio[0].set_value("Dataset Workspace").run()
        self.assertFalse(app.exception)
        return app

    def select_label(self, app):
        label = next(widget for widget in app.selectbox if widget.label.startswith("Which value"))
        label.set_value("Yes").run()
        self.assertFalse(app.exception)

    def test_public_demo_is_available_without_uploader(self):
        with patch.dict(os.environ, {"CHURNIQ_LOCAL_UPLOADS": "0"}):
            app = self.open_workspace()
            self.assertFalse(app.file_uploader)
            self.assertIn("Dataset Workspace", [title.value for title in app.title])
            self.select_label(app)
            self.assertTrue(app.get("plotly_chart"))
            next(widget for widget in app.button if widget.label.startswith("Train and")).click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("model_results", app.session_state)
            self.assertEqual(len(app.session_state["model_results"]["comparison"]), 3)

    def test_flag_does_not_enable_uploads_on_public_address(self):
        app = self.open_workspace(flag="1")
        self.assertFalse(app.file_uploader)

    def test_loopback_without_flag_does_not_enable_uploads(self):
        app = self.open_workspace(address="127.0.0.1")
        self.assertFalse(app.file_uploader)

    def test_reruns_reuse_processing_and_invalid_replacement_clears_state(self):
        with (
            patch.dict(os.environ, {"CHURNIQ_LOCAL_UPLOADS": "1"}),
            patch.object(workspace, "load_dataset", wraps=workspace.load_dataset) as loader,
            patch.object(workspace, "validate_dataset", wraps=workspace.validate_dataset) as validate,
            patch.object(workspace, "prepare_training_data", wraps=workspace.prepare_training_data) as prepare,
            patch.object(workspace, "prepare_analytics_data", wraps=workspace.prepare_analytics_data) as analyze,
        ):
            app = self.open_workspace(address="127.0.0.1", flag="1")
            app.file_uploader[0].upload("demo.csv", make_demo_dataset().to_csv(index=False).encode()).run()
            self.select_label(app)
            next(widget for widget in app.selectbox if widget.label == "Select a numerical feature").set_value(
                "support_tickets"
            ).run()
            self.assertEqual((loader.call_count, validate.call_count, prepare.call_count, analyze.call_count), (1, 1, 1, 1))
            key = app.session_state[workspace.DATASET_STATE]["key"]
            app.session_state["model_results"] = {"synthetic": True}
            app.file_uploader[0].clear().upload("bad.csv", b"usage,usage\n1,2\n").run()
            self.assertFalse(app.exception)
            self.assertIn("duplicate", app.error[0].value)
            self.assertNotIn("model_results", app.session_state)
            self.assertNotIn(f"{key}_customer_id", app.session_state)
            self.assertNotIn("df", app.session_state[workspace.DATASET_STATE])
            app.run()
            self.assertEqual(loader.call_count, 2)

    def test_valid_replacement_and_removal_clear_state(self):
        with patch.dict(os.environ, {"CHURNIQ_LOCAL_UPLOADS": "1"}):
            app = self.open_workspace(address="127.0.0.1", flag="1")
            upload = app.file_uploader[0]
            upload.upload("first.csv", b"usage\n1\n2\n").run()
            old_key = app.session_state[workspace.DATASET_STATE]["key"]
            app.session_state["model_signature"] = "old"
            app.file_uploader[0].clear().upload("second.csv", b"usage\n3\n4\n").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertNotIn("model_signature", app.session_state)
            self.assertNotIn(f"{old_key}_customer_id", app.session_state)
            self.assertEqual(app.session_state[workspace.DATASET_STATE]["df"]["usage"].tolist(), [3, 4])
            app.session_state["model_results"] = {"synthetic": True}
            app.file_uploader[0].clear().run()
            self.assertFalse(app.exception)
            self.assertNotIn(workspace.DATASET_STATE, app.session_state)
            self.assertNotIn("model_results", app.session_state)

    def test_leaving_workspace_clears_demo_state(self):
        app = self.open_workspace()
        self.assertIn(workspace.DATASET_STATE, app.session_state)
        app.sidebar.radio[0].set_value("Home").run()
        self.assertFalse(app.exception)
        self.assertNotIn(workspace.DATASET_STATE, app.session_state)
