"""Define the prediction window and build independent evaluation splits."""

from dataclasses import dataclass
from datetime import date
from numbers import Integral

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)


RANDOM_SEED = 42
VALIDATION_FOLDS = 3
HOLDOUT_FRACTION = 0.20
MAX_HORIZON_DAYS = 365


class DatasetPreparationError(ValueError):
    """A validation error suitable for display in the workspace."""


@dataclass(frozen=True)
class TrainingContract:
    observation_column: str | None = None
    snapshot_cutoff: date | None = None
    horizon_days: int | None = None
    labels_through: date | None = None
    confirmed: bool = False
    verified_label_horizon_days: int | None = None

    def observation_dates(self, data):
        if self.horizon_days is not None and (
            isinstance(self.horizon_days, bool)
            or not isinstance(self.horizon_days, Integral)
            or not 1 <= self.horizon_days <= MAX_HORIZON_DAYS
        ):
            raise DatasetPreparationError("Choose a prediction horizon from 1 to 365 days.")
        if self.observation_column and self.snapshot_cutoff is not None:
            raise DatasetPreparationError("Choose either a cutoff column or one shared cutoff.")

        dated = self.observation_column is not None or self.snapshot_cutoff is not None
        if dated and (self.horizon_days is None or self.labels_through is None):
            raise DatasetPreparationError("Set the horizon and the date through which labels are complete.")
        if self.horizon_days is not None:
            if not isinstance(self.verified_label_horizon_days, Integral) or (
                isinstance(self.verified_label_horizon_days, bool)
                or self.verified_label_horizon_days != self.horizon_days
            ):
                raise DatasetPreparationError(
                    "The source label horizon must match the requested prediction horizon. "
                    "Verify the label definition or regenerate the labels for that window."
                )
            if not self.confirmed:
                raise DatasetPreparationError("Verify the selected label and cutoff before training for this horizon.")
        if not dated:
            if self.labels_through is not None:
                raise DatasetPreparationError("Choose an observation cutoff before setting label coverage.")
            return None

        if self.observation_column is None:
            return pd.Series(pd.Timestamp(self.snapshot_cutoff), index=data.index)
        values = data[self.observation_column]
        if pd.api.types.is_datetime64_any_dtype(values):
            dates = pd.to_datetime(values, utc=True).dt.tz_localize(None).dt.normalize()
        else:
            text = values.astype("string").str.strip()
            iso_dates = text.where(text.str.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"))
            dates = pd.to_datetime(iso_dates, format="%Y-%m-%d", errors="coerce")
        if dates.isna().any():
            raise DatasetPreparationError("Every labeled row needs a valid observation date (YYYY-MM-DD).")
        return dates


def _check_classes(y, partitions, name):
    if any(y.iloc[indices].nunique() != 2 for indices in partitions):
        raise DatasetPreparationError(
            f"The {name} needs both churn classes on each side. "
            "Use more labeled customers or dates that support the selected validation strategy."
        )


def _temporal_split(observations, dates, earlier, later, days, groups):
    first_later = dates[later[0]]
    train = observations.isin(dates[earlier]) & (
        observations + pd.Timedelta(days=days) < first_later
    )
    test = observations.isin(dates[later])
    if groups is not None:
        train &= ~groups.isin(groups[test])
    return np.flatnonzero(train), np.flatnonzero(test)


def _time_holdout(observations, groups, horizon_days):
    dates = observations.sort_values().unique()
    test_count = max(1, int(np.ceil(len(dates) * HOLDOUT_FRACTION)))
    if len(dates) < VALIDATION_FOLDS + 2:
        raise DatasetPreparationError("Provide more distinct cutoff dates for chronological validation.")
    indices = np.arange(len(dates))
    return _temporal_split(
        observations, dates, indices[:-test_count], indices[-test_count:], horizon_days, groups,
    )


def _time_folds(observations, groups, horizon_days):
    dates = observations.sort_values().unique()
    if len(dates) <= VALIDATION_FOLDS:
        raise DatasetPreparationError("Provide more development cutoff dates after the holdout gap.")
    for earlier, later in TimeSeriesSplit(n_splits=VALIDATION_FOLDS).split(dates):
        yield _temporal_split(observations, dates, earlier, later, horizon_days, groups)


def evaluation_splits(y, observations, groups, horizon_days):
    """Return positions in the eligible data and folds relative to development rows."""
    positions = np.arange(len(y))
    if observations is not None and observations.nunique() > 1:
        strategy = "chronological"
        development, test = _time_holdout(observations, groups, horizon_days)
        excluded = len(y) - len(development) - len(test)
        folds = _time_folds(
            observations.iloc[development],
            groups.iloc[development] if groups is not None else None,
            horizon_days,
        )
    elif groups is not None and groups.duplicated().any():
        strategy = "customer-grouped"
        if len(set(groups)) < 5:
            raise DatasetPreparationError("Grouped validation needs at least five different customers.")
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        development, test = next(outer.split(positions, y, groups))
        inner = StratifiedGroupKFold(
            n_splits=VALIDATION_FOLDS, shuffle=True, random_state=RANDOM_SEED,
        )
        folds = inner.split(positions[development], y.iloc[development], groups.iloc[development])
        excluded = 0
    else:
        strategy = "stratified"
        development, test = train_test_split(
            positions, test_size=HOLDOUT_FRACTION, stratify=y, random_state=RANDOM_SEED,
        )
        inner = StratifiedKFold(n_splits=VALIDATION_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        folds = inner.split(positions[development], y.iloc[development])
        excluded = 0

    _check_classes(y, (development, test), "holdout split")
    validated = []
    development_labels = y.iloc[development]
    if development_labels.value_counts().min() < VALIDATION_FOLDS:
        raise DatasetPreparationError("The development data needs at least three rows of each churn class.")
    for train, validation in folds:
        _check_classes(development_labels, (train, validation), "development fold")
        validated.append((train, validation))
    return strategy, development, test, tuple(validated), excluded
