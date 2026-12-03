"""Deterministic, fictional customers for the public ChurnIQ demo."""

import numpy as np
import pandas as pd


def make_demo_dataset():
    rng = np.random.default_rng(42)
    size = 240
    inactive_days = rng.integers(0, 45, size=size)
    support_tickets = rng.integers(0, 8, size=size)
    monthly_sessions = rng.integers(1, 50, size=size)
    behavior = inactive_days + 2 * support_tickets - 0.5 * monthly_sessions
    churned = behavior + rng.normal(0, 10, size=size) > 24
    return pd.DataFrame({
        "customer_id": np.arange(1, size + 1),
        "inactive_days": inactive_days,
        "support_tickets": support_tickets,
        "monthly_sessions": monthly_sessions,
        "subscription_plan": rng.choice(["Basic", "Plus", "Pro"], size=size),
        "churned": np.where(churned, "Yes", "No"),
    })
