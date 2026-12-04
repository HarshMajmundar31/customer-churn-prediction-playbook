
import re


COLUMN_ALIASES = {

    "customer_id": [
        "customer_id",
        "customerid",
        "user_id",
        "userid",
        "client_id",
        "clientid",
        "account_id",
        "subscriber_id",
        "member_id",
        "id"
    ],

    "churn_target": [
        "churn",
        "churned",
        "is_churned",
        "churn_status",
        "exited",
        "attrition",
        "attrition_flag",
        "cancelled",
        "canceled",
        "is_cancelled",
        "is_canceled"
    ]
}


def normalize_column(column):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(column).lower()
    )


def suggest_columns(df):

    suggestions = {}

    for role, aliases in COLUMN_ALIASES.items():

        normalized_aliases = [
            normalize_column(alias)
            for alias in aliases
        ]

        suggestions[role] = next(
            (
                column
                for column in df.columns
                if normalize_column(column)
                in normalized_aliases
            ),
            None
        )

    return suggestions


def suggest_features(df, customer_id, churn_target, *, unique_counts=None):

    excluded_columns = {
        customer_id,
        churn_target
    }

    blocked_terms = [
        "canceldate",
        "churndate",
        "terminationdate",
        "churnreason",
        "churnscore",
        "churnprobability",
        "email",
        "phone",
        "address",
        "name",
        "customerid",
        "userid",
        "clientid",
        "accountid"
    ]

    outcome_aliases = {normalize_column(alias) for alias in COLUMN_ALIASES["churn_target"]}
    features = []

    for column in df.columns:

        normalized = normalize_column(column)

        if column in excluded_columns or normalized in outcome_aliases:
            continue

        if any(
            term in normalized
            for term in blocked_terms
        ):
            continue

        unique_count = df[column].nunique() if unique_counts is None else unique_counts[column]
        if unique_count <= 1:
            continue

        features.append(column)

    return features
