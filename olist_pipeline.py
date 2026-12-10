"""Shared data preparation and review policies for the Olist notebooks."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PURCHASE_TIME = "order_purchase_timestamp"
DELIVERY_TIME = "order_delivered_customer_date"
EARLIER_START = pd.Timestamp("2018-04-01")
CUTOFF = pd.Timestamp("2018-06-01")
EVALUATION_WINDOWS = [
    ("April–May", EARLIER_START, CUTOFF),
    ("June–August", CUTOFF, None),
]
BASE_FEATURES = [
    "item_count",
    "seller_count",
    "total_freight",
    "has_interstate_item",
    "promised_days",
    "is_weekend",
]
HISTORY_FEATURES = [
    "seller_min_log_orders",
    "seller_max_late_rate",
    "route_min_log_orders",
    "route_max_late_rate",
]


def load_order_features(archive_path=None):
    """Read the public snapshot and build one labeled row per eligible order."""
    if archive_path is None:
        archive_path = Path("data/brazilian-ecommerce.zip")
        if not archive_path.is_file():
            archive_path = Path("brazilian-ecommerce.zip")

    with ZipFile(archive_path) as archive:
        orders = pd.read_csv(archive.open("olist_orders_dataset.csv"))
        items = pd.read_csv(archive.open("olist_order_items_dataset.csv"))
        customers = pd.read_csv(archive.open("olist_customers_dataset.csv"))
        sellers = pd.read_csv(archive.open("olist_sellers_dataset.csv"))

    date_columns = [
        "order_purchase_timestamp",
        "order_estimated_delivery_date",
        "order_delivered_customer_date",
    ]

    for column in date_columns:
        orders[column] = pd.to_datetime(orders[column], errors="coerce")

    eligible = orders["order_status"].eq("delivered")
    eligible &= orders[date_columns].notna().all(axis=1)

    orders = orders.loc[eligible].copy()
    assert orders["order_id"].is_unique

    orders["order_day"] = orders["order_purchase_timestamp"].dt.normalize()
    estimated_day = orders["order_estimated_delivery_date"].dt.normalize()
    actual_day = orders["order_delivered_customer_date"].dt.normalize()

    orders["is_late"] = actual_day.gt(estimated_day).astype(int)
    orders["promised_days"] = (estimated_day - orders["order_day"]).dt.days
    orders["is_weekend"] = orders["order_day"].dt.dayofweek.ge(5).astype(int)

    orders = orders.merge(
        customers[["customer_id", "customer_state"]],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    item_routes = items.merge(
        orders[["order_id", "customer_state"]],
        on="order_id",
        how="inner",
        validate="many_to_one",
    )

    item_routes = item_routes.merge(
        sellers[["seller_id", "seller_state"]],
        on="seller_id",
        how="left",
        validate="many_to_one",
    )

    assert item_routes[["customer_state", "seller_state"]].notna().all().all()

    item_routes["is_interstate"] = (
        item_routes["seller_state"].ne(item_routes["customer_state"]).astype(int)
    )

    item_features = item_routes.groupby("order_id", as_index=False).agg(
        item_count=("order_item_id", "size"),
        seller_count=("seller_id", "nunique"),
        total_freight=("freight_value", "sum"),
        has_interstate_item=("is_interstate", "max"),
    )

    data = orders.merge(
        item_features,
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    assert len(data) == len(orders)
    assert data["item_count"].notna().all()
    return data, item_routes


def make_logistic_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def score_original_model(data, start, end=None):
    """Fit the original model on outcomes available before an evaluation window."""
    train = data.loc[data["order_day"].lt(start) & data[DELIVERY_TIME].lt(start)]
    in_window = data["order_day"].ge(start)
    if end is not None:
        in_window &= data["order_day"].lt(end)
    test = data.loc[in_window].copy()

    model = make_logistic_model().fit(train[BASE_FEATURES], train["is_late"])
    test["risk_score"] = model.predict_proba(test[BASE_FEATURES])[:, 1]
    return train, test


def select_for_review(scored_orders, priority_columns):
    ranked = scored_orders.sort_values(
        ["order_day", *priority_columns, "order_id"],
        ascending=[True] + [False] * len(priority_columns) + [True],
    )

    by_day = ranked.groupby("order_day", sort=False)
    daily_quota = by_day["order_id"].transform("size") // 10

    return ranked.loc[by_day.cumcount().lt(daily_quota)]



def select_with_route_quota(scored_orders):
    ranked = scored_orders.sort_values(
        ["order_day", "has_interstate_item", "risk_score", "order_id"],
        ascending=[True, True, False, True],
    )
    daily_routes = ranked.groupby("order_day")["has_interstate_item"].agg(
        orders="size", interstate_orders="sum"
    )
    daily_budget = daily_routes["orders"] // 10
    within_state_orders = daily_routes["orders"] - daily_routes["interstate_orders"]
    within_state_slots = (daily_budget * within_state_orders / daily_routes["orders"]).round().astype(int)

    slots_within = ranked["order_day"].map(within_state_slots)
    slots_total = ranked["order_day"].map(daily_budget)
    route_quota = slots_within.where(
        ranked["has_interstate_item"].eq(0), slots_total - slots_within
    )
    position = ranked.groupby(["order_day", "has_interstate_item"], sort=False).cumcount()
    return ranked.loc[position.lt(route_quota)].copy()


def compare_review_policies(scored_orders, period):
    daily_budget = scored_orders.groupby("order_day").size() // 10
    late_total = scored_orders["is_late"].sum()
    queues = {
        "Global score": select_for_review(scored_orders, ["risk_score"]),
        "Route quota": select_with_route_quota(scored_orders),
    }
    summaries = []
    for policy, queue in queues.items():
        daily_reviews = queue.groupby("order_day").size().reindex(daily_budget.index, fill_value=0)
        assert daily_reviews.eq(daily_budget).all()

        late_rows = queue.loc[queue["is_late"].eq(1)]
        within_state_found = late_rows["has_interstate_item"].eq(0).sum()
        summaries.append({
            "Period": period,
            "Policy": policy,
            "Reviewed": len(queue),
            "Late found": len(late_rows),
            "Within-state found": within_state_found,
            "Interstate found": len(late_rows) - within_state_found,
            "Recall (%)": 100 * len(late_rows) / late_total,
        })
    return summaries


def lookup_prior_deliveries(order_memberships, group_columns, order_outcomes):
    requests = order_memberships[["order_id", *group_columns]].drop_duplicates()
    requests = requests.merge(
        order_outcomes[["order_id", PURCHASE_TIME, DELIVERY_TIME, "is_late"]],
        on="order_id",
        how="inner",
        validate="many_to_one",
    )

    valid_delivery = requests[DELIVERY_TIME].ge(requests[PURCHASE_TIME])
    events = requests.loc[valid_delivery].sort_values([DELIVERY_TIME, "order_id"])
    by_group = events.groupby(group_columns, sort=False)
    events["prior_orders"] = by_group.cumcount() + 1
    events["prior_late"] = by_group["is_late"].cumsum()

    prior = pd.merge_asof(
        requests[["order_id", PURCHASE_TIME, *group_columns]].sort_values(
            [PURCHASE_TIME, "order_id"]
        ),
        events[[DELIVERY_TIME, *group_columns, "prior_orders", "prior_late"]],
        left_on=PURCHASE_TIME,
        right_on=DELIVERY_TIME,
        by=group_columns,
        direction="backward",
        allow_exact_matches=False,
    )
    assert prior.loc[prior[DELIVERY_TIME].notna(), DELIVERY_TIME].lt(
        prior.loc[prior[DELIVERY_TIME].notna(), PURCHASE_TIME]
    ).all()
    return prior


def summarize_prior_deliveries(order_memberships, group_columns, prefix, order_outcomes):
    prior = lookup_prior_deliveries(order_memberships, group_columns, order_outcomes)
    prior["prior_orders"] = prior["prior_orders"].fillna(0)
    prior["prior_late_rate"] = prior["prior_late"].fillna(0) / prior["prior_orders"].clip(lower=1)
    prior["log_prior_orders"] = np.log1p(prior["prior_orders"])

    return prior.groupby("order_id", as_index=False).agg(**{
        f"{prefix}_min_log_orders": ("log_prior_orders", "min"),
        f"{prefix}_max_late_rate": ("prior_late_rate", "max"),
    })


def with_history_features(data, item_routes):
    """Attach point-in-time seller and route features to the order rows."""
    seller_history = summarize_prior_deliveries(item_routes, ["seller_id"], "seller", data)
    route_history = summarize_prior_deliveries(
        item_routes, ["seller_state", "customer_state"], "route", data
    )
    enriched_orders = data.merge(
        seller_history, on="order_id", validate="one_to_one"
    ).merge(
        route_history, on="order_id", validate="one_to_one"
    )
    assert len(enriched_orders) == len(data)
    assert enriched_orders[HISTORY_FEATURES].notna().all().all()
    return enriched_orders


def evaluate_history_models(data, enriched_orders):
    """Use April–May selections for the later daily queue demonstration."""
    model_options = {
        "History logistic": make_logistic_model(),
        "History gradient boosting": HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=80,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        ),
    }
    extended_features = BASE_FEATURES + HISTORY_FEATURES

    predictions = {}
    history_results = []
    for period, start, end in EVALUATION_WINDOWS:
        fitting_orders, original_scores = score_original_model(data, start, end)
        train_enriched = enriched_orders.loc[
            enriched_orders["order_id"].isin(fitting_orders["order_id"])
        ]
        test_enriched = enriched_orders.loc[
            enriched_orders["order_id"].isin(original_scores["order_id"])
        ]
        assert len(train_enriched) == len(fitting_orders)
        assert len(test_enriched) == len(original_scores)

        scores_by_model = {"Original logistic": original_scores}
        for model_name, estimator in model_options.items():
            candidate = clone(estimator).fit(
                train_enriched[extended_features], train_enriched["is_late"]
            )
            scores_by_model[model_name] = test_enriched.assign(
                risk_score=candidate.predict_proba(test_enriched[extended_features])[:, 1]
            )

        daily_budget = original_scores.groupby("order_day").size() // 10
        late_total = original_scores["is_late"].sum()
        for model_name, scored in scores_by_model.items():
            queue = select_with_route_quota(scored)
            reviews_per_day = queue.groupby("order_day").size().reindex(daily_budget.index, fill_value=0)
            assert reviews_per_day.eq(daily_budget).all()

            captured = queue.loc[queue["is_late"].eq(1)]
            history_results.append({
                "Period": period,
                "Model": model_name,
                "Reviewed": len(queue),
                "Late found": len(captured),
                "Within-state found": captured["has_interstate_item"].eq(0).sum(),
                "Precision (%)": 100 * len(captured) / len(queue),
                "Recall (%)": 100 * len(captured) / late_total,
            })
            predictions[(period, model_name)] = scored

    history_results = pd.DataFrame(history_results)
    demo_model_name = (
        history_results.loc[history_results["Period"].eq("April–May")]
        .sort_values("Late found", ascending=False, kind="stable")
        .iloc[0]["Model"]
    )
    return history_results, predictions, demo_model_name
