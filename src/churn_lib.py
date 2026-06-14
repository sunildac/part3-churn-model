from __future__ import annotations

import html
import json
import math
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


RAW_FILE_MAP = {
    "customers": "customers.csv",
    "orders": "orders.csv",
    "support_tickets": "support_tickets.csv",
    "web_events": "web_events.csv",
    "campaigns": "campaigns.csv",
    "labels": "churn_labels.csv",
    "intervention_history": "intervention_history.csv",
}

SNAPSHOT_DATE = pd.Timestamp("2025-12-31")

RAW_FILE_ALTERNATES = {
    "customers": ["customers.csv"],
    "orders": ["orders.csv"],
    "support_tickets": ["support_tickets.csv"],
    "web_events": ["web_events.csv", "web_events_snapshot.csv"],
    "campaigns": ["campaigns.csv"],
    "labels": ["churn_labels.csv", "labels.csv"],
    "intervention_history": ["intervention_history.csv"],
}


def _date(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d")


def _safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    return default if denominator == 0 else numerator / denominator


def generate_demo_data(seed: int = 42, n_customers: int = 620) -> Dict[str, pd.DataFrame]:
    """Create a deterministic D2C churn dataset when the real package is absent."""
    rng = np.random.default_rng(seed)
    customer_ids = np.array([f"C{idx:05d}" for idx in range(1, n_customers + 1)])

    signup_days = rng.integers(45, 920, size=n_customers)
    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "signup_date": [_date(SNAPSHOT_DATE - pd.Timedelta(days=int(day))) for day in signup_days],
            "region": rng.choice(["North", "South", "East", "West", "Central"], n_customers, p=[0.22, 0.2, 0.2, 0.22, 0.16]),
            "acquisition_channel": rng.choice(
                ["Instagram", "Search", "Referral", "Marketplace", "Influencer", "Email"],
                n_customers,
                p=[0.25, 0.2, 0.18, 0.16, 0.12, 0.09],
            ),
            "age": rng.normal(32, 9, n_customers).round(),
            "gender": rng.choice(["F", "M", "Other", "Unknown"], n_customers, p=[0.61, 0.31, 0.03, 0.05]),
            "loyalty_tier": rng.choice(["None", "Silver", "Gold", "Platinum"], n_customers, p=[0.48, 0.29, 0.16, 0.07]),
            "email_opt_in": rng.choice([True, False], n_customers, p=[0.73, 0.27]),
        }
    )
    customers.loc[rng.choice(customers.index, size=8, replace=False), "age"] = np.nan
    customers.loc[rng.choice(customers.index, size=3, replace=False), "age"] = rng.choice([7, 104, 118], 3)
    customers.loc[rng.choice(customers.index, size=5, replace=False), "region"] = None

    order_rows: List[dict] = []
    ticket_rows: List[dict] = []
    event_rows: List[dict] = []
    campaign_rows: List[dict] = []
    intervention_rows: List[dict] = []
    categories = ["Hair Care", "Skin Care", "Body Care", "Fragrance", "Wellness", "Men Grooming"]

    for idx, customer_id in enumerate(customer_ids):
        tenure = int(signup_days[idx])
        tier = customers.loc[idx, "loyalty_tier"]
        tier_boost = {"None": 0.4, "Silver": 1.0, "Gold": 1.8, "Platinum": 2.6}[tier]
        expected_orders = max(0.15, 0.7 + tier_boost + tenure / 520)
        n_orders = min(int(rng.poisson(expected_orders)), 18)
        if rng.random() < 0.08:
            n_orders = 0
        for order_idx in range(n_orders):
            recency_bias = rng.beta(1.2 + tier_boost, 2.5)
            days_ago = max(1, int((1 - recency_bias) * min(tenure, 730)))
            order_date = SNAPSHOT_DATE - pd.Timedelta(days=days_ago)
            category = rng.choice(categories)
            discount = float(np.clip(rng.normal(12, 10), 0, 60))
            order_value = float(np.clip(rng.gamma(4.5, 9.5) + tier_boost * 14 - discount * 0.2, 5, 260))
            status = rng.choice(["delivered", "returned", "cancelled"], p=[0.88, 0.08, 0.04])
            order_rows.append(
                {
                    "order_id": f"O{len(order_rows) + 1:07d}",
                    "customer_id": customer_id,
                    "order_date": _date(order_date),
                    "product_category": category,
                    "order_value": round(order_value, 2),
                    "discount_pct": round(discount, 1),
                    "order_status": status,
                }
            )

        complaint_lift = 0.45 if n_orders > 0 and rng.random() < 0.2 else 0.0
        n_tickets = min(int(rng.poisson(0.35 + complaint_lift + n_orders * 0.06)), 7)
        for _ in range(n_tickets):
            created_at = SNAPSHOT_DATE - pd.Timedelta(days=int(rng.integers(1, min(tenure, 500) + 1)))
            severity = rng.choice(["low", "medium", "high", "critical"], p=[0.45, 0.32, 0.18, 0.05])
            ticket_rows.append(
                {
                    "ticket_id": f"T{len(ticket_rows) + 1:07d}",
                    "customer_id": customer_id,
                    "created_at": _date(created_at),
                    "issue_category": rng.choice(["delivery", "product_quality", "refund", "subscription", "payment"]),
                    "severity": severity,
                    "status": rng.choice(["open", "pending", "resolved"], p=[0.1, 0.16, 0.74]),
                    "csat_score": int(rng.choice([1, 2, 3, 4, 5], p=[0.08, 0.12, 0.18, 0.34, 0.28])),
                }
            )

        n_events = min(int(rng.poisson(10 + 4 * tier_boost + n_orders)), 80)
        if n_orders == 0:
            n_events = min(n_events, int(rng.poisson(4)))
        for _ in range(n_events):
            days_ago = int(rng.integers(1, min(tenure, 180) + 1))
            event_time = SNAPSHOT_DATE - pd.Timedelta(days=days_ago, hours=int(rng.integers(0, 24)))
            event_rows.append(
                {
                    "event_id": f"E{len(event_rows) + 1:08d}",
                    "customer_id": customer_id,
                    "event_time": event_time.strftime("%Y-%m-%d %H:%M:%S"),
                    "event_type": rng.choice(["app_open", "product_view", "add_to_cart", "checkout_start", "content_view"], p=[0.42, 0.29, 0.12, 0.07, 0.1]),
                    "session_id": f"S{rng.integers(100000, 999999)}",
                    "device": rng.choice(["ios", "android", "web"], p=[0.45, 0.37, 0.18]),
                }
            )

        n_campaigns = int(rng.integers(1, 5))
        for camp_idx in range(n_campaigns):
            sent_at = SNAPSHOT_DATE - pd.Timedelta(days=int(rng.integers(10, 240)))
            opened = rng.random() < (0.58 if customers.loc[idx, "email_opt_in"] else 0.25)
            clicked = opened and rng.random() < (0.22 + 0.03 * tier_boost)
            discount = float(rng.choice([0, 5, 10, 15, 20, 25], p=[0.2, 0.18, 0.22, 0.18, 0.14, 0.08]))
            campaign_rows.append(
                {
                    "campaign_id": f"CAM{camp_idx + 1:03d}",
                    "customer_id": customer_id,
                    "sent_at": _date(sent_at),
                    "channel": rng.choice(["email", "sms", "push", "whatsapp"], p=[0.48, 0.18, 0.24, 0.1]),
                    "opened": bool(opened),
                    "clicked": bool(clicked),
                    "converted": bool(clicked and rng.random() < 0.28),
                    "discount_pct": discount,
                }
            )

        if rng.random() < 0.12:
            intervention_rows.append(
                {
                    "intervention_id": f"I{len(intervention_rows) + 1:06d}",
                    "customer_id": customer_id,
                    "intervention_date": _date(SNAPSHOT_DATE - pd.Timedelta(days=int(rng.integers(20, 220)))),
                    "intervention_type": rng.choice(["discount_offer", "support_callback", "loyalty_points", "subscription_pause"]),
                    "cost": round(float(rng.choice([2.5, 4.0, 6.5, 9.0, 12.0])), 2),
                    "outcome": rng.choice(["redeemed", "ignored", "saved", "unsubscribed"], p=[0.34, 0.37, 0.22, 0.07]),
                }
            )

    orders = pd.DataFrame(order_rows)
    support_tickets = pd.DataFrame(ticket_rows)
    web_events = pd.DataFrame(event_rows)
    campaigns = pd.DataFrame(campaign_rows)
    intervention_history = pd.DataFrame(intervention_rows)

    # Inject a few data-quality problems so the audit path is realistic.
    if len(orders) > 25:
        duplicate_orders = orders.sample(6, random_state=seed).copy()
        duplicate_orders["order_id"] = [f"O_DUP_{i}" for i in range(len(duplicate_orders))]
        orders = pd.concat([orders, duplicate_orders], ignore_index=True)
        orders.loc[orders.sample(4, random_state=seed + 1).index, "order_value"] = [-9.0, 0.0, -3.5, 9999.0]
        late_rows = orders.sample(4, random_state=seed + 2).copy()
        late_rows["order_id"] = [f"O_POST_{i}" for i in range(len(late_rows))]
        late_rows["order_date"] = [(SNAPSHOT_DATE + pd.Timedelta(days=int(day))).strftime("%Y-%m-%d") for day in [5, 9, 18, 31]]
        orders = pd.concat([orders, late_rows], ignore_index=True)
    if len(support_tickets) > 8:
        support_tickets.loc[support_tickets.sample(3, random_state=seed + 3).index, "csat_score"] = [0, 6, 9]
    if len(web_events) > 10:
        web_events.loc[web_events.sample(3, random_state=seed + 4).index, "customer_id"] = "C99999"
    if len(campaigns) > 10:
        campaigns.loc[campaigns.sample(2, random_state=seed + 5).index, "customer_id"] = "C99999"

    labels = _build_labels(customers, orders, support_tickets, web_events, campaigns, rng)
    return {
        "customers": customers,
        "orders": orders,
        "support_tickets": support_tickets,
        "web_events": web_events,
        "campaigns": campaigns,
        "labels": labels,
        "intervention_history": intervention_history,
    }


def _find_raw_file(raw_dir: Path, dataset_name: str) -> Path | None:
    for file_name in RAW_FILE_ALTERNATES.get(dataset_name, [RAW_FILE_MAP[dataset_name]]):
        path = raw_dir / file_name
        if path.exists():
            return path
    return None


def load_or_demo_data(raw_dir: Path, seed: int = 42) -> Tuple[Dict[str, pd.DataFrame], str]:
    raw_dir = Path(raw_dir)
    existing = {name: _find_raw_file(raw_dir, name) for name in RAW_FILE_ALTERNATES}
    required = ["customers", "orders", "support_tickets", "web_events", "labels", "intervention_history"]
    if all(existing.get(name) is not None for name in required):
        date_columns = {
            "customers": ["signup_date"],
            "orders": ["order_date"],
            "support_tickets": ["created_at", "ticket_date"],
            "web_events": ["event_time", "snapshot_date"],
            "campaigns": ["sent_at"],
            "labels": ["snapshot_date"],
            "intervention_history": ["intervention_date", "snapshot_date"],
        }
        data = {}
        for name, path in existing.items():
            if path is None:
                data[name] = pd.DataFrame()
                continue
            data[name] = pd.read_csv(path)
            for col in date_columns.get(name, []):
                if col in data[name].columns:
                    data[name][col] = pd.to_datetime(data[name][col], errors="coerce")
        return data, "Loaded user-provided CSV files from data/raw."
    return generate_demo_data(seed=seed), "Generated deterministic demo data because one or more raw CSV files were missing."


def _coerce_dates(data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    parsed = {name: frame.copy() for name, frame in data.items()}
    for name, date_cols in {
        "customers": ["signup_date"],
        "orders": ["order_date"],
        "support_tickets": ["created_at", "ticket_date"],
        "web_events": ["event_time", "snapshot_date"],
        "campaigns": ["sent_at"],
        "labels": ["snapshot_date"],
        "intervention_history": ["intervention_date", "snapshot_date"],
    }.items():
        if name in parsed:
            for col in date_cols:
                if col in parsed[name].columns:
                    parsed[name][col] = pd.to_datetime(parsed[name][col], errors="coerce")
    return parsed


def snapshot_date(data: Dict[str, pd.DataFrame]) -> pd.Timestamp:
    labels = data.get("labels", pd.DataFrame())
    if "snapshot_date" in labels.columns and labels["snapshot_date"].notna().any():
        return pd.to_datetime(labels["snapshot_date"]).dropna().max()
    return SNAPSHOT_DATE


def build_customer_features(data: Dict[str, pd.DataFrame], as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    data = _coerce_dates(data)
    as_of = as_of or snapshot_date(data)
    customers = data["customers"].copy()
    customer_ids = customers["customer_id"].astype(str)
    features = pd.DataFrame({"customer_id": customer_ids})
    features["tenure_days"] = (as_of - pd.to_datetime(customers["signup_date"], errors="coerce")).dt.days.clip(lower=0).fillna(0)
    if "age" in customers.columns:
        age_values = pd.to_numeric(customers["age"], errors="coerce")
        features["age"] = age_values.fillna(age_values.median() if age_values.notna().any() else 0)
    elif "age_group" in customers.columns:
        age_midpoints = {"18-24": 21, "25-34": 29.5, "35-44": 39.5, "45-54": 49.5, "55+": 60}
        features["age"] = customers["age_group"].map(age_midpoints).fillna(0)
    else:
        features["age"] = 0
    consent_col = "email_opt_in" if "email_opt_in" in customers.columns else "marketing_consent"
    features["email_opt_in"] = customers.get(consent_col, False).astype(str).str.lower().isin(["true", "1", "yes", "y"]).astype(int)
    tier_map = {"None": 0, "Silver": 1, "Gold": 2, "Platinum": 3}
    features["loyalty_tier_score"] = customers.get("loyalty_tier", "None").map(tier_map).fillna(0).astype(float)

    orders = data["orders"].copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    if "order_value" not in orders.columns and "gross_amount" in orders.columns:
        orders["order_value"] = orders["gross_amount"]
    if "product_category" not in orders.columns and "category" in orders.columns:
        orders["product_category"] = orders["category"]
    orders["order_value"] = pd.to_numeric(orders["order_value"], errors="coerce")
    orders["discount_pct"] = pd.to_numeric(orders.get("discount_pct", 0), errors="coerce").fillna(0)
    valid_orders = orders[
        orders["customer_id"].isin(customer_ids)
        & orders["order_date"].notna()
        & (orders["order_date"] <= as_of)
        & (orders["order_value"] > 0)
        & (orders["order_value"] < 1000)
    ].copy()
    if "order_status" in valid_orders.columns:
        delivered = valid_orders[valid_orders["order_status"].isin(["delivered", "returned"])]
    else:
        delivered = valid_orders
    order_agg = delivered.groupby("customer_id").agg(
        frequency=("order_id", "nunique"),
        monetary_value=("order_value", "sum"),
        avg_order_value=("order_value", "mean"),
        last_order_date=("order_date", "max"),
        avg_discount_pct=("discount_pct", "mean"),
        category_diversity=("product_category", "nunique"),
    )
    if "returned" in valid_orders.columns:
        returned_flag = pd.to_numeric(valid_orders["returned"], errors="coerce").fillna(0).astype(int).astype(bool)
    elif "order_status" in valid_orders.columns:
        returned_flag = valid_orders["order_status"].eq("returned")
    else:
        returned_flag = pd.Series(False, index=valid_orders.index)
    returns = valid_orders.assign(is_returned=returned_flag).groupby("customer_id").agg(
        returned_orders=("is_returned", "sum"),
        total_orders=("order_id", "nunique"),
    )
    order_agg = order_agg.join(returns, how="outer")
    features = features.merge(order_agg.reset_index(), on="customer_id", how="left")
    features["frequency"] = features["frequency"].fillna(0)
    features["monetary_value"] = features["monetary_value"].fillna(0)
    features["avg_order_value"] = features["avg_order_value"].fillna(0)
    features["avg_discount_pct"] = features["avg_discount_pct"].fillna(0)
    features["category_diversity"] = features["category_diversity"].fillna(0)
    features["returned_orders"] = features["returned_orders"].fillna(0)
    features["total_orders"] = features["total_orders"].fillna(0)
    features["return_rate"] = np.where(features["total_orders"] > 0, features["returned_orders"] / features["total_orders"], 0)
    features["recency_days"] = (as_of - features["last_order_date"]).dt.days
    features["recency_days"] = features["recency_days"].fillna(features["tenure_days"].clip(lower=1) + 60)

    tickets = data["support_tickets"].copy()
    if "created_at" not in tickets.columns and "ticket_date" in tickets.columns:
        tickets["created_at"] = tickets["ticket_date"]
    tickets["created_at"] = pd.to_datetime(tickets["created_at"], errors="coerce")
    if "csat_score" in tickets.columns:
        tickets["csat_score"] = pd.to_numeric(tickets["csat_score"], errors="coerce")
    elif "sentiment_score" in tickets.columns:
        sentiment = pd.to_numeric(tickets["sentiment_score"], errors="coerce").clip(-1, 1)
        tickets["csat_score"] = (3 + 2 * sentiment).clip(1, 5)
    else:
        tickets["csat_score"] = np.nan
    valid_tickets = tickets[
        tickets["customer_id"].isin(customer_ids)
        & tickets["created_at"].notna()
        & (tickets["created_at"] <= as_of)
    ].copy()
    if not valid_tickets.empty:
        if "severity" in valid_tickets.columns:
            valid_tickets["is_high_severity"] = valid_tickets["severity"].isin(["high", "critical"]).astype(int)
        elif "sentiment_score" in valid_tickets.columns:
            sentiment = pd.to_numeric(valid_tickets["sentiment_score"], errors="coerce").fillna(0)
            reopened = pd.to_numeric(valid_tickets.get("reopened", 0), errors="coerce").fillna(0)
            valid_tickets["is_high_severity"] = ((sentiment < -0.35) | (reopened > 0)).astype(int)
        else:
            valid_tickets["is_high_severity"] = 0
        if "status" in valid_tickets.columns:
            valid_tickets["is_open"] = valid_tickets["status"].isin(["open", "pending"]).astype(int)
        else:
            valid_tickets["is_open"] = pd.to_numeric(valid_tickets.get("reopened", 0), errors="coerce").fillna(0).astype(int)
        ticket_agg = valid_tickets.groupby("customer_id").agg(
            support_ticket_count=("ticket_id", "nunique"),
            high_severity_ticket_count=("is_high_severity", "sum"),
            open_ticket_count=("is_open", "sum"),
            avg_csat=("csat_score", "mean"),
        )
        features = features.merge(ticket_agg.reset_index(), on="customer_id", how="left")
    for col in ["support_ticket_count", "high_severity_ticket_count", "open_ticket_count", "avg_csat"]:
        features[col] = features[col].fillna(0) if col in features.columns else 0

    events = data["web_events"].copy()
    if "event_time" in events.columns:
        events["event_time"] = pd.to_datetime(events["event_time"], errors="coerce")
        valid_events = events[
            events["customer_id"].isin(customer_ids)
            & events["event_time"].notna()
            & (events["event_time"] <= as_of)
        ].copy()
        if not valid_events.empty:
            event_agg = valid_events.groupby("customer_id").agg(
                event_count=("event_id", "nunique"),
                last_event_time=("event_time", "max"),
                active_days=("event_time", lambda s: s.dt.date.nunique()),
            )
            features = features.merge(event_agg.reset_index(), on="customer_id", how="left")
    elif not events.empty:
        events["snapshot_date"] = pd.to_datetime(events.get("snapshot_date", as_of), errors="coerce")
        valid_events = events[
            events["customer_id"].isin(customer_ids)
            & events["snapshot_date"].notna()
            & (events["snapshot_date"] <= as_of)
        ].copy()
        if not valid_events.empty:
            for col in [
                "sessions_30d",
                "product_views_30d",
                "cart_adds_30d",
                "wishlist_adds_30d",
                "abandoned_carts_30d",
                "email_opens_30d",
                "campaign_clicks_30d",
                "last_visit_days_ago",
            ]:
                valid_events[col] = pd.to_numeric(valid_events.get(col, 0), errors="coerce").fillna(0)
            valid_events["event_count_snapshot"] = (
                valid_events["sessions_30d"]
                + valid_events["product_views_30d"]
                + valid_events["cart_adds_30d"]
                + valid_events["wishlist_adds_30d"]
            )
            valid_events["active_days_snapshot"] = valid_events["sessions_30d"].clip(upper=30)
            valid_events["last_event_time"] = as_of - pd.to_timedelta(valid_events["last_visit_days_ago"], unit="D")
            event_agg = valid_events.groupby("customer_id").agg(
                event_count=("event_count_snapshot", "sum"),
                last_event_time=("last_event_time", "max"),
                active_days=("active_days_snapshot", "sum"),
            )
            features = features.merge(event_agg.reset_index(), on="customer_id", how="left")
    features["event_count"] = features["event_count"].fillna(0) if "event_count" in features.columns else 0
    features["active_days"] = features["active_days"].fillna(0) if "active_days" in features.columns else 0
    if "last_event_time" not in features.columns:
        features["last_event_time"] = pd.NaT
    features["days_since_last_event"] = (as_of - features["last_event_time"]).dt.days
    features["days_since_last_event"] = features["days_since_last_event"].fillna(features["tenure_days"].clip(lower=1) + 60)

    campaigns = data.get("campaigns", pd.DataFrame()).copy()
    if not campaigns.empty and "sent_at" in campaigns.columns:
        campaigns["sent_at"] = pd.to_datetime(campaigns["sent_at"], errors="coerce")
        valid_campaigns = campaigns[
            campaigns["customer_id"].isin(customer_ids)
            & campaigns["sent_at"].notna()
            & (campaigns["sent_at"] <= as_of)
        ].copy()
        for col in ["opened", "clicked", "converted"]:
            valid_campaigns[col] = valid_campaigns.get(col, False).astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
        campaign_agg = valid_campaigns.groupby("customer_id").agg(
            campaigns_sent=("campaign_id", "count"),
            campaign_open_rate=("opened", "mean"),
            campaign_click_rate=("clicked", "mean"),
            campaign_conversion_rate=("converted", "mean"),
            avg_campaign_discount=("discount_pct", "mean"),
        )
        features = features.merge(campaign_agg.reset_index(), on="customer_id", how="left")
    elif "web_events" in data and not data["web_events"].empty and "campaign_clicks_30d" in data["web_events"].columns:
        web_campaigns = data["web_events"].copy()
        web_campaigns["snapshot_date"] = pd.to_datetime(web_campaigns.get("snapshot_date", as_of), errors="coerce")
        web_campaigns = web_campaigns[
            web_campaigns["customer_id"].isin(customer_ids)
            & web_campaigns["snapshot_date"].notna()
            & (web_campaigns["snapshot_date"] <= as_of)
        ].copy()
        if not web_campaigns.empty:
            web_campaigns["email_opens_30d"] = pd.to_numeric(web_campaigns.get("email_opens_30d", 0), errors="coerce").fillna(0)
            web_campaigns["campaign_clicks_30d"] = pd.to_numeric(web_campaigns.get("campaign_clicks_30d", 0), errors="coerce").fillna(0)
            web_campaigns["campaign_open_rate_row"] = (web_campaigns["email_opens_30d"] / 30).clip(0, 1)
            web_campaigns["campaign_click_rate_row"] = (
                web_campaigns["campaign_clicks_30d"] / web_campaigns["email_opens_30d"].replace(0, np.nan)
            ).fillna(0).clip(0, 1)
            campaign_agg = web_campaigns.groupby("customer_id").agg(
                campaigns_sent=("email_opens_30d", "sum"),
                campaign_open_rate=("campaign_open_rate_row", "mean"),
                campaign_click_rate=("campaign_click_rate_row", "mean"),
            )
            features = features.merge(campaign_agg.reset_index(), on="customer_id", how="left")
    for col in ["campaigns_sent", "campaign_open_rate", "campaign_click_rate", "campaign_conversion_rate", "avg_campaign_discount"]:
        features[col] = features[col].fillna(0) if col in features.columns else 0
    interventions = data.get("intervention_history", pd.DataFrame()).copy()
    if not interventions.empty and "last_campaign_cost" in interventions.columns:
        campaign_cost = pd.to_numeric(interventions["last_campaign_cost"], errors="coerce")
        intervention_cost = interventions.assign(last_campaign_cost=campaign_cost).groupby("customer_id")["last_campaign_cost"].mean()
        features = features.merge(intervention_cost.rename("intervention_campaign_cost").reset_index(), on="customer_id", how="left")
        features["avg_campaign_discount"] = features["avg_campaign_discount"].where(
            features["avg_campaign_discount"] > 0,
            features["intervention_campaign_cost"].fillna(0),
        )
        features = features.drop(columns=["intervention_campaign_cost"])

    numeric_cols = features.select_dtypes(include=[np.number]).columns
    features[numeric_cols] = features[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    drop_cols = [col for col in ["last_order_date", "last_event_time"] if col in features.columns]
    return features.drop(columns=drop_cols)


def _build_labels(
    customers: pd.DataFrame,
    orders: pd.DataFrame,
    support_tickets: pd.DataFrame,
    web_events: pd.DataFrame,
    campaigns: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    temporary_data = {
        "customers": customers,
        "orders": orders,
        "support_tickets": support_tickets,
        "web_events": web_events,
        "campaigns": campaigns,
        "labels": pd.DataFrame({"snapshot_date": [SNAPSHOT_DATE]}),
        "intervention_history": pd.DataFrame(),
    }
    features = build_customer_features(temporary_data, SNAPSHOT_DATE)
    logit = (
        -2.25
        + 0.012 * features["recency_days"].clip(0, 420)
        + 0.55 * (features["frequency"] <= 1).astype(float)
        + 0.42 * features["high_severity_ticket_count"].clip(0, 4)
        + 0.005 * features["days_since_last_event"].clip(0, 420)
        + 0.9 * features["return_rate"].clip(0, 1)
        - 0.18 * features["frequency"].clip(0, 8)
        - 0.0011 * features["monetary_value"].clip(0, 1200)
        - 0.32 * features["campaign_click_rate"].clip(0, 1)
        - 0.22 * features["loyalty_tier_score"].clip(0, 3)
        + rng.normal(0, 0.45, len(features))
    )
    probs = 1 / (1 + np.exp(-logit))
    labels = pd.DataFrame(
        {
            "customer_id": features["customer_id"],
            "snapshot_date": _date(SNAPSHOT_DATE),
            "churn_next_60d": rng.binomial(1, np.clip(probs, 0.03, 0.92)),
        }
    )
    split_random = rng.random(len(labels))
    labels["split"] = np.select(
        [split_random < 0.62, split_random < 0.82],
        ["train", "validation"],
        default="test",
    )
    return labels


def markdown_table(df: pd.DataFrame, max_rows: int = 25) -> str:
    if df is None or df.empty:
        return "_No rows._"
    view = df.head(max_rows).copy()
    view.columns = [str(col) for col in view.columns]
    for col in view.columns:
        view[col] = view[col].map(lambda value: "" if pd.isna(value) else str(value))
    header = "| " + " | ".join(view.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in view.to_numpy()]
    if len(df) > max_rows:
        rows.append(f"| ... | {' | '.join([''] * (len(view.columns) - 1))} |")
    return "\n".join([header, separator] + rows)


def write_bar_svg(series: pd.Series, path: Path, title: str, color: str = "#2f6f73") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = series.dropna()
    if clean.empty:
        clean = pd.Series({"No data": 0})
    clean = clean.sort_values(ascending=False).head(10)
    labels = [str(idx) for idx in clean.index]
    values = [float(value) for value in clean.values]
    max_value = max(values) if values else 1.0
    width, height = 860, 440
    left, right, top, bottom = 190, 40, 70, 50
    plot_width = width - left - right
    bar_gap = 12
    bar_height = max(16, int((height - top - bottom - bar_gap * (len(values) - 1)) / max(1, len(values))))
    rows = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="34" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#1f2933">{html.escape(title)}</text>',
    ]
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i * (bar_height + bar_gap)
        bar_width = 0 if max_value == 0 else (value / max_value) * plot_width
        rows.append(f'<text x="{left - 12}" y="{y + bar_height * 0.68:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="13" fill="#334155">{html.escape(label[:28])}</text>')
        rows.append(f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="{bar_height}" rx="3" fill="{color}"/>')
        rows.append(f'<text x="{left + bar_width + 8:.1f}" y="{y + bar_height * 0.68:.1f}" font-family="Arial, sans-serif" font-size="13" fill="#111827">{value:.2f}</text>')
    rows.append("</svg>")
    path.write_text("\n".join(rows), encoding="utf-8")


def save_json(obj: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -35, 35)
    return 1 / (1 + np.exp(-values))


MODEL_FEATURES = [
    "recency_days",
    "frequency",
    "monetary_value",
    "avg_order_value",
    "return_rate",
    "support_ticket_count",
    "high_severity_ticket_count",
    "open_ticket_count",
    "avg_csat",
    "event_count",
    "active_days",
    "days_since_last_event",
    "campaign_click_rate",
    "campaign_conversion_rate",
    "avg_campaign_discount",
    "category_diversity",
    "tenure_days",
    "loyalty_tier_score",
]


def train_logistic_model(
    train: pd.DataFrame,
    feature_names: Iterable[str] = MODEL_FEATURES,
    target_col: str = "churn_next_60d",
    learning_rate: float = 0.08,
    epochs: int = 1800,
    l2: float = 0.01,
) -> dict:
    feature_names = list(feature_names)
    x = train[feature_names].astype(float).to_numpy()
    y = train[target_col].astype(float).to_numpy()
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    x_scaled = (x - mean) / scale
    weights = np.zeros(x_scaled.shape[1])
    intercept = 0.0
    for _ in range(epochs):
        preds = sigmoid(x_scaled @ weights + intercept)
        error = preds - y
        grad_w = (x_scaled.T @ error) / len(y) + l2 * weights
        grad_b = float(error.mean())
        weights -= learning_rate * grad_w
        intercept -= learning_rate * grad_b
    return {
        "model_type": "numpy_logistic_regression",
        "feature_names": feature_names,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "intercept": float(intercept),
        "threshold": 0.5,
        "positive_class": "churn_next_60d",
    }


def predict_proba_from_artifact(model: dict, rows: pd.DataFrame) -> np.ndarray:
    feature_names = model["feature_names"]
    x = rows.reindex(columns=feature_names, fill_value=0).astype(float).to_numpy()
    mean = np.array(model["mean"], dtype=float)
    scale = np.array(model["scale"], dtype=float)
    weights = np.array(model["weights"], dtype=float)
    return sigmoid(((x - mean) / scale) @ weights + float(model["intercept"]))


def save_model_artifact(model: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(model, handle)


def load_model_artifact(path: Path) -> dict:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def binary_metrics(y_true: Iterable[int], probabilities: Iterable[float], threshold: float = 0.5) -> dict:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probabilities), dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    specificity = _safe_divide(tn, tn + fp)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(_safe_divide(tp + tn, len(y))), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "specificity": round(float(specificity), 4),
        "f1": round(float(f1), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def auc_score(y_true: Iterable[int], probabilities: Iterable[float]) -> float:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probabilities), dtype=float)
    positives = p[y == 1]
    negatives = p[y == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return float("nan")
    wins = 0.0
    for pos in positives:
        wins += (pos > negatives).sum() + 0.5 * (pos == negatives).sum()
    return round(float(wins / (len(positives) * len(negatives))), 4)


def choose_threshold(y_true: Iterable[int], probabilities: Iterable[float]) -> Tuple[float, pd.DataFrame]:
    rows = []
    for threshold in np.arange(0.1, 0.91, 0.02):
        metrics = binary_metrics(y_true, probabilities, threshold)
        # Retention economics: a true save is high value, false outreach has cost,
        # and missed churn is costly. Values are intentionally simple assumptions.
        utility = metrics["tp"] * 22 - metrics["fp"] * 4 - metrics["fn"] * 12
        metrics["expected_utility"] = int(utility)
        rows.append(metrics)
    table = pd.DataFrame(rows)
    best = table.sort_values(["expected_utility", "recall", "precision"], ascending=[False, False, False]).iloc[0]
    return float(best["threshold"]), table


def baseline_probabilities(train: pd.DataFrame, scored: pd.DataFrame) -> np.ndarray:
    """A transparent baseline using churn rate by recency band."""
    train = train.copy()
    scored = scored.copy()
    bins = [-1, 30, 60, 90, 180, 365, 99999]
    labels = ["0-30", "31-60", "61-90", "91-180", "181-365", "365+"]
    train["recency_band"] = pd.cut(train["recency_days"], bins=bins, labels=labels)
    scored["recency_band"] = pd.cut(scored["recency_days"], bins=bins, labels=labels)
    global_rate = float(train["churn_next_60d"].mean())
    band_rates = train.groupby("recency_band", observed=False)["churn_next_60d"].mean().fillna(global_rate)
    return scored["recency_band"].map(band_rates).fillna(global_rate).astype(float).to_numpy()


def feature_contributions(model: dict, row: pd.Series, top_n: int = 4) -> List[Tuple[str, float]]:
    names = model["feature_names"]
    values = row.reindex(names).astype(float).to_numpy()
    mean = np.array(model["mean"], dtype=float)
    scale = np.array(model["scale"], dtype=float)
    weights = np.array(model["weights"], dtype=float)
    contributions = ((values - mean) / scale) * weights
    ranked = sorted(zip(names, contributions), key=lambda item: abs(item[1]), reverse=True)
    return [(name, round(float(value), 3)) for name, value in ranked[:top_n]]


def explain_risk(model: dict, row: pd.Series) -> str:
    probability = float(predict_proba_from_artifact(model, pd.DataFrame([row]))[0])
    level = "high" if probability >= model.get("threshold", 0.5) else "moderate" if probability >= 0.35 else "low"
    positives = [name.replace("_", " ") for name, value in feature_contributions(model, row, top_n=5) if value > 0]
    if positives:
        return f"{level.capitalize()} churn risk driven by " + ", ".join(positives[:3]) + "."
    return f"{level.capitalize()} churn risk; no single positive driver dominates the score."
