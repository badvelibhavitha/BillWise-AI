
import pandas as pd


def prepare_dataframe(bills):

    df = pd.DataFrame(bills)

    if df.empty:
        return df

    for column in ["units", "amount", "tariff"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["period"] = (
        df["period_end"]
        .fillna(df["bill_date"])
        .fillna("Unknown")
    )

    return df


def compare_bills(old_bill, new_bill):

    results = {}

    for field in ["units", "amount"]:

        old_value = old_bill.get(field)
        new_value = new_bill.get(field)

        if old_value is None or new_value is None:
            results[field] = None
            continue

        if float(old_value) == 0:
            results[field] = None
            continue

        change = (
            (float(new_value) - float(old_value))
            / abs(float(old_value))
        ) * 100

        results[field] = round(change, 2)

    return results


def detect_unusual_usage(df):

    valid = df.dropna(
        subset=["units"]
    ).sort_values("period")

    if len(valid) < 3:
        return None

    latest = float(valid.iloc[-1]["units"])

    previous = valid.iloc[:-1]["units"]

    baseline = float(previous.median())

    if baseline <= 0:
        return None

    change = (
        (latest - baseline) / baseline
    ) * 100

    return {
        "latest": latest,
        "baseline": baseline,
        "change": round(change, 2),
        "unusual": change >= 30
    }


def calculate_appliance_cost(
    watts,
    hours,
    days,
    rate
):

    units = (
        watts * hours * days
    ) / 1000

    cost = units * rate

    return round(units, 2), round(cost, 2)
