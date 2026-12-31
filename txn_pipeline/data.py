"""Transactions: loading, per-user isolation, time periods and the fixed operations.

`DataStore` is the only object that ever sees more than one user's rows. Everything else
gets a `UserScope`: a copy of one user's rows, with no reference back to the store.
No model-written code is ever executed. Each operation takes a scope and validated
arguments and returns a dict that charts, text and the hallucination check all share.

Key names matter to that check: `*_pct` is a percentage; `*count`, `months_requested`,
`top_n` and `rolling_window` are counts; other numbers are dollars.
Positive amounts are money out, negative are money in, so refunds count as income.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


# ---- Loading and isolation -------------------------------------------------------------------

REQUIRED_COLUMNS = ["user_id", "user_name", "transaction_date", "transaction_amount",
                    "transaction_category_detail", "merchant_name"]


def load_transactions(path: str | Path) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name="Transactions")


@dataclass(frozen=True)
class UserScope:
    user_id: str
    user_name: str
    df: pd.DataFrame  # this user's rows only
    as_of: pd.Timestamp
    categories: tuple[str, ...]  # the dataset's category taxonomy, no user data
    fingerprint: str  # changes when the user's rows change

    @property
    def data_start(self) -> pd.Timestamp:
        return self.df["date"].min()


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"transactions are missing columns: {missing}")
    if df.empty:
        raise ValueError("transactions are empty")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("transactions contain missing values")
    codes = df["transaction_category_detail"].astype(str).str.upper().str.rsplit("_", n=1)
    dates = pd.to_datetime(df["transaction_date"]).dt.normalize()
    return pd.DataFrame({
        "user_id": df["user_id"].astype(str),
        "user_name": df["user_name"].astype(str),
        "date": dates,
        "month": dates.dt.to_period("M"),
        "amount": df["transaction_amount"].astype(int),
        "parent_category": codes.str[-1],
        "subcategory": codes.str[0],
        "merchant": df["merchant_name"].astype(str),
    })


class DataStore:
    def __init__(self, df: pd.DataFrame):
        clean = _prepare(df)
        self.as_of: pd.Timestamp = clean["date"].max()
        self.merchants: frozenset[str] = frozenset(clean["merchant"])
        categories = tuple(sorted(clean["parent_category"].unique()))
        self._scopes: dict[str, UserScope] = {}
        for user_id, rows in clean.groupby("user_id"):
            own = rows.sort_values("date", kind="stable").reset_index(drop=True)
            digest = hashlib.sha256(own.to_csv(index=False).encode()).hexdigest()
            self._scopes[user_id] = UserScope(
                user_id, own["user_name"].iloc[-1],
                own.drop(columns=["user_id", "user_name"]), self.as_of, categories, digest)

    def scope(self, user_id: object) -> UserScope | None:
        return self._scopes.get(user_id) if isinstance(user_id, str) else None

    @property
    def names_by_id(self) -> dict[str, str]:
        """Used by guardrails and log redaction only. Never passed to the LLM."""
        return {uid: s.user_name for uid, s in self._scopes.items()}

    @property
    def fingerprints(self) -> dict[str, str]:
        return {uid: s.fingerprint for uid, s in self._scopes.items()}


# ---- Time periods, anchored to the dataset's "today" -----------------------------------------

PERIODS = ("last_month", "last_3_months", "last_6_months", "all")


def month_name(month: pd.Period) -> str:
    return month.strftime("%B %Y")


@dataclass(frozen=True)
class Period:
    start: pd.Timestamp
    end: pd.Timestamp  # inclusive calendar day

    @property
    def months(self) -> pd.PeriodIndex:
        return pd.period_range(self.start.to_period("M"), self.end.to_period("M"), freq="M")

    @property
    def label(self) -> str:
        first, last = self.months[0], self.months[-1]
        if self.start == first.start_time and self.end == last.end_time.normalize():
            return month_name(first) if first == last else f"{month_name(first)} to {month_name(last)}"
        if self.start == self.end:
            return f"{self.start:%B} {self.start.day}, {self.start.year}"
        return (f"{self.start:%B} {self.start.day}, {self.start.year} to "
                f"{self.end:%B} {self.end.day}, {self.end.year}")

    def as_dict(self) -> dict:
        return {"label": self.label, "start": str(self.start.date()),
                "end": str(self.end.date()), "month_count": len(self.months)}


def lookback(months: int, as_of: pd.Timestamp) -> Period:
    """The latest `months` calendar months, including the current one."""
    current = as_of.to_period("M")
    return Period((current - (months - 1)).start_time, current.end_time.normalize())


def resolve(name: str, as_of: pd.Timestamp, data_start: pd.Timestamp) -> Period:
    """The brief defines last_month as the previous calendar month (November), but
    last_3_months as a window that includes the current month (October-December)."""
    current = as_of.to_period("M")
    if name == "last_month":
        return Period((current - 1).start_time, (current - 1).end_time.normalize())
    if name == "last_3_months":
        return lookback(3, as_of)
    if name == "last_6_months":
        return lookback(6, as_of)
    if name == "all":
        return Period(data_start.to_period("M").start_time, current.end_time.normalize())
    raise ValueError(f"unknown period {name!r}")


# ---- Operations ------------------------------------------------------------------------------

GROUP_COLUMNS = {"month": "month", "parent_category": "parent_category",
                 "subcategory": "subcategory", "merchant": "merchant"}
ROLLING_WINDOW = 3
# How single transactions can be ranked: (column, ascending)
PICKS = {"latest": ("date", False), "earliest": ("date", True),
         "largest": ("amount", False), "smallest": ("amount", True)}


def _pct(part: float, whole: float) -> float:
    return round(100 * float(part) / float(whole), 1) if whole else 0.0


def _in(df: pd.DataFrame, period: Period) -> pd.DataFrame:
    return df[(df["date"] >= period.start) & (df["date"] <= period.end)]


def _spending(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["amount"] > 0]


def _empty(scope: UserScope, period: Period, matching: pd.DataFrame, what: str) -> dict:
    """Explain an empty result and suggest the nearest month that does have data."""
    first, last = scope.df["date"].min(), scope.df["date"].max()
    if period.end < first or period.start > last:
        reason = (f"Your transactions run from {first:%B} {first.day}, {first.year} to "
                  f"{last:%B} {last.day}, {last.year}, so there is no data for {period.label}.")
    else:
        reason = f"There are no {what} transactions for {period.label}."
    months = sorted(matching["month"].unique())
    target = period.months[-1]
    nearest = min(months, key=lambda m: abs((m - target).n)) if months else None
    return {"status": "empty", "period": period.as_dict(), "reason": reason,
            "suggested_period": month_name(nearest) if nearest is not None else None,
            "months_with_data": [month_name(m) for m in months]}


def category_breakdown(scope: UserScope, period: str = "last_3_months", top_n: int = 7) -> dict:
    window = resolve(period, scope.as_of, scope.data_start)
    spending = _spending(scope.df)
    rows = _in(spending, window)
    if rows.empty:
        return _empty(scope, window, spending, "spending")
    totals = rows.groupby("parent_category")["amount"].sum().sort_values(ascending=False)
    total = int(totals.sum())
    items = [(str(k), int(v)) for k, v in totals.head(top_n).items()]
    if len(totals) > top_n:
        items.append(("OTHER", int(totals.iloc[top_n:].sum())))
    return {"status": "ok", "period": window.as_dict(), "top_n": top_n, "total_spend": total,
            "transaction_count": len(rows), "category_count": len(totals),
            "categories": [{"parent_category": k, "amount": v, "share_pct": _pct(v, total)}
                           for k, v in items]}


def monthly_trend(scope: UserScope, months: int = 6, category_filter: str | None = None) -> dict:
    window = lookback(months, scope.as_of)
    spending = _spending(scope.df)
    if category_filter:
        spending = spending[spending["parent_category"] == category_filter]
    rows = _in(spending, window)
    if rows.empty:
        return _empty(scope, window, spending, f"{category_filter or 'spending'}")
    # Average over the full history so the first displayed months are correct, and count
    # months without spending as zero. Months before the user's first data are not zeros.
    history = pd.period_range(scope.data_start.to_period("M"), scope.as_of.to_period("M"), freq="M")
    totals = spending.groupby("month")["amount"].sum().reindex(history, fill_value=0)
    rolling = totals.rolling(ROLLING_WINDOW).mean()
    shown = totals[totals.index >= window.months[0]]
    result = {
        "status": "ok", "period": Period(max(window.start, history[0].start_time), window.end).as_dict(),
        "parent_category": category_filter, "months_requested": months,
        "rolling_window": ROLLING_WINDOW, "transaction_count": len(rows),
        "total_spend": int(shown.sum()), "average_monthly_spend": round(float(shown.mean()), 2),
        "highest_month": {"month": month_name(shown.idxmax()), "total_spend": int(shown.max())},
        "lowest_month": {"month": month_name(shown.idxmin()), "total_spend": int(shown.min())},
        "months": [{"month": month_name(m), "total_spend": int(v),
                    "rolling_average": None if pd.isna(rolling[m]) else round(float(rolling[m]), 2)}
                   for m, v in shown.items()],
    }
    if len(shown) > 1:
        change = int(shown.iloc[-1] - shown.iloc[-2])
        result["latest_vs_previous"] = {
            "latest": month_name(shown.index[-1]), "previous": month_name(shown.index[-2]),
            "change_amount": change,
            "change_pct": _pct(change, shown.iloc[-2]) if shown.iloc[-2] else None}
    return result


def income_vs_expense(scope: UserScope, months: int = 6) -> dict:
    window = lookback(months, scope.as_of)
    rows = _in(scope.df, window)
    if rows.empty:
        return _empty(scope, window, scope.df, "income or spending")
    shown = Period(max(window.start, scope.data_start.to_period("M").start_time), window.end)
    income = -rows[rows["amount"] < 0].groupby("month")["amount"].sum()
    expense = _spending(rows).groupby("month")["amount"].sum()
    table = pd.DataFrame({"income": income, "expense": expense}).reindex(shown.months).fillna(0).astype(int)
    net = table["income"] - table["expense"]
    total_in, total_out = int(table["income"].sum()), int(table["expense"].sum())
    return {"status": "ok", "period": shown.as_dict(), "months_requested": months,
            "transaction_count": len(rows), "total_income": total_in, "total_expense": total_out,
            "net_savings": total_in - total_out,
            "savings_rate_pct": _pct(total_in - total_out, total_in) if total_in else None,
            "average_monthly_net": round(float(net.mean()), 2),
            "negative_month_count": int((net < 0).sum()),
            "months": [{"month": month_name(m), "income": int(r.income), "expense": int(r.expense),
                        "net": int(r.income - r.expense)} for m, r in table.iterrows()]}


def top_subcategories(scope: UserScope, parent_category: str, period: str = "last_3_months",
                      top_n: int = 5) -> dict:
    window = resolve(period, scope.as_of, scope.data_start)
    spending = _spending(scope.df)
    spending = spending[spending["parent_category"] == parent_category]
    rows = _in(spending, window)
    if rows.empty:
        return _empty(scope, window, spending, parent_category)
    # A single subcategory would give a one-bar chart that says nothing, so show merchants.
    by = "subcategory" if rows["subcategory"].nunique() > 1 else "merchant"
    grouped = rows.groupby(by)["amount"].agg(["sum", "size"]).sort_values("sum", ascending=False)
    total = int(rows["amount"].sum())
    return {"status": "ok", "period": window.as_dict(), "parent_category": parent_category,
            "grouped_by": by, "top_n": top_n, "total_spend": total, "transaction_count": len(rows),
            "items": [{"name": str(k), "amount": int(r["sum"]), "share_pct": _pct(r["sum"], total),
                       "transaction_count": int(r["size"])} for k, r in grouped.head(top_n).iterrows()]}


def query_transactions(scope: UserScope, period: str = "all", start_date: str | None = None,
                       end_date: str | None = None, direction: str = "spending",
                       parent_category: str | None = None, subcategory: str | None = None,
                       merchant: str | None = None, min_amount: int | None = None,
                       max_amount: int | None = None, group_by: str = "none",
                       aggregate: str = "sum", sort: str = "desc", top_n: int = 10,
                       pick: str | None = None) -> dict:
    """Filter -> group -> aggregate -> sort -> top-n. Explicit dates override `period`.

    Ungrouped results list single transactions, ranked here so the model never has to:
    only the `pick` list when one is asked for, otherwise all four.
    """
    window = resolve(period, scope.as_of, scope.data_start)
    if start_date or end_date:
        start = pd.Timestamp(start_date) if start_date else scope.data_start
        end = pd.Timestamp(end_date) if end_date else max(scope.as_of, start)
        if start > end:
            raise ValueError("start_date must not be after end_date")
        window = Period(start, end)
    df = scope.df
    df = df[df["amount"] > 0] if direction == "spending" else df[df["amount"] < 0]
    df = df.assign(amount=df["amount"].abs())
    if parent_category:
        df = df[df["parent_category"] == parent_category]
    if subcategory:
        df = df[df["subcategory"] == subcategory.upper()]
    if merchant:
        df = df[df["merchant"].str.contains(merchant, case=False, regex=False)]
    if min_amount is not None:
        df = df[df["amount"] >= min_amount]
    if max_amount is not None:
        df = df[df["amount"] <= max_amount]
    rows = _in(df, window)
    if rows.empty:
        what = " ".join(x for x in (merchant, subcategory, parent_category) if x) or direction
        return _empty(scope, window, df, what)

    result = {"status": "ok", "period": window.as_dict(), "direction": direction,
              "parent_category": parent_category, "subcategory": subcategory,
              "merchant_filter": merchant, "group_by": group_by, "aggregate": aggregate,
              "transaction_count": len(rows), "total_amount": int(rows["amount"].sum())}
    # Counts must not be stored under a dollar key.
    value_key = "count" if aggregate == "count" else "amount"
    if group_by == "none":
        value = rows["amount"].agg(aggregate)
        result[value_key] = int(value) if aggregate == "count" else round(float(value), 2)
        shown = min(top_n, 5)
        for name in [pick] if pick else PICKS:
            column, ascending = PICKS[name]
            # Dates have no time, so keep every transaction that ties on the last day shown.
            keep = "all" if column == "date" else "first"
            picked = (rows.nsmallest if ascending else rows.nlargest)(shown, column, keep=keep)
            result[f"{name}_transactions"] = [{"date": str(r.date.date()), "merchant": r.merchant, "amount": int(r.amount),
                            "parent_category": r.parent_category} for r in picked.itertuples()]
    else:
        grouped = rows.groupby(GROUP_COLUMNS[group_by])["amount"].agg(aggregate)
        grouped = grouped.sort_values(ascending=sort == "asc").head(top_n)
        result["top_n"] = top_n
        result["rows"] = [
            {group_by: month_name(k) if group_by == "month" else str(k),
             value_key: int(v) if aggregate == "count" else round(float(v), 2)}
            for k, v in grouped.items()]
    return result


def build_profile(scope: UserScope) -> dict:
    spending = _spending(scope.df)
    totals = spending.groupby("parent_category")["amount"].sum().sort_values(ascending=False)
    month_count = len(pd.period_range(scope.data_start.to_period("M"), scope.as_of.to_period("M"), freq="M"))
    return {"user_name": scope.user_name,
            "date_range": {"start": str(scope.df["date"].min().date()), "end": str(scope.df["date"].max().date())},
            "transaction_count": len(scope.df),
            "average_monthly_spend": round(float(spending["amount"].sum()) / month_count, 2),
            "top_categories": [{"parent_category": str(k), "amount": int(v), "share_pct": _pct(v, totals.sum())}
                               for k, v in totals.head(5).items()]}
