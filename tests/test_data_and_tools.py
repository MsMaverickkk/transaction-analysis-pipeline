import pandas as pd
import pytest

from conftest import JOSE, MARCUS, SARAH
from txn_pipeline import data as ops, llm
from txn_pipeline.data import resolve
from txn_pipeline.tools import ToolExecutor, parse_arguments


def raw(df, user, start, end, category=None):
    rows = df[(df.user_id == user) & df.transaction_date.between(start, end) & (df.transaction_amount > 0)]
    return rows if category is None else rows[rows.transaction_category_detail.str.endswith("_" + category)]


@pytest.mark.parametrize("name,start,end", [
    ("last_month", "2025-11-01", "2025-11-30"), ("last_3_months", "2025-10-01", "2025-12-31"),
    ("last_6_months", "2025-07-01", "2025-12-31"), ("all", "2025-05-01", "2025-12-31")])
def test_periods_follow_the_brief(store, name, start, end):
    period = resolve(name, store.as_of, store.scope(JOSE).data_start)
    assert (str(period.start.date()), str(period.end.date())) == (start, end)


@pytest.mark.parametrize("user", [JOSE, SARAH, MARCUS])
def test_totals_match_raw_rows(store, df, user):
    scope = store.scope(user)
    breakdown = ops.category_breakdown(scope, "last_3_months", top_n=2)
    expected = raw(df, user, "2025-10-01", "2025-12-31").transaction_amount.sum()
    assert breakdown["total_spend"] == expected == sum(c["amount"] for c in breakdown["categories"])
    assert breakdown["categories"][-1]["parent_category"] == "OTHER"
    income = ops.income_vs_expense(scope, 24)
    assert income["net_savings"] == -df[df.user_id == user].transaction_amount.sum()
    food = ops.top_subcategories(scope, "FOOD", "all")
    assert food["total_spend"] == raw(df, user, "2025-01-01", "2025-12-31", "FOOD").transaction_amount.sum()


def test_rolling_average_uses_months_before_the_window(store, df):
    july = ops.monthly_trend(store.scope(JOSE), 6)["months"][0]
    expected = raw(df, JOSE, "2025-05-01", "2025-07-31").transaction_amount.sum() / 3
    assert july["month"] == "July 2025" and july["rolling_average"] == pytest.approx(expected, abs=0.01)


def test_months_without_spending_count_as_zero(store):
    trend = ops.monthly_trend(store.scope(JOSE), 6, "FOOD")
    assert [m["total_spend"] for m in trend["months"]] == [0, 0, 30, 0, 12, 0]


def test_query_filters_group_and_sort(store, df):
    result = ops.query_transactions(store.scope(SARAH), group_by="merchant", aggregate="sum", top_n=3)
    expected = raw(df, SARAH, "2025-01-01", "2025-12-31").groupby("merchant_name").transaction_amount.sum().nlargest(3)
    assert [(r["merchant"], r["amount"]) for r in result["rows"]] == list(expected.items())


def test_empty_result_suggests_nearest_month(store):
    result = ops.query_transactions(store.scope(MARCUS), parent_category="TRAVEL",
                                    start_date="2025-10-01", end_date="2025-10-31")
    assert result["status"] == "empty" and result["suggested_period"] == "July 2025"


@pytest.mark.parametrize("name,args,expected", [
    ("no_such_tool", {}, "unknown tool"),
    ("plot_category_breakdown", {"period": "last_year"}, "must be one of"),
    ("plot_category_breakdown", {"top_n": 0}, "between"), ("plot_category_breakdown", {"top_n": True}, "integer"),
    ("plot_monthly_spending_trend", {"months": 9999}, "between"),
    ("plot_top_subcategories", {}, "missing"), ("plot_top_subcategories", {"parent_category": "INCOME"}, "one of"),
    ("query_transactions", {"code": "import os"}, "unknown arguments"),
    ("query_transactions", {"start_date": "2025-02-30"}, "real date"),
    ("query_transactions", {"start_date": "2025-12-01", "end_date": "2025-11-01"}, "after"),
    ("query_transactions", {"group_by": "user_id"}, "one of"), ("query_transactions", ["x"], "object")])
def test_bad_tool_calls_return_errors(store, tmp_path, name, args, expected):
    result = ToolExecutor(store.scope(JOSE), str(tmp_path)).execute(name, args)
    assert result["status"] == "error" and expected in result["error"]


def test_merchant_filter_is_literal_text(store, tmp_path):
    result = ToolExecutor(store.scope(JOSE), str(tmp_path)).execute("query_transactions", {"merchant": ".*"})
    assert result["status"] == "empty"


def test_lenient_but_safe_coercion(store, tmp_path):
    tools = ToolExecutor(store.scope(JOSE), str(tmp_path))
    result = tools.execute("plot_top_subcategories", {"parent_category": "food", "period": "ALL", "top_n": "3"})
    assert result["parent_category"] == "FOOD" and result["top_n"] == 3 and result["chart_created"]
    assert tools.charts[0].endswith(f"{JOSE}_top_subcategories_food_2025-05_to_2025-12.png")


def test_chart_failure_keeps_the_numbers(store, tmp_path, monkeypatch):
    def broken(*_):
        raise RuntimeError("no fonts")
    monkeypatch.setattr("txn_pipeline.tools.draw_breakdown", broken)
    tools = ToolExecutor(store.scope(JOSE), str(tmp_path))
    result = tools.execute("plot_category_breakdown", {})
    assert result["total_spend"] and not result["chart_created"] and tools.flags == ["chart_render_failed"]


def test_parse_arguments():
    assert parse_arguments("") == {} and parse_arguments('{"a": 1}') == {"a": 1}
    for bad in ('{"a": ', "[1]", '"x"'):
        with pytest.raises(ValueError):
            parse_arguments(bad)


def test_bad_input_data_is_rejected(df):
    from txn_pipeline.data import DataStore
    for broken in (df.drop(columns="merchant_name"), df.head(0), df.assign(user_id=pd.NA)):
        with pytest.raises(ValueError):
            DataStore(broken)


def test_latest_transactions_are_newest_first_and_differ_from_largest(store, df):
    result = ops.query_transactions(store.scope(JOSE))
    dates = [t["date"] for t in result["latest_transactions"]]
    assert dates == sorted(dates, reverse=True)
    assert dates[0] == str(store.scope(JOSE).df.query("amount > 0")["date"].max().date())
    assert result["latest_transactions"] != result["largest_transactions"]


@pytest.mark.parametrize("prompt,is_recent", [
    ("whats my last purchase", True), ("show my latest 5 transactions", True),
    ("my most recent food purchase", True), ("whats my last expense?", True), ("last month purchases", False), ("last 3 months purchases", False)])
def test_offline_plan_recognises_recent_purchases(store, prompt, is_recent):
    name, args = llm.plan(prompt, store.scope(JOSE).as_of)[0]
    assert (name == "query_transactions" and args["period"] == "all") is is_recent


def test_each_pick_is_ranked_in_code_and_keeps_same_day_ties(store):
    scope = store.scope(MARCUS)
    december = {"start_date": "2025-12-01", "end_date": "2025-12-31"}
    first = ops.query_transactions(scope, **december, pick="earliest", top_n=1)
    assert {(t["date"], t["merchant"]) for t in first["earliest_transactions"]} == {
        ("2025-12-01", "Spectrum"), ("2025-12-01", "Adobe")}
    assert "largest_transactions" not in first  # nothing else to confuse it with
    everything = ops.query_transactions(scope, **december)
    amounts = scope.df.query("amount > 0 and date >= '2025-12-01'")["amount"]
    assert everything["smallest_transactions"][0]["amount"] == amounts.min()
    assert everything["largest_transactions"][0]["amount"] == amounts.max()


@pytest.mark.parametrize("prompt,pick", [
    ("whats my first expense in December", "earliest"), ("my biggest purchase in December", "largest"),
    ("smallest purchase in December", "smallest"), ("last expense in December", "latest")])
def test_offline_plan_ranks_within_a_named_month(store, prompt, pick):
    name, args = llm.plan(prompt, store.scope(MARCUS).as_of)[0]
    assert args == {"start_date": "2025-12-01", "end_date": "2025-12-31", "pick": pick}


def test_biggest_expense_category_still_draws_the_breakdown(store):
    assert llm.plan("biggest expense category", store.scope(JOSE).as_of)[0][0] == "plot_category_breakdown"
