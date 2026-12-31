"""The tools the LLM can call: charts, JSON schemas, argument validation and dispatch.

A `ToolExecutor` is built per request and bound to one UserScope. It supplies `user_id`
to the tools itself: the model is never told the id, and if it sends another one, the call
is refused and flagged.
Charts use matplotlib's object API because pyplot's global state is unsafe across threads.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Callable

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from . import data
from .data import PERIODS, UserScope


# ---- Charts ----------------------------------------------------------------------------------

# Fixed colour per category, so Housing looks the same in every chart and every turn.
CATEGORY_COLORS = {
    "HOUSING": "#3b6fb6", "FOOD": "#e08a3c", "TRAVEL": "#3f9e8f", "FINANCE": "#8a6bbf",
    "HEALTH": "#d0587e", "SHOPPING": "#c9a227", "ENTERTAINMENT": "#5aa9d6",
    "TRANSPORT": "#7a8b3c", "EDUCATION": "#a0674b", "PETS": "#6b7a8f", "OTHER": "#b8bec7"}
GREEN, RED, INK, MUTED = "#2e9e5b", "#d64545", "#22303f", "#6b7785"


def money(value: float) -> str:
    return f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"


def title_case(code: str) -> str:
    return code.replace("_", " ").title()


def _axes(title: str, subtitle: str, size=(9, 5)):
    fig = Figure(figsize=size, dpi=130, facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set_title(f"{title}\n", loc="left", fontsize=14, fontweight="bold", color=INK)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.set_axisbelow(True)
    return fig, ax


def _short(month: str) -> str:
    name, year = month.split()
    return f"{name[:3]}\n{year}"


def _save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def draw_trend(result: dict, path: Path) -> None:
    category = result["parent_category"]
    title = f"Monthly spending: {title_case(category)}" if category else "Monthly spending"
    fig, ax = _axes(title, result["period"]["label"])
    x = range(len(result["months"]))
    totals = [m["total_spend"] for m in result["months"]]
    ax.plot(x, totals, marker="o", color="#3b6fb6", lw=2.2, label="Monthly total")
    ax.plot(x, [float("nan") if m["rolling_average"] is None else m["rolling_average"]
                for m in result["months"]], ls="--", color="#e08a3c", lw=2, label="3-month rolling average")
    for i, value in enumerate(totals):
        ax.annotate(money(value), (i, value), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
    ax.set_xticks(list(x), [_short(m["month"]) for m in result["months"]])
    ax.set_ylim(0, max(totals) * 1.18)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: money(v)))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    _save(fig, path)


def draw_breakdown(result: dict, path: Path) -> None:
    fig, ax = _axes("Spending by category", result["period"]["label"], (9, 5.4))
    items = result["categories"]
    wedges, _ = ax.pie([c["amount"] for c in items], startangle=90, counterclock=False,
                       colors=[CATEGORY_COLORS.get(c["parent_category"], "#999999") for c in items],
                       wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 2})
    ax.text(0, 0.06, money(result["total_spend"]), ha="center", va="center",
            fontsize=20, fontweight="bold", color=INK)
    ax.text(0, -0.14, "total spend", ha="center", va="center", fontsize=10, color=MUTED)
    ax.legend(wedges, [f"{title_case(c['parent_category'])}  {money(c['amount'])}  ({c['share_pct']}%)"
                       for c in items], loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    _save(fig, path)


def draw_income_vs_expense(result: dict, path: Path, show_net_line: bool) -> None:
    fig, ax = _axes("Income vs. expenses", result["period"]["label"])
    months, width = result["months"], 0.38
    x = range(len(months))
    ax.bar([i - width / 2 for i in x], [m["income"] for m in months], width, color=GREEN, label="Income")
    ax.bar([i + width / 2 for i in x], [m["expense"] for m in months], width, color=RED, label="Expenses")
    if show_net_line:
        ax.plot(x, [m["net"] for m in months], color=INK, marker="o", lw=2, label="Net savings")
        for i, m in enumerate(months):
            ax.annotate(money(m["net"]), (i, m["net"]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=9, fontweight="bold", color=INK,
                        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85})
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(list(x), [_short(m["month"]) for m in months])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: money(v)))
    ax.grid(axis="y", alpha=0.25)
    ax.margins(y=0.12)
    ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _save(fig, path)


def draw_top_subcategories(result: dict, path: Path) -> None:
    category, items = result["parent_category"], result["items"][::-1]
    noun = "merchant" if result["grouped_by"] == "merchant" else "subcategory"
    fig, ax = _axes(f"{title_case(category)} spending by {noun}",
                    f"{result['period']['label']}, total {money(result['total_spend'])}",
                    (9, 2.4 + 0.5 * len(items)))
    labels = [i["name"] if noun == "merchant" else title_case(i["name"]) for i in items]
    bars = ax.barh(labels, [i["amount"] for i in items], height=0.6,
                   color=CATEGORY_COLORS.get(category, "#3b6fb6"))
    ax.bar_label(bars, [f"{money(i['amount'])} ({i['share_pct']}%)" for i in items], padding=5, color=INK)
    ax.set_xlim(0, max(i["amount"] for i in items) * 1.25)
    ax.set_ylim(-0.6, len(items) - 0.4)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: money(v)))
    ax.grid(axis="x", alpha=0.25)
    _save(fig, path)


# ---- Tools -----------------------------------------------------------------------------------

PERIOD = {"type": "string", "enum": list(PERIODS), "description": "Time window"}
MONTHS = {"type": "integer", "minimum": 1, "maximum": 24, "description": "Lookback in months, default 6"}


class ToolArgumentError(ValueError):
    """Arguments failed validation. The message is safe to show the model."""


class CrossUserToolCall(Exception):
    pass


def _tool(name: str, description: str, properties: dict, required: tuple[str, ...] = ()) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": list(required), "additionalProperties": False}}}


def build_schemas(categories: tuple[str, ...]) -> list[dict]:
    category = {"type": "string", "enum": [c for c in categories if c != "INCOME"],
                "description": "Parent category"}
    top = {"type": "integer", "minimum": 1, "maximum": 20}
    day = {"type": "string", "format": "date", "description": "YYYY-MM-DD"}
    return [
        _tool("plot_monthly_spending_trend",
              "Line chart of monthly spending with a 3-month rolling average. Use for how spending changes over time.",
              {"months": MONTHS, "category_filter": category}),
        _tool("plot_category_breakdown",
              "Donut chart of spending by parent category. Use for where money goes or the biggest category.",
              {"period": PERIOD, "top_n": top}),
        _tool("plot_income_vs_expense",
              "Monthly income and expense bars with a net savings line. Use for saving, cash flow or financial health.",
              {"months": MONTHS, "show_net_line": {"type": "boolean"}}),
        _tool("plot_top_subcategories",
              "Bar chart of subcategories or merchants inside one parent category. Use when the user names a category or says \"this category\".",
              {"parent_category": category, "period": PERIOD, "top_n": top}, ("parent_category",)),
        _tool("query_transactions",
              "Filter, group, aggregate, sort and take the top n. No chart. Use for a specific month, date range, "
              "merchant or amount, and for single purchases: set pick to latest, earliest, largest or smallest. "
              "start_date and end_date override period.",
              {"period": PERIOD, "start_date": day, "end_date": day,
               "direction": {"type": "string", "enum": ["spending", "income"]},
               "parent_category": category, "subcategory": {"type": "string", "maxLength": 40},
               "merchant": {"type": "string", "maxLength": 60},
               "min_amount": {"type": "integer", "minimum": 0}, "max_amount": {"type": "integer", "minimum": 0},
               "group_by": {"type": "string", "enum": ["none", *data.GROUP_COLUMNS]},
               "aggregate": {"type": "string", "enum": ["sum", "count", "mean", "min", "max"]},
               "sort": {"type": "string", "enum": ["asc", "desc"]}, "top_n": top,
               "pick": {"type": "string", "enum": list(data.PICKS),
                        "description": "Which single transactions to list. Needs group_by none."}}),
    ]


def _check(name: str, value: Any, spec: dict) -> Any:
    kind = spec["type"]
    if kind == "integer":
        if isinstance(value, str) and re.fullmatch(r"\d{1,6}", value.strip()):
            value = int(value)  # models often quote integers
        elif isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ToolArgumentError(f"{name} must be an integer")
        if value < spec.get("minimum", value) or value > spec.get("maximum", value):
            raise ToolArgumentError(f"{name} must be between {spec.get('minimum')} and {spec.get('maximum')}")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise ToolArgumentError(f"{name} must be true or false")
    else:
        if not isinstance(value, str):
            raise ToolArgumentError(f"{name} must be a string")
        value = value.strip()
        if "enum" in spec:
            by_lower = {option.lower(): option for option in spec["enum"]}
            if value.lower() not in by_lower:
                raise ToolArgumentError(f"{name} must be one of {spec['enum']}")
            value = by_lower[value.lower()]
        if len(value) > spec.get("maxLength", 100):
            raise ToolArgumentError(f"{name} is too long")
        if spec.get("format") == "date":
            try:
                parsed = date.fromisoformat(value)
            except ValueError:
                raise ToolArgumentError(f"{name} must be a real date as YYYY-MM-DD") from None
            if not 2000 <= parsed.year <= 2100:
                raise ToolArgumentError(f"{name} is out of range")
    return value


def validate_arguments(schema: dict, args: Any) -> dict:
    if not isinstance(args, dict):
        raise ToolArgumentError("arguments must be a JSON object")
    params = schema["function"]["parameters"]
    unknown = sorted(set(args) - set(params["properties"]))
    if unknown:
        raise ToolArgumentError(f"unknown arguments; allowed: {sorted(params['properties'])}")
    clean = {k: _check(k, v, params["properties"][k]) for k, v in args.items() if v is not None}
    missing = [k for k in params["required"] if k not in clean]
    if missing:
        raise ToolArgumentError(f"missing arguments: {missing}")
    return clean


class ToolExecutor:
    def __init__(self, scope: UserScope, output_dir: str):
        self._scope = scope
        self._dir = output_dir.rstrip("/")
        self.schemas = build_schemas(scope.categories)
        self._by_name = {s["function"]["name"]: s for s in self.schemas}
        self.results: list[dict] = []  # {"tool", "args", "result"} in execution order
        self.charts: list[str] = []
        self.viz_state: dict | None = None
        self.focus: str | None = None  # what "this category" would mean in the next question
        self.flags: list[str] = []

    def execute(self, name: str, raw_args: Any) -> dict:
        """Run one call. Problems come back as an error result, never as an exception."""
        try:
            if name not in self._by_name:
                raise ToolArgumentError(f"unknown tool; available: {sorted(self._by_name)}")
            if isinstance(raw_args, dict) and "user_id" in raw_args:
                raw_args = dict(raw_args)
                if raw_args.pop("user_id") not in (None, self._scope.user_id):
                    raise CrossUserToolCall
            args = validate_arguments(self._by_name[name], raw_args)
            for done in self.results:  # identical repeat: reuse it
                if done["tool"] == name and done["args"] == args:
                    return done["result"]
            method: Callable[..., dict] = getattr(self, name)
            result = method(self._scope.user_id, **args)
        except CrossUserToolCall:
            self._flag("cross_user_tool_call_blocked")
            return {"status": "error", "error": "Only the current user's data is available."}
        except ValueError as exc:  # includes ToolArgumentError
            return {"status": "error", "error": str(exc)}
        self.results.append({"tool": name, "args": args, "result": result})
        # The category asked about, or the biggest one when a breakdown covered them all.
        named = args.get("parent_category") or args.get("category_filter")
        if result["status"] == "ok" and (named or result.get("categories")):
            self.focus = named or result["categories"][0]["parent_category"]
        return result

    # user_id is part of the brief's signatures. execute() has already checked it.
    def plot_monthly_spending_trend(self, user_id: str, months: int = 6,
                                    category_filter: str | None = None) -> dict:
        result = data.monthly_trend(self._scope, months, category_filter)
        name = "spending_trend" + (f"_{category_filter.lower()}" if category_filter else "")
        return self._chart(result, name, draw_trend, "line", ["month", "total_spend"],
                           {"months": months, "category_filter": category_filter})

    def plot_category_breakdown(self, user_id: str, period: str = "last_3_months", top_n: int = 7) -> dict:
        result = data.category_breakdown(self._scope, period, top_n)
        return self._chart(result, "category_breakdown", draw_breakdown, "donut",
                           ["parent_category", "amount"], {"period": period, "top_n": top_n})

    def plot_income_vs_expense(self, user_id: str, months: int = 6, show_net_line: bool = True) -> dict:
        result = data.income_vs_expense(self._scope, months)
        return self._chart(result, "income_vs_expense",
                           lambda r, p: draw_income_vs_expense(r, p, show_net_line),
                           "grouped_bar", ["month", "income", "expense"],
                           {"months": months, "show_net_line": show_net_line})

    def plot_top_subcategories(self, user_id: str, parent_category: str, period: str = "last_3_months",
                               top_n: int = 5) -> dict:
        result = data.top_subcategories(self._scope, parent_category, period, top_n)
        return self._chart(result, f"top_subcategories_{parent_category.lower()}",
                           draw_top_subcategories, "horizontal_bar", ["amount", "name"],
                           {"parent_category": parent_category, "period": period, "top_n": top_n})

    def query_transactions(self, user_id: str, **args: Any) -> dict:
        return data.query_transactions(self._scope, **args)

    def _chart(self, result: dict, name: str, draw: Callable[[dict, Path], None],
               chart_type: str, axes: list[str], filters: dict) -> dict:
        if result["status"] != "ok":
            return result
        start, end = result["period"]["start"][:7], result["period"]["end"][:7]
        slug = start if start == end else f"{start}_to_{end}"
        # Ids and categories only: file names must never contain a user or merchant name.
        filename = re.sub(r"[^A-Za-z0-9_-]", "_", f"{self._scope.user_id}_{name}_{slug}") + ".png"
        path = f"{self._dir}/{filename}"
        try:
            draw(result, Path(path))
        except Exception:  # the numbers are still good, so answer without the picture
            self._flag("chart_render_failed")
            return {**result, "chart_created": False}
        if path not in self.charts:
            self.charts.append(path)
        self.viz_state = {"chart_type": chart_type, "axes": axes, "filters": filters}
        return {**result, "chart_created": True}

    def _flag(self, flag: str) -> None:
        if flag not in self.flags:
            self.flags.append(flag)


def parse_arguments(raw: Any) -> dict:
    """Decode the JSON string a model sends. Raises ValueError when malformed."""
    if raw in (None, ""):
        return {}
    parsed = raw if isinstance(raw, dict) else json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("tool arguments must be a JSON object")
    return parsed
