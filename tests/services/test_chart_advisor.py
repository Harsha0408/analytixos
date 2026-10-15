import pandas as pd

from app.services.analytics.chart_advisor import ChartAdvisor


class Cursor:
    def execute(self, sql, params=None):
        self.sql = sql
        self.params = params
    def fetchone(self):
        return ({"structured_output": {"charts": [{"title": "Score by status", "chart_type": "bar", "x": "STATUS", "y": "SCORE", "aggregation": "mean", "reason": "Compare observed scores across categories."}]}},)
    def close(self): pass

class Connection:
    def __init__(self): self.c = Cursor()
    def cursor(self): return self.c


def test_chart_advisor_validates_columns_and_chart_type():
    frame = pd.DataFrame({"STATUS": ["A", "B"], "SCORE": [10, 20]})
    result = ChartAdvisor(Connection()).recommend(frame)
    assert result[0]["chart_type"] == "bar"
    assert result[0]["x"] == "STATUS"


def test_chart_advisor_changes_sparse_timestamp_recommendation_to_bar():
    class LineCursor(Cursor):
        def fetchone(self):
            return ({"structured_output": {"charts": [{
                "title": "Amount over time", "chart_type": "line", "x": "EVENT_AT",
                "y": "AMOUNT", "aggregation": "sum", "reason": "Trend over time.",
            }]}},)

    class LineConnection:
        def cursor(self): return LineCursor()

    frame = pd.DataFrame({
        "EVENT_AT": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-03"],
        "AMOUNT": [5, 10, 2, 8],
    })
    result = ChartAdvisor(LineConnection()).recommend(frame, "Compare amount by event date")
    assert result[0]["recommended_chart_type"] == "line"
    assert result[0]["chart_type"] == "bar"
    assert "does not ask for a trend" in result[0]["quality_note"].lower()


def test_chart_advisor_respects_share_intent_for_pie_and_exact_comparison_for_bar():
    class PieCursor(Cursor):
        def fetchone(self):
            return ({"structured_output": {"charts": [{
                "title": "Amount mix", "chart_type": "pie", "x": "CHANNEL",
                "y": "AMOUNT", "aggregation": "sum", "reason": "Mix.",
            }]}},)

    class PieConnection:
        def cursor(self): return PieCursor()

    frame = pd.DataFrame({"CHANNEL": ["NEFT", "CARD", "UPI"], "AMOUNT": [10, 20, 30]})
    advisor = ChartAdvisor(PieConnection())
    share = advisor.recommend(frame, "Show the share of total amount by channel")
    assert share[0]["chart_type"] == "pie"
    comparison = advisor.recommend(frame, "Compare exact amount by channel")
    assert comparison[0]["chart_type"] == "bar"


def test_chart_advisor_rejects_part_to_whole_chart_for_average_aggregation():
    class AveragePieCursor(Cursor):
        def fetchone(self):
            return ({"structured_output": {"charts": [{
                "title": "Average amount mix", "chart_type": "pie", "x": "CHANNEL",
                "y": "AMOUNT", "aggregation": "mean", "reason": "Mix of average amounts.",
            }]}},)

    class AveragePieConnection:
        def cursor(self): return AveragePieCursor()

    frame = pd.DataFrame({"CHANNEL": ["A", "B", "C"], "AMOUNT": [10, 20, 30]})
    result = ChartAdvisor(AveragePieConnection()).recommend(frame, "Show the share of total amount by channel")
    assert result[0]["recommended_chart_type"] == "pie"
    assert result[0]["chart_type"] == "bar"
    assert "not a part-to-whole" in result[0]["quality_note"]


def test_chart_advisor_deduplicates_same_semantic_view_across_chart_types():
    frame = pd.DataFrame({
        "CHANNEL": ["A", "B", "C"],
        "AMOUNT": [10, 20, 30],
        "STATUS": ["open", "closed", "open"],
    })
    charts = [
        {"title": "Amount by channel", "chart_type": "bar", "x": "CHANNEL", "y": "AMOUNT", "aggregation": "sum", "reason": "Exact comparison."},
        {"title": "Amount composition", "chart_type": "pie", "x": "CHANNEL", "y": "AMOUNT", "aggregation": "sum", "reason": "Same metric and dimension."},
        {"title": "Amount by status", "chart_type": "bar", "x": "STATUS", "y": "AMOUNT", "aggregation": "sum", "reason": "A distinct category comparison."},
    ]
    selected = ChartAdvisor._rank_recommendations(charts, frame, "Compare amount by channel")
    channel_views = [item for item in selected if item.get("x") == "CHANNEL" and item.get("y") == "AMOUNT"]
    assert len(channel_views) == 1
