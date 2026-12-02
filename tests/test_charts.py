import unittest
from unittest.mock import patch

import pandas as pd
import plotly.graph_objects as go

from stock_tools import charts


class RenderChartQueueTests(unittest.TestCase):
    @patch("stock_tools.charts.save_chat_message")
    @patch("stock_tools.charts.yf.download")
    @patch("stock_tools.charts.st")
    def test_renders_daily_monthly_and_quarterly_moving_averages(
        self, mock_streamlit, mock_download, _mock_save_chat
    ):
        dates = pd.date_range("2025-01-01", periods=300)
        prices = pd.Series(range(1, 301), index=dates, dtype=float)
        prices.iloc[35] = float("nan")
        history = pd.DataFrame(
            {
                "Open": prices,
                "High": prices,
                "Low": prices,
                "Close": prices,
            },
            index=dates,
        )
        mock_download.return_value = history
        mock_streamlit.session_state.__contains__.return_value = True
        mock_streamlit.session_state.render_chart_queue = [
            {"symbol": "2330.TW", "period": "6mo"}
        ]
        mock_streamlit.session_state.messages = []

        charts.render_chart_queue("session-id")

        figure = mock_streamlit.plotly_chart.call_args.args[0]
        mock_download.assert_called_once_with(
            "2330.TW", period="1y", progress=False
        )
        self.assertEqual(
            pd.Timestamp(figure.layout.xaxis.range[0]),
            dates[-1] - pd.DateOffset(months=6),
        )
        self.assertEqual(
            [trace.name for trace in figure.data],
            ["2330.TW", "5 日線", "10 日線", "月線", "季線"],
        )
        last_averages = [trace.y[-1] for trace in figure.data[1:]]
        self.assertEqual(last_averages, [298.0, 295.5, 290.5, 270.5])
        for trace, window in zip(figure.data[1:], (5, 10, 20, 60)):
            self.assertEqual(len(trace.x), 299)
            self.assertFalse(pd.isna(trace.y[window - 1 :]).any())
        self.assertTrue(figure.layout.showlegend)
        self.assertEqual(figure.layout.legend.orientation, "h")

    @patch("stock_tools.charts.st")
    def test_restores_legacy_chart_with_moving_averages(self, mock_streamlit):
        dates = pd.date_range("2026-01-01", periods=70)
        prices = pd.Series(range(1, 71), index=dates, dtype=float)
        legacy_figure = go.Figure(
            data=[
                go.Candlestick(
                    x=dates,
                    open=prices,
                    high=prices,
                    low=prices,
                    close=prices,
                    name="2330.TW",
                )
            ]
        )

        charts.render_saved_chart(legacy_figure.to_json())

        restored_figure = mock_streamlit.plotly_chart.call_args.args[0]
        self.assertEqual(
            [trace.name for trace in restored_figure.data],
            ["2330.TW", "5 日線", "10 日線", "月線", "季線"],
        )


if __name__ == "__main__":
    unittest.main()
