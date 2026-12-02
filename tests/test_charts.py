import unittest
from unittest.mock import patch

import pandas as pd

from stock_tools import charts


class RenderChartQueueTests(unittest.TestCase):
    @patch("stock_tools.charts.save_chat_message")
    @patch("stock_tools.charts.yf.download")
    @patch("stock_tools.charts.st")
    def test_renders_daily_monthly_and_quarterly_moving_averages(
        self, mock_streamlit, mock_download, _mock_save_chat
    ):
        dates = pd.date_range("2026-01-01", periods=70)
        prices = pd.Series(range(1, 71), index=dates, dtype=float)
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
        self.assertEqual(
            [trace.name for trace in figure.data],
            ["2330.TW", "5 日線", "10 日線", "月線", "季線"],
        )
        self.assertEqual(
            [trace.y[-1] for trace in figure.data[1:]],
            [68.0, 65.5, 60.5, 40.5],
        )


if __name__ == "__main__":
    unittest.main()
