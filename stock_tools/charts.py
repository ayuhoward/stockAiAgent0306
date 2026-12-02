import json

import plotly.graph_objects as go
import plotly.io as pio
import pandas as pd
import streamlit as st
import yfinance as yf

from stock_tools.chat_history import save_chat_message
from stock_tools.common import normalize_symbol


CHART_DOWNLOAD_PERIODS = {
    "1d": "6mo",
    "5d": "6mo",
    "1mo": "6mo",
    "3mo": "6mo",
    "6mo": "1y",
    "1y": "2y",
    "2y": "5y",
    "5y": "10y",
    "10y": "max",
    "ytd": "2y",
    "max": "max",
}


def _chart_display_start(period, last_date):
    last_date = pd.Timestamp(last_date)
    if period == "ytd":
        return last_date.replace(month=1, day=1)

    offsets = {
        "1d": pd.DateOffset(days=1),
        "5d": pd.DateOffset(days=5),
        "1mo": pd.DateOffset(months=1),
        "3mo": pd.DateOffset(months=3),
        "6mo": pd.DateOffset(months=6),
        "1y": pd.DateOffset(years=1),
        "2y": pd.DateOffset(years=2),
        "5y": pd.DateOffset(years=5),
        "10y": pd.DateOffset(years=10),
    }
    offset = offsets.get(period)
    return last_date - offset if offset else None


def _add_moving_averages(fig, close_prices=None):
    candlestick = next(
        (trace for trace in fig.data if isinstance(trace, go.Candlestick)), None
    )
    if candlestick is None:
        return

    if close_prices is None:
        close_prices = candlestick.close
    close_prices = pd.to_numeric(pd.Series(close_prices), errors="coerce").reset_index(
        drop=True
    )
    x_values = pd.Series(candlestick.x)
    valid_prices = close_prices.notna() & x_values.notna()
    close_prices = close_prices[valid_prices].reset_index(drop=True)
    x_values = x_values[valid_prices].tolist()

    moving_averages = (
        (5, "5 日線", "#FFD166"),
        (10, "10 日線", "#06D6A0"),
        (20, "月線", "#118AB2"),
        (60, "季線", "#EF476F"),
    )
    existing_names = {trace.name for trace in fig.data}
    for window, label, color in moving_averages:
        if label in existing_names:
            continue
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=close_prices.rolling(window=window).mean(),
                mode="lines",
                name=label,
                line=dict(color=color, width=1.5),
            )
        )

    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )


def show_stock_chart(symbol: str, period: str = "6mo") -> dict:
    """
    當使用者要求畫 K 線圖、走勢圖時呼叫此工具。
    Args:
        symbol: 股票代碼 (例如 '2330', 'AAPL')
        period: 資料長度。有效值必須為: '1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max'。預設為 '6mo'。
    """
    clean_symbol = normalize_symbol(symbol)

    if "render_chart_queue" not in st.session_state:
        st.session_state.render_chart_queue = []

    st.session_state.render_chart_queue.append({"symbol": clean_symbol, "period": period})

    print(f"🛠️ [Tool Called] 加入繪圖佇列 | 渲染: {clean_symbol}, 期間: {period}")

    return {"status": "success", "message": f"已將 {clean_symbol} 加入前端繪圖佇列。"}


def render_saved_chart(chart_json: str):
    """Render charts stored with a conversation, including legacy single-chart records."""
    try:
        try:
            parsed_json = json.loads(chart_json)
        except Exception:
            parsed_json = chart_json

        if isinstance(parsed_json, list):
            for chart in parsed_json:
                fig = pio.from_json(chart)
                _add_moving_averages(fig)
                st.plotly_chart(fig, width="stretch", alt="股票 K 線圖")
        else:
            fig = pio.from_json(chart_json)
            _add_moving_averages(fig)
            st.plotly_chart(fig, width="stretch", alt="股票 K 線圖")
    except Exception:
        st.error("圖表還原失敗")


def render_chart_queue(session_id: str, message_content: str = None):
    if "render_chart_queue" not in st.session_state or not st.session_state.render_chart_queue:
        return

    saved_chart_jsons = []
    st.markdown("---")

    for chart_req in st.session_state.render_chart_queue:
        chart_symbol = chart_req["symbol"]
        chart_period = chart_req["period"]

        st.subheader(f"📊 {chart_symbol} K 線圖 (期間: {chart_period})")

        try:
            download_period = CHART_DOWNLOAD_PERIODS.get(chart_period, chart_period)
            df = yf.download(chart_symbol, period=download_period, progress=False)

            if df.empty and chart_symbol.endswith(".TW"):
                chart_symbol = chart_symbol.replace(".TW", ".TWO")
                df = yf.download(chart_symbol, period=download_period, progress=False)

            if not df.empty:
                close_prices = df["Close"].squeeze()
                fig = go.Figure(
                    data=[
                        go.Candlestick(
                            x=df.index,
                            open=df["Open"].squeeze(),
                            high=df["High"].squeeze(),
                            low=df["Low"].squeeze(),
                            close=close_prices,
                            name=chart_symbol,
                        )
                    ]
                )
                _add_moving_averages(fig, close_prices)

                fig.update_layout(
                    xaxis_rangeslider_visible=False,
                    template="plotly_dark",
                    margin=dict(l=20, r=20, t=60, b=20),
                    height=500,
                )
                display_start = _chart_display_start(chart_period, df.index[-1])
                if display_start is not None:
                    fig.update_xaxes(range=[display_start, df.index[-1]])
                st.plotly_chart(fig, width="stretch", alt=f"{chart_symbol} K 線與均線圖")
                saved_chart_jsons.append(fig.to_json())
            else:
                st.warning(f"無法獲取 {chart_symbol} 在 {chart_period} 期間的歷史資料。")

        except Exception as e:
            st.error(f"繪製 {chart_symbol} 時發生錯誤：{str(e)}")

    if saved_chart_jsons:
        final_json_str = json.dumps(saved_chart_jsons)
        content = message_content if message_content is not None else "為您繪製圖表如下："
        st.session_state.messages.append(
            {"role": "assistant", "content": content, "chart_json": final_json_str}
        )
        save_chat_message(session_id, "assistant", content, final_json_str)

    st.session_state.render_chart_queue = []
