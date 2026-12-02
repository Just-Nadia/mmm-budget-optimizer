import pathlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from mmm_engine import BudgetOptimizer, evaluate_and_fit, generate_mmm_dataset

st.set_page_config(page_title="MMM Budget Simulator", page_icon="📊", layout="wide")


@st.cache_resource
def fit_cached(df: pd.DataFrame):
    return evaluate_and_fit(df)


data_dir = pathlib.Path(__file__).parent / "data"

DATA_OPTIONS = {
    "Синтетический датасет (Эталон)": None,
    "Robyn benchmark — без контролей": data_dir / "example_no_controls.csv",
    "Robyn benchmark — с контролями": data_dir / "example_with_controls.csv",
}

st.sidebar.header("📂 Источник данных")
data_mode = st.sidebar.radio("Выберите набор данных:", list(DATA_OPTIONS.keys()))

if data_mode == "Синтетический датасет (Эталон)":
    df = generate_mmm_dataset()
else:
    path = DATA_OPTIONS[data_mode]
    if not path.exists():
        st.error(f"Файл `{path.name}` не найден в папке `data/`. Проверьте репозиторий.")
        st.stop()
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    spend_cols = [c for c in df.columns if c.startswith("spend_")]
    if "sales" not in df.columns or not spend_cols:
        st.error(f"В файле `{path.name}` нет колонок `date`, `sales` или `spend_*`.")
        st.stop()

st.sidebar.divider()
st.sidebar.caption("Скачать датасеты для локального просмотра:")

st.sidebar.download_button(
    label="⬇️ Синтетический датасет (CSV)",
    data=generate_mmm_dataset().to_csv(index=False).encode("utf-8"),
    file_name="synthetic.csv",
    mime="text/csv",
)

for label, path in [
    ("⬇️ Robyn: без контролей", data_dir / "example_no_controls.csv"),
    ("⬇️ Robyn: с контролями", data_dir / "example_with_controls.csv"),
]:
    if path.exists():
        st.sidebar.download_button(
            label=label,
            data=path.read_bytes(),
            file_name=path.name,
            mime="text/csv",
        )

st.title("📊 Marketing Mix Modeling (MMM) & Budget Optimizer")
st.markdown(
    "Интерактивный симулятор оценки эффективности рекламных каналов "
    "(Adstock + Hill) и оптимизации бюджета."
)

with st.spinner("Обучаем эконометрическую модель на выбранных данных..."):
    model, channels, test_mape, test_r2 = fit_cached(df)

decomp_df = model.decompose(df)
optimizer = BudgetOptimizer(model)
upper_channels = [c.upper() for c in channels]
spend_cols = [f"spend_{c}" for c in channels]

col1, col2, col3, col4 = st.columns(4)
total_sales = float(df["sales"].sum())
media_sales = float(decomp_df[upper_channels].sum().sum())
total_spend = float(df[spend_cols].sum().sum())

col1.metric("Точность модели (Test MAPE)", f"{test_mape:.2%}", f"R² = {test_r2:.2f}")
col2.metric("Общая выручка (сумма)", f"{total_sales:,.1f}")
col3.metric("Вклад рекламы в выручку", f"{media_sales / total_sales:.1%}", f"{media_sales:,.1f}")
col4.metric(
    "Общий медийный ROI",
    f"{media_sales / total_spend:.2f}" if total_spend > 0 else "0.00",
    "на 1 ед. затрат",
)

st.divider()

tab1, tab2, tab3 = st.tabs(
    ["📈 Декомпозиция продаж", "📉 Кривые насыщения", "🎯 Оптимизатор бюджета"]
)

with tab1:
    ctrl_comps = [c for c in decomp_df.columns if c.startswith("ctrl_")]
    base_comps = (
        ["Base Demand"]
        + ctrl_comps
        + (["Promo"] if "Promo" in decomp_df.columns else [])
        + upper_channels
    )

    fig_decomp = go.Figure()
    for comp in base_comps:
        fig_decomp.add_trace(
            go.Scatter(
                x=decomp_df["date"],
                y=decomp_df[comp],
                mode="lines",
                name=comp,
                stackgroup="one",
            )
        )
    fig_decomp.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["sales"],
            mode="lines",
            name="Факт",
            line=dict(color="black", dash="dot"),
        )
    )
    fig_decomp.update_layout(height=420, hovermode="x unified", yaxis_title="Выручка")
    st.plotly_chart(fig_decomp, use_container_width=True)

    summary_rows = []
    for ch in channels:
        ch_spend = float(df[f"spend_{ch}"].sum())
        ch_sales = float(decomp_df[ch.upper()].sum())
        params = model.channel_params[ch]
        summary_rows.append({
            "Канал": ch.upper(),
            "Затраты": round(ch_spend, 2),
            "Вклад в выручку": round(ch_sales, 2),
            "ROI": round(ch_sales / ch_spend, 2) if ch_spend > 0 else 0.0,
            "Память (Alpha)": round(params["alpha"], 2),
            "Полунасыщение (K)": round(params["K"], 2),
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

with tab2:
    fig_curves = go.Figure()
    max_x = max(float(df[c].max()) * 1.5 for c in spend_cols)
    spend_grid = np.linspace(0, max_x, 200)
    for ch in channels:
        response = optimizer.predict_channel_response(ch, spend_grid)
        curr_spend = float(df[f"spend_{ch}"].mean())
        curr_resp = float(
            optimizer.predict_channel_response(ch, np.array((curr_spend,))).item()
        )

        fig_curves.add_trace(
            go.Scatter(
                x=spend_grid,
                y=response,
                mode="lines",
                name=ch.upper(),
                line=dict(width=3),
            )
        )
        fig_curves.add_trace(
            go.Scatter(
                x=[curr_spend],
                y=[curr_resp],
                mode="markers",
                marker=dict(size=11),
                showlegend=False,
            )
        )
    fig_curves.update_layout(
        height=450, xaxis_title="Недельный бюджет", yaxis_title="Прирост выручки"
    )
    st.plotly_chart(fig_curves, use_container_width=True)

with tab3:
    avg_budget = float(df[spend_cols].sum(axis=1).mean())
    col_l, col_r = st.columns((1, 2))

    with col_l:
        step_val = round(max(avg_budget * 0.05, 0.05), 2)
        target_budget = st.slider(
            "Целевой недельный бюджет",
            min_value=round(max(avg_budget * 0.3, 0.1), 2),
            max_value=round(max(avg_budget * 2.5, 1.0), 2),
            value=round(avg_budget, 2),
            step=step_val,
        )
        bounds = {}
        for ch in channels:
            ch_max = round(max(float(df[f"spend_{ch}"].max()) * 1.5, avg_budget, 1.0), 2)
            ch_min_def = round(float(df[f"spend_{ch}"].min()), 2)
            ch_max_def = round(float(df[f"spend_{ch}"].max()), 2)
            c_min, c_max = st.slider(
                f"{ch.upper()} (мин / макс)",
                min_value=0.0,
                max_value=ch_max,
                value=(ch_min_def, ch_max_def),
                step=round(max(ch_max * 0.02, 0.02), 2),
            )
            bounds[ch] = (float(c_min), float(c_max))

    with col_r:
        min_sum = sum(min(b) for b in bounds.values())
        max_sum = sum(max(b) for b in bounds.values())
        if not (min_sum <= target_budget <= max_sum):
            st.error(
                f"Бюджет ({target_budget:.2f}) должен быть в пределах "
                f"[{min_sum:.2f}; {max_sum:.2f}]."
            )
        else:
            opt_df = optimizer.optimize_allocation(float(target_budget), bounds)
            shares = {ch: float(df[f"spend_{ch}"].mean()) / avg_budget for ch in channels}
            base_sales = sum(
                float(
                    optimizer.predict_channel_response(
                        ch, np.array((target_budget * shares[ch],))
                    ).item()
                )
                for ch in channels
            )
            opt_sales = float(opt_df["Прогноз выручки (тыс. ₽/нед)"].sum())

            m1, m2, m3 = st.columns(3)
            m1.metric("Выручка (текущий сплит)", f"{base_sales:,.2f}")
            m2.metric(
                "Выручка (оптимум)",
                f"{opt_sales:,.2f}",
                f"+{opt_sales - base_sales:,.2f}",
            )
            m3.metric("Новый ROI", f"{opt_sales / target_budget:.2f}")

            st.dataframe(opt_df, use_container_width=True, hide_index=True)

            bar_df = pd.DataFrame({
                "Канал": upper_channels * 2,
                "Сценарий": ["Текущие доли"] * len(channels) + ["Оптимум"] * len(channels),
                "Бюджет": [round(target_budget * shares[ch], 2) for ch in channels]
                + opt_df["Опт. бюджет (тыс. ₽/нед)"].tolist(),
            })
            fig_bar = px.bar(
                bar_df, x="Канал", y="Бюджет", color="Сценарий", barmode="group", text_auto=True
            )
            st.plotly_chart(fig_bar, use_container_width=True)