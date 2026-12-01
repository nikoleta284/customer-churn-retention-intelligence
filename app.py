"""Русскоязычная панель аналитики оттока клиентов."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from churn_intelligence.data import NUMERIC_FEATURES
from churn_intelligence.monitoring import drift_report
from churn_intelligence.predict import score_customers

st.set_page_config(page_title="Аналитика оттока клиентов", page_icon="📉", layout="wide")

st.sidebar.title("Настройки интерфейса")
theme = st.sidebar.radio("Цветовая тема", ["Светлая", "Тёмная"], horizontal=True)
if theme == "Светлая":
    background, foreground, panel, border = "#FFFFFF", "#172033", "#F4F7FB", "#DCE3EC"
else:
    background, foreground, panel, border = "#111827", "#F3F4F6", "#1F2937", "#374151"

st.markdown(
    f"""
    <style>
    .stApp, [data-testid="stAppViewContainer"] {{
        background: {background} !important; color: {foreground} !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        background: {panel} !important; border-right: 1px solid {border};
    }}
    [data-testid="stHeader"] {{ background: {background} !important; }}
    [data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"], label, p, h1, h2, h3 {{
        color: {foreground} !important;
    }}
    [data-testid="stMetric"], [data-testid="stDataFrame"], [data-testid="stFileUploader"] {{
        border: 1px solid {border}; border-radius: 12px; padding: 8px;
        background: {panel};
    }}
    div[data-baseweb="select"] > div, .stTextInput input {{
        background: {panel}; color: {foreground};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📉 Аналитика оттока клиентов")
st.caption("Прогноз риска ухода · приоритизация удержания · мониторинг качества данных")

model_path = Path("models/churn_pipeline.joblib")
metadata_path = Path("models/metadata.json")
reference_path = Path("models/reference_features.csv")
data_path = Path("data/customers.csv")
if not all(path.exists() for path in (model_path, metadata_path, reference_path, data_path)):
    st.warning("Модель ещё не обучена. Выполни команду обучения из README.md.")
    st.stop()

metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
metrics = metadata["test_metrics"]

st.sidebar.subheader("Сведения о модели")
model_labels = {
    "logistic_regression": "Логистическая регрессия",
    "random_forest": "Случайный лес",
    "hist_gradient_boosting": "Градиентный бустинг",
}
st.sidebar.write(f"Алгоритм: **{model_labels.get(metadata['model_name'], metadata['model_name'])}**")
st.sidebar.write(f"Порог риска: **{metadata['threshold']:.2f}**")

a, b, c, d = st.columns(4)
a.metric("ROC-AUC на тесте", f'{metrics["roc_auc"]:.3f}')
b.metric("PR-AUC на тесте", f'{metrics["pr_auc"]:.3f}')
c.metric("Полнота оттока", f'{metrics["recall"]:.1%}')
d.metric("F2 на тесте", f'{metrics["f2"]:.3f}')

customers = pd.read_csv(data_path).drop(columns=["churn"], errors="ignore")
upload = st.file_uploader("Загрузить клиентов для оценки (CSV)", type=["csv"])
input_frame = pd.read_csv(upload) if upload is not None else customers
scored = score_customers(input_frame)

risk_translation = {
    "low": "Низкий",
    "medium": "Средний",
    "high": "Высокий",
    "critical": "Критический",
}
scored["уровень_риска"] = scored["risk_band"].map(risk_translation)
contract_translation = {
    "monthly": "Помесячный",
    "annual": "Годовой",
    "biennial": "На два года",
}
action_translation = {
    "standard_journey": "Стандартная коммуникация",
    "proactive_check_in": "Персональное обращение",
    "retention_offer": "Предложение по удержанию",
    "priority_human_outreach": "Приоритетный контакт менеджера",
}
scored["тип_договора"] = scored["contract_type"].map(contract_translation).fillna(
    scored["contract_type"]
)
scored["действие_для_удержания"] = scored["recommended_action"].map(
    action_translation
).fillna(scored["recommended_action"])
high_risk = scored[scored["risk_band"].isin(["high", "critical"])]

st.subheader("Очередь удержания")
st.write(f"Клиентов с высоким или критическим риском: **{len(high_risk):,}**")
st.dataframe(
    scored[["customer_id", "tenure_months", "тип_договора", "monthly_charges",
            "churn_probability", "уровень_риска", "действие_для_удержания"]].head(100).rename(
        columns={
            "customer_id": "Клиент",
            "tenure_months": "Стаж, месяцев",
            "тип_договора": "Тип договора",
            "monthly_charges": "Платёж в месяц",
            "churn_probability": "Вероятность оттока",
            "действие_для_удержания": "Рекомендуемое действие",
        }
    ),
    use_container_width=True,
)
st.download_button(
    "Скачать очередь удержания",
    scored.to_csv(index=False).encode("utf-8"),
    file_name="Очередь_удержания.csv",
    mime="text/csv",
)

st.subheader("Основные факторы модели")
importance_path = Path("reports/feature_importance.csv")
feature_names = {
    "tenure_months": "Стаж клиента",
    "monthly_charges": "Ежемесячный платёж",
    "contract_type": "Тип договора",
    "payment_method": "Способ оплаты",
    "support_tickets_90d": "Обращения в поддержку",
    "avg_usage_hours": "Среднее использование",
    "late_payments_6m": "Просрочки платежей",
    "discount_pct": "Размер скидки",
    "auto_pay": "Автоплатёж",
    "region": "Регион",
}
if importance_path.exists():
    importance = pd.read_csv(importance_path).head(10).sort_values("importance_mean")
    importance["признак"] = importance["feature"].map(feature_names).fillna(importance["feature"])
    st.bar_chart(importance.set_index("признак")["importance_mean"])

st.subheader("Мониторинг изменения данных")
reference = pd.read_csv(reference_path)
drift = drift_report(reference, scored, NUMERIC_FEATURES).rename(
    columns={"feature": "Признак", "psi": "PSI", "status": "Статус"}
)
drift["Статус"] = drift["Статус"].map({
    "stable": "Норма", "watch": "Наблюдать", "investigate": "Проверить",
})
st.dataframe(drift, use_container_width=True)

st.info(
    "Риск оттока — прогноз модели, а не доказательство причины ухода. Для оценки эффекта "
    "удержания нужны эксперименты и сравнение с контрольной группой."
)
