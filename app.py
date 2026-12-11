from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

DATA_DIR = Path(__file__).parent / "data"
PRED = "prediction"

st.set_page_config(page_title="Airbnb: анализ предсказаний", layout="wide")
st.title("Airbnb London: анализ предсказаний цены")


def load_csv(uploaded, default_name):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    path = DATA_DIR / default_name
    return pd.read_csv(path) if path.exists() else None


st.sidebar.header("Данные")
st.sidebar.write("CSV должен содержать колонку `prediction`. "
                 "Если файл не загружен, берётся пример из папки `data/`.")
base_file = st.sidebar.file_uploader("Базовая выборка (CSV)", type="csv")
new_file = st.sidebar.file_uploader("Новая выборка (CSV)", type="csv")

base = load_csv(base_file, "predictions_base.csv")
new = load_csv(new_file, "predictions_new.csv")

for name, df in [("базовой", base), ("новой", new)]:
    if df is None:
        st.warning(f"Загрузите CSV {name} выборки.")
        st.stop()
    if PRED not in df.columns:
        st.error(f"В CSV {name} выборки нет колонки `{PRED}`.")
        st.stop()

# 1. Статистики
st.header("Общие статистики")
for col, title, df in zip(st.columns(2), ["Базовая выборка", "Новая выборка"], [base, new]):
    with col:
        st.subheader(title)
        a, b, c = st.columns(3)
        a.metric("Объектов", len(df))
        b.metric("Средняя цена", f"{df[PRED].mean():.1f}")
        c.metric("Медиана", f"{df[PRED].median():.1f}")
        if "price" in df.columns:  # истинные цены есть, поэтому можно посчитать MAE
            st.metric("MAE", f"{(df['price'] - df[PRED]).abs().mean():.1f}")

stats = pd.DataFrame({"Базовая": base[PRED].describe(), "Новая": new[PRED].describe()})
stats["Разница"] = stats["Новая"] - stats["Базовая"]
st.dataframe(stats.round(2), use_container_width=True)

# 2. Распределения
st.header("Распределение предсказаний")
left, right = st.columns(2)

bins = np.histogram_bin_edges(pd.concat([base[PRED], new[PRED]]), bins=40)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(base[PRED], bins=bins, alpha=0.5, density=True, label="Базовая")
ax.hist(new[PRED], bins=bins, alpha=0.5, density=True, label="Новая")
ax.set_xlabel("Предсказанная цена за ночь")
ax.set_ylabel("Плотность")
ax.legend()
left.pyplot(fig)

fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot([base[PRED], new[PRED]], vert=False, tick_labels=["Базовая", "Новая"])
ax.set_xlabel("Предсказанная цена за ночь")
right.pyplot(fig)

# 3. По типу жилья
if "room_type" in base.columns and "room_type" in new.columns:
    st.header("Средняя предсказанная цена по типу жилья")
    by_type = pd.DataFrame({
        "Базовая": base.groupby("room_type")[PRED].mean(),
        "Новая": new.groupby("room_type")[PRED].mean(),
    })
    st.bar_chart(by_type, stack=False)

# 4. Сравнение выборок
st.header("Сравнение базовой и новой выборок")
ks = ks_2samp(base[PRED].dropna(), new[PRED].dropna())
a, b, c = st.columns(3)
a.metric("Сдвиг среднего", f"{new[PRED].mean() - base[PRED].mean():+.1f}")
b.metric("KS-статистика", f"{ks.statistic:.3f}")
c.metric("p-value", f"{ks.pvalue:.4f}")
st.caption("Тест Колмогорова–Смирнова проверяет, одинаково ли распределены предсказания в двух выборках.")
if ks.pvalue < 0.05:
    st.warning("Распределения предсказаний значимо различаются (p < 0.05): возможен сдвиг данных.")
else:
    st.success("Значимых различий в распределении предсказаний нет (p ≥ 0.05).")
