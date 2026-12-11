"""Графики plotly (общие для приложения и ноутбуков)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import FACTORS
from .dag import LATENT_EDGES, LATENT_ORDER, NODE_LABELS, OBSERVED_EDGES, POS

TRUE_C = "#3d3d3d"
METHOD_COLORS = {"naive": "#f47230", "dowhy": "#257de0", "dml": "#00b894", "perm": "#6a4ce2", "shap": "#ee7fac"}
METHOD_NAMES = {"pc": "PC (causal-learn)", "true": "Истинный эффект", "naive": "Парная регрессия", "dowhy": "DoWhy", "dml": "EconML DML",
                "perm": "Перестановочная важность", "shap": "SHAP"}
GRID = "#e6e6e6"
FONT = dict(family="Arial", size=13, color="#191919")


def _style(fig, height=420, legend=True):
    fig.update_layout(template="plotly_white", height=height, font=FONT, margin=dict(l=10, r=10, t=40, b=10),
                      showlegend=legend, legend=dict(orientation="h", y=1.08, x=0),
                      hoverlabel=dict(font_size=13))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#bdbdbd")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#bdbdbd")
    return fig


def dag_figure(n_latent: int = 2, height: int = 470) -> go.Figure:
    edges = list(OBSERVED_EDGES) + [e for name in LATENT_ORDER[:n_latent] for e in LATENT_EDGES[name]]
    nodes = set(POS) - {n for n in LATENT_ORDER[n_latent:]}
    fig = go.Figure()
    for a, b in edges:
        (x0, y0), (x1, y1) = POS[a], POS[b]
        latent = a.startswith("U_")
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                           arrowhead=3, arrowsize=1.1, arrowwidth=1.6 if not latent else 1.4, standoff=24,
                           startstandoff=20, arrowcolor="#c0392b" if latent else "#8a8a8a", opacity=0.9)
    for kind, color, sym in [("obs", "#257de0", "circle"), ("latent", "#c0392b", "circle-open"),
                             ("target", "#191919", "square"), ("post", "#f2a600", "diamond")]:
        sel = [n for n in nodes if (kind == "latent") == n.startswith("U_")
               and (kind != "target" or n == "delay_days") and (kind != "post" or n == "ext_agreements")
               and not (kind == "obs" and n in ("delay_days", "ext_agreements"))]
        if kind == "latent":
            sel = [n for n in nodes if n.startswith("U_")]
        fig.add_trace(go.Scatter(x=[POS[n][0] for n in sel], y=[POS[n][1] for n in sel], mode="markers+text",
                                 marker=dict(size=34 if kind != "target" else 40, color=color, symbol=sym,
                                             line=dict(width=2, color=color)),
                                 text=[NODE_LABELS[n] for n in sel], textposition="bottom center",
                                 textfont=dict(size=11), hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False, range=[-0.7, 7.7])
    fig.update_yaxes(visible=False, range=[-1.9, 6.0])
    return _style(fig, height, legend=False)


def delay_hist(y: pd.Series, height=300) -> go.Figure:
    fig = go.Figure(go.Histogram(x=y.clip(upper=400), xbins=dict(size=20), marker_color="#257de0",
                                 marker_line=dict(color="white", width=1),
                                 hovertemplate="%{x} дн: %{y} проектов<extra></extra>"))
    fig.add_vline(x=float(y.median()), line_dash="dash", line_color=TRUE_C,
                  annotation_text=f"медиана {y.median():.0f} дн", annotation_position="top right")
    fig.update_xaxes(title="задержка, дн (хвост > 400 прижат к 400)")
    fig.update_yaxes(title="проектов")
    return _style(fig, height, legend=False)


def effects_bar(table: pd.DataFrame, methods=("naive", "dowhy", "dml"), height=470) -> go.Figure:
    """Истинный эффект и оценки по факторам (дни задержки при вмешательстве)."""
    t = table.loc[list(FACTORS)]
    labels = [f"{FACTORS[f]['label']} ({FACTORS[f]['unit']})" for f in t.index][::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=t["true"].to_numpy()[::-1], name=METHOD_NAMES["true"], orientation="h",
                         marker_color=TRUE_C, hovertemplate="%{y}: %{x:.1f} дн<extra>истина</extra>"))
    for m in methods:
        fig.add_trace(go.Bar(y=labels, x=t[m].to_numpy()[::-1], name=METHOD_NAMES[m], orientation="h",
                             marker_color=METHOD_COLORS[m],
                             hovertemplate="%{y}: %{x:.1f} дн<extra>" + METHOD_NAMES[m] + "</extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_xaxes(title="эффект на задержку, дн")
    return _style(fig, height)


def importance_vs_truth(table: pd.DataFrame, height=420) -> go.Figure:
    per_unit = np.array([table.loc[f, "true"] / (1 if FACTORS[f]["binary"] else FACTORS[f]["shift"]) for f in FACTORS])
    contrib = pd.Series(np.abs(per_unit) * table.loc[list(FACTORS), "sd"].to_numpy(), index=list(FACTORS))
    order = contrib.sort_values().index
    labels = [FACTORS[f]["label"] for f in order]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Истинный вклад, дн на 1 СКО", "Перестановочная важность, дн",
                                        "Средний |SHAP|, дн"))
    fig.add_trace(go.Bar(y=labels, x=contrib[order], orientation="h", marker_color=TRUE_C, name="истина"), 1, 1)
    fig.add_trace(go.Bar(y=labels, x=table.loc[order, "perm"], orientation="h", marker_color=METHOD_COLORS["perm"],
                         name="перестановочная"), 1, 2)
    fig.add_trace(go.Bar(y=labels, x=table.loc[order, "shap"], orientation="h", marker_color=METHOD_COLORS["shap"],
                         name="SHAP"), 1, 3)
    fig.update_annotations(font_size=12)
    return _style(fig, height, legend=False)


SHORT = {("Объём выборки", "1000 (база)"): "n = 1000<br>(база)", ("Объём выборки", "500"): "n = 500",
         ("Объём выборки", "5000"): "n = 5000", ("Объём выборки", "10000"): "n = 10 000",
         ("Сила связей", "слабая"): "связи<br>слабые", ("Сила связей", "сильная"): "связи<br>сильные",
         ("Ненаблюдаемые причины", "1"): "скрытых<br>причин: 1", ("Ненаблюдаемые причины", "2"): "скрытых<br>причин: 2",
         ("Зависимости", "нелинейные"): "нелинейные<br>связи", ("Пропуски", "10 %"): "пропуски<br>10 %",
         ("Пропуски", "20 %"): "пропуски<br>20 %", ("Реалистичный случай", "2 скрытые, нелин., 10 % пропусков"):
         "реалистичный<br>случай"}


def experiment_panel(summary: pd.DataFrame, metric_prefix: str, methods, ytitle: str, height=360,
                     pct=True) -> go.Figure:
    """Метрика по конфигурациям (среднее ± 95 % ДИ по 30 реализациям)."""
    s = summary.reset_index(drop=True)
    labels = [SHORT.get((g, str(l)), f"{g}<br>{l}") for g, l in zip(s["group"], s["level"])]
    x = np.arange(len(s), dtype=float)
    fig = go.Figure()
    k = 100 if pct else 1
    offs = np.linspace(-0.18, 0.18, len(methods)) if len(methods) > 1 else [0.0]
    for off, m in zip(offs, methods):
        col = f"{m}_{metric_prefix}"
        fig.add_trace(go.Scatter(
            x=x + off, y=s[f"{col}_mean"] * k, mode="markers", name=METHOD_NAMES.get(m, m),
            marker=dict(size=9, color=METHOD_COLORS.get(m, TRUE_C), line=dict(width=1.5, color="white")),
            error_y=dict(type="data", symmetric=False, array=(s[f"{col}_hi"] - s[f"{col}_mean"]) * k,
                         arrayminus=(s[f"{col}_mean"] - s[f"{col}_lo"]) * k, thickness=1.5, width=3,
                         color=METHOD_COLORS.get(m, TRUE_C)),
            customdata=labels, hovertemplate="%{customdata}<br>%{y:.2f}" + ("%" if pct else "") +
            "<extra>" + METHOD_NAMES.get(m, m) + "</extra>"))
    fig.update_xaxes(tickvals=x, ticktext=labels, tickfont=dict(size=11), showgrid=False)
    fig.update_yaxes(title=ytitle, rangemode="tozero")
    return _style(fig, height)


def shap_bars(contrib: pd.Series, base: float, height=380) -> go.Figure:
    c = contrib.sort_values(key=np.abs).tail(10)
    colors = ["#ec4647" if v > 0 else "#00b894" for v in c]
    fig = go.Figure(go.Bar(y=c.index, x=c.values, orientation="h", marker_color=colors,
                           text=[f"{v:+.0f}" for v in c.values], textposition="outside",
                           hovertemplate="%{y}: %{x:+.1f} дн<extra></extra>"))
    fig.update_xaxes(title=f"вклад в прогноз, дн (от среднего {base:.0f} дн)")
    return _style(fig, height, legend=False)


def optuna_history(tuning: dict, height=320) -> go.Figure:
    colors = {"huber": "#f47230", "rf": "#f2a600", "lgbm": "#00b894", "catboost": "#257de0"}
    names = {"huber": "Линейная (Хьюбер)", "rf": "Случайный лес", "lgbm": "LightGBM", "catboost": "CatBoost"}
    fig = go.Figure()
    for k in ["huber", "rf", "lgbm", "catboost"]:
        h = np.minimum.accumulate(np.array(tuning[k]["history"], dtype=float))
        fig.add_trace(go.Scatter(x=np.arange(1, len(h) + 1), y=h, mode="lines", name=names[k],
                                 line=dict(width=2, color=colors[k])))
    fig.update_xaxes(title="попытка Optuna (TPE)")
    fig.update_yaxes(title="лучший CV MAE, дн")
    return _style(fig, height)
