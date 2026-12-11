"""СПА — веб-приложение системы причинно-следственного анализа факторов нарушения сроков.

Запуск из папки проекта:   python -m streamlit run app.py
"""
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from catboost import Pool  # noqa: E402

from spa import plots  # noqa: E402
from spa.config import (CLEAN_PATH, CONTRACT_TYPES, EIS_DATA_PATH, FACTORS, FEATURES, LABELS,  # noqa: E402
                        MODELS_DIR, OBJECT_TYPES, REGIONS, REPORTS_DIR, RISK_THRESHOLD_DAYS)
from spa.eis import FIELDS, OKPD_TO_TYPE_DEFAULT, aggregate_contracts, ex_ante_features, guess_mapping, read_any  # noqa: E402
from spa.features import to_catboost, to_lightgbm  # noqa: E402
from spa.generator import STRENGTH_RU, GenConfig, generate, true_effects  # noqa: E402

st.set_page_config(page_title="СПА · сроки строительных проектов", page_icon="🏗️", layout="wide")


# ---------------------------------------------------------------- загрузка (кеш) -----------------
@st.cache_resource(show_spinner="Загружаю модели…")
def load_models() -> dict:
    files = {"delay": "delay_model.joblib", "interval": "interval_p10_p90.joblib", "risk": "risk_flag.joblib",
             "exante": "ex_ante_model.joblib"}
    return {k: joblib.load(MODELS_DIR / f) for k, f in files.items()}


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    p = REPORTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame | None:
    p = REPORTS_DIR / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_clean() -> pd.DataFrame:
    return pd.read_csv(CLEAN_PATH, parse_dates=["planned_start", "planned_end", "actual_end", "record_date"])


@st.cache_data(show_spinner="Генерирую выборку…")
def cached_generate(cfg_items: tuple, seed: int) -> pd.DataFrame:
    obs, _ = generate(GenConfig(**dict(cfg_items)), seed)
    return obs


@st.cache_data(show_spinner="Считаю истинные эффекты вмешательством в генератор…")
def cached_true_effects(strength: str, n_latent: int, nonlinear: bool) -> pd.Series:
    return true_effects(GenConfig(strength=strength, n_latent=n_latent, nonlinear=nonlinear), n_sim=60_000)


@st.cache_data(show_spinner=False)
def cached_quick_run(cfg_items: tuple, reps: int, use_dml: bool, with_pc: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    from spa.causal import run_once  # DoWhy/EconML импортируются только здесь — приложение стартует быстрее

    cfg = GenConfig(**dict(cfg_items))
    te = cached_true_effects(cfg.strength, cfg.n_latent, cfg.nonlinear)
    tables, metrics = [], []
    for rep in range(1, reps + 1):
        r = run_once(cfg, seed=1000 + rep, te=te, use_dml=use_dml, with_structure=with_pc)
        tables.append(r["table"].drop(columns=["adjustment"]))
        metrics.append(r["metrics"])
    return pd.concat(tables).groupby(level=0).mean().loc[list(FACTORS)], pd.DataFrame(metrics)


def predict_full(df: pd.DataFrame) -> pd.DataFrame:
    """Прогноз полной модели + интервал P10–P90 + вероятность и флаг срыва > 90 дней."""
    M = load_models()
    pred = M["delay"]["model"].predict(df)
    iv = M["interval"]
    Xl = to_lightgbm(df[iv["features"]])
    lo = np.minimum(iv["q10"].predict(Xl) - iv["conformal_q"], pred)
    hi = np.maximum(iv["q90"].predict(Xl) + iv["conformal_q"], pred)
    proba = M["risk"]["model"].predict_proba(to_lightgbm(df[M["risk"]["features"]]))[:, 1]
    return pd.DataFrame({"прогноз_дн": pred.round(0), "P10_дн": lo.round(0), "P90_дн": hi.round(0),
                         "вероятность_срыва_>90дн": proba.round(3),
                         "флаг_риска": np.where(proba >= M["risk"]["threshold"], "ДА", "нет")}, index=df.index)


def shap_one(row: pd.DataFrame) -> tuple[pd.Series, float]:
    cb = load_models()["delay"]["model"].model
    sv = cb.get_feature_importance(type="ShapValues", data=Pool(to_catboost(row[FEATURES]), cat_features=[0, 1, 2]))[0]
    return pd.Series(sv[:-1], index=[LABELS[f] for f in FEATURES]), float(sv[-1])


def csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV для русского Excel: разделитель «;», UTF-8 с BOM (иначе кракозябры)."""
    return df.to_csv(index=False, sep=";", encoding="utf-8-sig").encode("utf-8-sig")


def render_eis():
    """Вкладка 4: выгрузка ЕИС → контракты → признаки на момент подписания → риск."""
    ea = metrics.get("ex_ante", {})
    st.caption("По выгрузке ЕИС известны только условия контракта (тип объекта, цена, сроки), поэтому работает "
               f"модель «на момент подписания». На тесте 2024: MAE {ea.get('test_mae', '—')} дн при базовом "
               f"{metrics.get('test', {}).get('baseline_mae', '—')} дн; флаг поймал {ea.get('test_caught', '—')} из "
               f"{metrics.get('risk_flag', {}).get('test_positives', '—')} срывов. Это скрининг риска; точный прогноз "
               "требует данных о ходе работ (вкладка «Прогноз»).")
    up = st.file_uploader("Файл выгрузки", type=["csv", "xlsx"], key="eis_up")
    use_ex = st.toggle("Выгрузка из проекта: реестр контрактов ЕИС, Калининградская область, 211 госконтрактов "
                       "на строительство, реконструкцию и ремонт (data/eis)", value=up is None)
    data, name = (up.getvalue(), up.name) if up is not None and not use_ex else (EIS_DATA_PATH.read_bytes(),
                                                                                 EIS_DATA_PATH.name)
    try:
        raw = read_any(data, name)
    except Exception as e:  # noqa: BLE001
        st.error(f"Файл не прочитан: {e}")
        return
    st.write(f"Прочитано строк: **{len(raw)}**, столбцов: **{raw.shape[1]}**")
    guess = guess_mapping(raw.columns)
    with st.expander("Сопоставление столбцов (определено автоматически — проверьте)", expanded=False):
        cols = ["—"] + list(raw.columns)
        mapping = {}
        mc = st.columns(2)
        for i, (f, (label, _)) in enumerate(FIELDS.items()):
            cur = guess.get(f)
            sel = mc[i % 2].selectbox(label, cols, cols.index(cur) if cur in cols else 0, key=f"map_{f}_{name}")
            mapping[f] = None if sel == "—" else sel
    o1, o2, o3 = st.columns(3)
    region = o1.selectbox("Макрорегион заказчика", REGIONS, REGIONS.index("Северо-Запад"))
    if mapping.get("okpd2"):
        t41 = o2.selectbox("ОКПД2 41 (здания) →", OBJECT_TYPES, OBJECT_TYPES.index(OKPD_TO_TYPE_DEFAULT["41"]))
        t42 = o3.selectbox("ОКПД2 42 (сооружения) →", OBJECT_TYPES, OBJECT_TYPES.index(OKPD_TO_TYPE_DEFAULT["42"]))
    else:
        t41 = o2.selectbox("Тип, если по наименованию не определён", OBJECT_TYPES, OBJECT_TYPES.index("Социальные"))
        t42 = OKPD_TO_TYPE_DEFAULT["42"]
        o3.caption("В выгрузке нет ОКПД2: тип объекта определяется по наименованию объекта закупки "
                   "(дороги и мосты, инженерные сети, социальные объекты, жильё).")
    try:
        contracts, log = aggregate_contracts(raw, mapping)
    except ValueError as e:
        st.error(str(e))
        return
    feats = ex_ante_features(contracts, region, {"41": t41, "42": t42}, t41)
    E = load_models()["exante"]
    pred = E["model"].predict(feats)
    proba = E["clf"].predict_proba(to_lightgbm(feats[E["features"]]))[:, 1]
    keep = [c for c in ["contract_id", "status", "customer", "object", "supplier_inn", "price", "start", "end", "okpd2",
                        "positions", "supplier_prior_contracts"] if contracts[c].notna().any()]
    out = pd.concat([contracts[keep], feats[["object_type", "planned_duration_days", "winter_end"]]], axis=1)
    out["прогноз_задержки_дн"] = pred.round(0)
    out["вероятность_срыва_>90дн"] = proba.round(3)
    out["флаг_риска"] = np.where(proba >= E["threshold"], "ДА", "нет")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Строк → контрактов", f"{log['rows']} → {log['contracts']}")
    s2.metric("Отброшено (нет цены/дат)", log["dropped_invalid"])
    s3.metric("С флагом риска", f"{(out['флаг_риска'] == 'ДА').sum()} из {len(out)}")
    s4.metric("Сдача зимой", f"{100 * out['winter_end'].mean():.0f} %")
    st.dataframe(out.sort_values("вероятность_срыва_>90дн", ascending=False), hide_index=True, height=420)
    st.download_button("⬇️ Результат проверки (CSV для Excel)", csv_bytes(out), "eis_risk_check.csv", "text/csv",
                       key="dl_eis")


metrics = load_json("metrics.json")
prep = load_json("data_prep.json")
summary = load_csv("causal_summary.csv")
exp_meta = load_json("causal_experiment_meta.json")

# ---------------------------------------------------------------- шапка ------------------------
st.title("🏗️ СПА — причины нарушения сроков строительных проектов")
st.caption("Прогноз задержки · генератор данных с заданной причинной структурой · сравнение причинных оценок "
           "с показателями важности · пакетная проверка контрактов")
if metrics:
    t, r, iv = metrics["test"], metrics["risk_flag"], metrics["interval"]
    c = st.columns(4)
    c[0].metric("MAE на тесте 2024", f"{t['mae']:.1f} дн", f"{-100 * t['improvement_vs_baseline']:.0f} % к базовому",
                delta_color="inverse", border=True, help="Средняя абсолютная ошибка итоговой модели на 2024 годе, "
                                                         "который не участвовал ни в обучении, ни в выборе модели")
    c[1].metric("Флаг «> 90 дней»", f"{r['test_caught']} из {r['test_positives']}", "срывов поймано на тесте",
                delta_color="off", border=True)
    c[2].metric("Интервал P10–P90", f"{100 * iv['coverage_test']:.0f} %", "покрытие на тесте 2024",
                delta_color="off", border=True)
    c[3].metric("Причинный эксперимент", f"{exp_meta.get('runs', 0)} прогонов",
                f"{exp_meta.get('configs', 0)} конфигураций × {exp_meta.get('reps', 0)}", delta_color="off", border=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Прогноз задержки", "🧪 Генератор данных", "⚖️ Причинность и важность",
                                        "📑 Пакетная проверка (ЕИС)", "ℹ️ О проекте"])

# ---------------------------------------------------------------- 1. прогноз -------------------
with tab1:
    clean = load_clean()
    test = clean[clean["end_year"] == 2024].reset_index(drop=True)
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        opts = ["— ввести вручную —"] + [f"{r.project_id} · {r.object_type} · факт {r.delay_days:+.0f} дн"
                                         for r in test.itertuples()]
        choice = st.selectbox("Заполнить данными проекта из теста 2024 (модель его не видела)", opts, index=1)
        src = test.iloc[opts.index(choice) - 1] if choice != opts[0] else None
        k = src["project_id"] if src is not None else "manual"

        def v(col, default):
            return default if src is None or pd.isna(src[col]) else src[col]

        a, b = st.columns(2)
        obj = a.selectbox("Тип объекта", OBJECT_TYPES, OBJECT_TYPES.index(v("object_type", "Жилые дома")), key=f"o{k}")
        ctype = b.selectbox("Тип контракта", CONTRACT_TYPES, CONTRACT_TYPES.index(v("contract_type", "гос")), key=f"c{k}")
        reg = a.selectbox("Макрорегион", REGIONS, REGIONS.index(v("region", "Северо-Запад")), key=f"r{k}")
        budget = b.number_input("Бюджет, млн ₽", 5.0, 20000.0, float(v("budget_mln", 400.0)), 10.0, key=f"b{k}")
        dur = a.number_input("Плановая длительность, дн", 60, 1500, int(v("planned_duration_days", 450)), 10, key=f"d{k}")
        winter = b.toggle("Плановая сдача зимой (дек–фев)", bool(v("winter_end", 0)), key=f"w{k}")
        exp = a.number_input("Опыт подрядчика, лет", 0.0, 40.0, float(v("contractor_exp_years", 8.0)), 0.5, key=f"e{k}")
        st.markdown("**Ход работ**")
        a2, b2 = st.columns(2)
        pay = a2.slider("Задержки оплат, дн", 0, 200, int(v("payment_delay_days", 0)), key=f"p{k}")
        chg = b2.slider("Изменения проекта, шт", 0, 15, int(v("change_orders", 2)), key=f"ch{k}")
        dis = a2.slider("Перебои поставок, шт", 0, 12, int(v("supply_disruptions", 1)), key=f"s{k}")
        wea = b2.slider("Погодный простой, дн", 0, 120, int(v("weather_downtime_days", 15)), key=f"h{k}")
    row = pd.DataFrame([{
        "object_type": obj, "contract_type": ctype, "region": reg, "budget_mln": budget,
        "planned_duration_days": dur, "budget_per_month": budget / (dur / 30.44), "winter_end": int(winter),
        "contractor_exp_years": exp, "new_firm": int(exp < 1), "payment_delay_days": pay, "change_orders": chg,
        "supply_disruptions": dis, "weather_downtime_days": wea}])
    res = predict_full(row).iloc[0]
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Прогноз задержки", f"{res['прогноз_дн']:+.0f} дн", border=True)
        m2.metric("Интервал P10–P90", f"{res['P10_дн']:+.0f} … {res['P90_дн']:+.0f}", border=True)
        m3.metric("P(срыв > 90 дн)", f"{100 * res['вероятность_срыва_>90дн']:.0f} %", border=True)
        thr = load_models()["risk"]["threshold"]
        if res["флаг_риска"] == "ДА":
            st.error(f"⚠️ Флаг риска: вероятность срыва больше {RISK_THRESHOLD_DAYS} дней ≥ {thr:.2f} "
                     "(порог выбран по цене ошибок: пропуск срыва в 5 раз дороже лишней проверки)")
        else:
            st.success(f"Флаг риска не поднят: вероятность ниже порога {thr:.2f}")
        if src is not None:
            st.info(f"Фактическая задержка проекта {src['project_id']}: **{src['delay_days']:+.0f} дн** · "
                    f"ошибка прогноза {res['прогноз_дн'] - src['delay_days']:+.0f} дн")
        contrib, base = shap_one(row)
        st.plotly_chart(plots.shap_bars(contrib, base), key="shap_one")
        st.caption("SHAP показывает, **как модель пришла к прогнозу**, но не что изменится, если вмешаться в фактор. "
                   "Это разные вопросы — см. вкладку «Причинность и важность».")

# ---------------------------------------------------------------- 2. генератор -----------------
with tab2:
    st.subheader("Генератор данных с заданной причинной структурой")
    st.caption("Каждая переменная вычисляется из своих причин по структурным уравнениям, поэтому истинный эффект "
               "любого фактора известен: он считается вмешательством do(X) в сам генератор.")
    with st.form("gen"):
        c1, c2, c3 = st.columns(3)
        n = c1.select_slider("Объём выборки", [500, 1000, 2000, 5000, 10000], value=1000)
        strength = c1.segmented_control("Сила причинных связей", ["weak", "medium", "strong"], default="medium",
                                        format_func=STRENGTH_RU.get, required=True)
        n_lat = c2.segmented_control("Ненаблюдаемые общие причины", [0, 1, 2], default=2, required=True)
        nonlin = c2.toggle("Нелинейные зависимости (пороги, взаимодействия, долгострои)", True)
        miss = c3.slider("Доля пропусков в факторах хода работ, %", 0, 30, 0, 5)
        noise = c3.slider("Шум измерения факторов, %", 0, 30, 0, 5)
        seed = c3.number_input("Начальное значение (seed)", 0, 10_000, 42)
        if st.form_submit_button("Сгенерировать", type="primary"):
            st.session_state["gen_params"] = (tuple(GenConfig(n=n, strength=strength, n_latent=int(n_lat), nonlinear=nonlin,
                                                       missing_share=miss / 100, noise_share=noise / 100)
                                             .as_dict().items()), int(seed))
    cfg_items, gseed = st.session_state.get("gen_params", (tuple(GenConfig().as_dict().items()), 42))
    cfg = GenConfig(**dict(cfg_items))
    obs = cached_generate(cfg_items, gseed)
    g1, g2 = st.columns([1.25, 1], gap="large")
    with g1:
        st.plotly_chart(plots.dag_figure(cfg.n_latent), key="dag")
        st.caption("Синие — наблюдаемые факторы, красные кольца — ненаблюдаемые причины, ромб — следствие задержки "
                   "(допсоглашения о переносе срока).")
    with g2:
        y = obs["delay_days"]
        k1, k2, k3 = st.columns(3)
        k1.metric("Проектов", f"{len(obs):,}".replace(",", " "))
        k2.metric("Опоздали", f"{100 * (y > 0).mean():.0f} %")
        k3.metric("Медиана", f"{y.median():.0f} дн")
        st.plotly_chart(plots.delay_hist(y, height=260), key="hist_gen")
        te = cached_true_effects(cfg.strength, cfg.n_latent, cfg.nonlinear)
        st.markdown("**Истинные эффекты (вмешательство в генератор)**")
        st.dataframe(pd.DataFrame({"Фактор": [FACTORS[f]["label"] for f in te.index],
                                   "Вмешательство": [FACTORS[f]["unit"] for f in te.index],
                                   "Эффект на задержку, дн": te.round(1).to_numpy()}), hide_index=True, height=320)
    st.dataframe(obs.head(200).assign(planned_end=obs["planned_end"].head(200).dt.date), height=260)
    st.download_button("⬇️ Скачать выборку (CSV для Excel)", csv_bytes(obs), f"generated_n{len(obs)}_seed{gseed}.csv",
                       "text/csv", key="dl_gen")

# ---------------------------------------------------------------- 3. причинность ---------------
with tab3:
    st.subheader("Истинный эффект против причинных оценок и показателей важности")
    cfg_items, _ = st.session_state.get("gen_params", (tuple(GenConfig().as_dict().items()), 42))
    cfg = GenConfig(**dict(cfg_items))
    st.caption(f"Данные: настройки вкладки «Генератор» — n = {cfg.n}, сила {STRENGTH_RU[cfg.strength]}, "
               f"скрытых причин {cfg.n_latent}, {'нелинейные' if cfg.nonlinear else 'линейные'} зависимости, "
               f"пропусков {cfg.missing_share:.0%}, шум {cfg.noise_share:.0%}.")
    with st.form("quick"):
        q1, q2, q3 = st.columns(3)
        reps = q1.slider("Реализаций (быстрый прогон)", 1, 5, 2)
        use_dml = q2.toggle("EconML DML (медленнее)", True)
        with_pc = q3.toggle("Восстановление структуры PC", True)
        if st.form_submit_button("Запустить сравнение", type="primary"):
            if cfg.n > 5000:
                st.warning("Для быстрого прогона объём ограничен 5000 — полный расчёт по 10 000 есть в предрасчёте ниже.")
            st.session_state["quick_params"] = (tuple(GenConfig(**{**dict(cfg_items), "n": min(cfg.n, 5000)}).as_dict().items()),
                                         reps, use_dml, with_pc)
    if "quick_params" in st.session_state:
        tab, mets = cached_quick_run(*st.session_state["quick_params"])
        st.plotly_chart(plots.effects_bar(tab), key="effects_bar")
        agree_rank = int(tab["perm"].rank(ascending=False)["ext_agreements"])
        cA, cB, cC = st.columns(3)
        rel = lambda col: (np.abs(tab[col] - tab["true"])[tab["true"].abs() > 0] / tab["true"].abs()[tab["true"].abs() > 0]).mean()  # noqa: E731
        cA.metric("Ошибка DoWhy", f"{100 * rel('dowhy'):.0f} %", help="Средняя относительная ошибка по факторам")
        cB.metric("Ошибка парной регрессии", f"{100 * rel('naive'):.0f} %")
        cC.metric("«Допсоглашения»: место по важности", f"{agree_rank} из {len(FACTORS)}",
                  help="Истинный эффект допсоглашений на задержку равен нулю: они — её следствие")
        st.plotly_chart(plots.importance_vs_truth(tab), key="imp_truth")
        show = tab.rename(columns={"true": "истина", "naive": "парная регр.", "dowhy": "DoWhy", "dml": "DML",
                                   "perm": "перестан. важн.", "shap": "|SHAP|", "sd": "СКО"})
        show.index = [f"{FACTORS[f]['label']} ({FACTORS[f]['unit']})" for f in show.index]
        st.dataframe(show.round(2))
        if st.session_state["quick_params"][3]:
            st.caption(f"PC: SHD до истинного графа {mets['pc_shd'].mean():.1f} "
                       f"(пропущено рёбер {mets['pc_missing_edges'].mean():.1f}, лишних {mets['pc_extra_edges'].mean():.1f} "
                       f"из {int(mets['pc_true_edges'].iloc[0])}).")
    else:
        st.info("Нажмите «Запустить сравнение». Один прогон на 1000 проектов занимает несколько секунд.")

    st.divider()
    st.subheader("Расширенный эксперимент (предрасчёт)")
    if summary is None:
        st.warning("Нет reports/causal_summary.csv — запустите: python scripts/run_causal_experiment.py")
    else:
        st.caption(f"{exp_meta.get('configs')} конфигураций × {exp_meta.get('reps')} независимых реализаций = "
                   f"{exp_meta.get('runs')} прогонов. Точки — среднее, усы — 95 % ДИ. База: n = 1000, средняя сила, "
                   "без скрытых причин, линейно, без пропусков; в каждой строке меняется одно свойство.")
        st.plotly_chart(plots.experiment_panel(summary, "rel_err", ["naive", "dowhy", "dml"],
                                               "средняя относительная ошибка эффекта, %"), key="exp_err")
        st.plotly_chart(plots.experiment_panel(summary, "spearman", ["perm", "shap", "dowhy"],
                                               "ранговая согласованность с истиной (Спирмен)", pct=False),
                        key="exp_rank")
        st.plotly_chart(plots.experiment_panel(summary, "shd", ["pc"], "SHD до истинного графа (PC)", pct=False),
                        key="exp_shd")
        cols = {"group": "Свойство", "level": "Значение", "naive_rel_err_mean": "Ошибка парной регр.",
                "dowhy_rel_err_mean": "Ошибка DoWhy", "dml_rel_err_mean": "Ошибка DML",
                "perm_spearman_mean": "Спирмен: перестан.", "perm_agree_top3_share": "Допсогл. в топ-3",
                "pc_shd_mean": "SHD (PC)"}
        st.dataframe(summary[list(cols)].rename(columns=cols).round(3), hide_index=True)

# ---------------------------------------------------------------- 4. пакетная проверка --------
with tab4:
    st.subheader("Пакетная проверка контрактов")
    mode = st.radio("Что загружаем", ["Выгрузка реестра контрактов ЕИС (CSV/XLSX)", "Таблица проектов (все признаки)"],
                    horizontal=True)
    if mode.startswith("Выгрузка"):
        render_eis()
    else:
        tmpl = load_clean().query("end_year == 2024").head(5)[["project_id"] + FEATURES]
        st.download_button("⬇️ Шаблон таблицы проектов (CSV)", csv_bytes(tmpl), "projects_template.csv", "text/csv",
                           key="dl_tmpl")
        up2 = st.file_uploader("Таблица проектов в формате шаблона", type=["csv", "xlsx"], key="proj_up")
        if up2 is not None:
            dfp = read_any(up2.getvalue(), up2.name)
            miss_cols = [c for c in FEATURES if c not in dfp.columns]
            if miss_cols:
                st.error("Нет столбцов: " + ", ".join(miss_cols))
            else:
                for c in FEATURES:
                    if c not in ("object_type", "contract_type", "region"):
                        dfp[c] = pd.to_numeric(dfp[c].astype(str).str.replace(",", "."), errors="coerce")
                bad = ~dfp["object_type"].isin(OBJECT_TYPES) | ~dfp["region"].isin(REGIONS)
                if bad.any():
                    st.warning(f"{int(bad.sum())} строк с незнакомыми категориями — прогноз для них менее надёжен")
                outp = pd.concat([dfp, predict_full(dfp)], axis=1)
                st.dataframe(outp, hide_index=True)
                st.download_button("⬇️ Результат (CSV для Excel)", csv_bytes(outp), "projects_forecast.csv", "text/csv",
                                   key="dl_proj")

# ---------------------------------------------------------------- 5. о проекте ----------------
with tab5:
    st.subheader("Что сделано: от данных до продукта")
    if prep and metrics:
        lg = prep["log"]
        st.markdown(
            f"1. **Данные.** Выборка проектов: {lg['rows_raw']} записей → {lg['rows_clean']} после очистки "
            f"(дубли {lg['duplicates_removed']}, ошибки дат {lg['date_errors_removed']}, единицы {lg['budget_units_fixed']}, "
            f"справочники {lg['renamed_reference']}, недопустимые значения {lg['invalid_to_missing']}); "
            f"автопроверки {prep['checks_passed']}/{prep['checks_total']}.\n"
            f"2. **Разбиение по времени.** Обучение 2018–2022 ({metrics['split']['train']}), выбор 2023 "
            f"({metrics['split']['valid']}), тест 2024 ({metrics['split']['test']}) — открыт один раз.\n"
            f"3. **Модели.** Optuna (TPE, seed 42) на 4 блоках временно́й кросс-валидации; итог — {metrics['best_model']}: "
            f"MAE теста {metrics['test']['mae']} дн против {metrics['test']['baseline_mae']} у медианы.\n"
            f"4. **Утечка.** «Допсоглашения о сроке» коррелируют с задержкой на {metrics['leakage_check']['corr_with_target']}, "
            "но являются её следствием — исключены из признаков.\n"
            f"5. **Причинный анализ.** Генератор с заданным графом, {exp_meta.get('runs', '—')} прогонов эксперимента.")
        comp = pd.DataFrame(metrics["comparison"])
        st.dataframe(comp[["name", "cv_mae", "train_mae", "valid_mae", "valid_ci_lo", "valid_ci_hi", "trials"]].rename(
            columns={"name": "Модель", "cv_mae": "CV MAE", "train_mae": "MAE train", "valid_mae": "MAE 2023",
                     "valid_ci_lo": "ДИ от", "valid_ci_hi": "ДИ до", "trials": "попыток Optuna"}), hide_index=True)
        st.plotly_chart(plots.optuna_history(metrics["tuning"]), key="optuna")
        st.markdown("**Версии библиотек, на которых обучены модели**")
        st.json(json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))["versions"], expanded=False)
