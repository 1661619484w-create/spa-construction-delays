"""Шаг 3–4: подбор Optuna, сравнение моделей, итоговая модель, интервал P10–P90, флаг риска.

Запуск из корня проекта:  python scripts/train_models.py      (≈ 1,5 минуты на 2 ядрах)
Результаты: models/*.joblib, reports/metrics.json, reports/experiments.csv, reports/*.csv
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spa.config import (CLEAN_PATH, EX_ANTE_FEATURES, FEATURES, LEAKAGE_FEATURE, MODELS_DIR,  # noqa: E402
                        REPORTS_DIR, RISK_THRESHOLD_DAYS, SEED, TARGET)
from spa.features import cv_folds, temporal_split, to_catboost, to_lightgbm  # noqa: E402
from spa.modeling import (MODEL_NAMES, DelayModel, best_threshold, bootstrap_ci, conformal_q,  # noqa: E402
                          cv_score, fit_classifier, fit_quantile, mae, paired_bootstrap_diff, tune)
from spa.utils import file_sha256, versions  # noqa: E402

N_TRIALS = {"huber": 20, "rf": 20, "lgbm": 30, "catboost": 25}


def main():
    t0 = time.time()
    df = pd.read_csv(CLEAN_PATH, parse_dates=["planned_start", "planned_end", "actual_end", "record_date"])
    data_hash = file_sha256(CLEAN_PATH)
    sp = temporal_split(df)
    train, valid, test = sp["train"], sp["valid"], sp["test"]
    folds = cv_folds(train)
    log_rows: list[dict] = []
    res: dict = {"split": {k: len(v) for k, v in sp.items()},
                 "cv_blocks": [{"train": int(len(a)), "valid": int(len(b))} for a, b in folds]}

    # --- 1. подбор и сравнение на одинаковых условиях -------------------------------------------
    tuned = {"median": {"params": {}, "cv_mae": cv_score("median", {}, train, folds, FEATURES)["cv_mae"],
                        "trials": 0, "history": []}}
    for kind in ["huber", "rf", "lgbm", "catboost"]:
        ts = time.time()
        tuned[kind] = tune(kind, train, folds, FEATURES, N_TRIALS[kind], log_rows, data_hash)
        tuned[kind]["seconds"] = round(time.time() - ts, 1)
        print(f"{kind}: CV MAE {tuned[kind]['cv_mae']:.2f} ({tuned[kind]['seconds']} c)")

    # OOF-прогнозы лучших параметров + обучение на всём train → valid 2023
    comp, oof, valid_pred, models_valid = [], {}, {}, {}
    for kind in ["median", "huber", "rf", "lgbm", "catboost"]:
        p = tuned[kind]["params"]
        fold_params = {k: v for k, v in p.items() if k not in ("iterations", "n_estimators")}
        cvr = cv_score(kind, fold_params, train, folds, FEATURES)
        oof[kind] = cvr["oof"]
        m = DelayModel(kind, FEATURES, p).fit(train, train[TARGET])
        tr_pred = m.predict(train)
        models_valid[kind] = m
        valid_pred[kind] = m.predict(valid)
        lo, hi = bootstrap_ci(valid[TARGET], valid_pred[kind])
        comp.append({"model": kind, "name": MODEL_NAMES[kind], "cv_mae": round(cvr["cv_mae"], 2),
                     "train_mae": round(mae(train[TARGET], tr_pred), 2),
                     "valid_mae": round(mae(valid[TARGET], valid_pred[kind]), 2),
                     "valid_ci_lo": round(lo, 2), "valid_ci_hi": round(hi, 2),
                     "params": json.dumps(p), "trials": tuned[kind]["trials"]})
        log_rows.append({"model": kind, "stage": "valid_2023", "trial": None, "params": json.dumps(p),
                         "cv_mae": round(cvr["cv_mae"], 3), "valid_mae": round(mae(valid[TARGET], valid_pred[kind]), 3),
                         "data_sha256": data_hash[:12], "seed": SEED})
    comp = pd.DataFrame(comp)
    comp.to_csv(REPORTS_DIR / "model_comparison.csv", index=False, encoding="utf-8")
    # выбор: лучший CV MAE (4 блока, больше проектов, чем один год valid); valid 2023 — подтверждение
    best_kind = comp[comp["model"] != "median"].sort_values("cv_mae").iloc[0]["model"]
    res["best_model"] = best_kind

    # парные сравнения на всех прогнозах вне выборки (CV-блоки + 2023)
    mask = ~np.isnan(oof["huber"])
    y_all = np.concatenate([train[TARGET].to_numpy()[mask], valid[TARGET].to_numpy()])
    allp = {k: np.concatenate([oof[k][mask], valid_pred[k]]) for k in oof}
    res["n_out_of_sample"] = int(len(y_all))
    err = np.abs(y_all - allp[best_kind])
    longm = y_all > 365
    res["long_delays_oos"] = {"n": int(longm.sum()), "share_projects": round(float(longm.mean()), 3),
                              "share_of_total_error": round(float(err[longm].sum() / err.sum()), 3),
                              "all_underestimated": bool((allp[best_kind][longm] < y_all[longm]).all()),
                              "mae_long": round(float(err[longm].mean()), 1),
                              "mae_rest": round(float(err[~longm].mean()), 1)}
    res["paired"] = {f"{best_kind}_vs_{k}": paired_bootstrap_diff(y_all, allp[best_kind], allp[k])
                     for k in ["median", "huber", "rf", "lgbm", "catboost"] if k != best_kind}

    # проверка на утечку: признак «допсоглашения о переносе срока»
    p_cb = {k: v for k, v in tuned["catboost"]["params"].items() if k != "iterations"}
    with_leak = cv_score("catboost", p_cb, train, folds, FEATURES + [LEAKAGE_FEATURE])["cv_mae"]
    res["leakage_check"] = {"cv_mae_without": round(tuned["catboost"]["cv_mae"], 2),
                            "cv_mae_with_ext_agreements": round(with_leak, 2),
                            "corr_with_target": round(float(train[[LEAKAGE_FEATURE, TARGET]].corr().iloc[0, 1]), 3)}

    # --- 2. итоговая модель: переобучение на 2018–2023, тест 2024 открывается один раз -------------
    trval = pd.concat([train, valid])
    final = DelayModel(best_kind, FEATURES, tuned[best_kind]["params"]).fit(trval, trval[TARGET])
    base = DelayModel("median", FEATURES).fit(trval, trval[TARGET])
    pt, pb = final.predict(test), base.predict(test)
    yt = test[TARGET].to_numpy()
    lo, hi = bootstrap_ci(yt, pt)
    long_mask = yt > 365
    res["test"] = {
        "mae": round(mae(yt, pt), 2), "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
        "baseline_mae": round(mae(yt, pb), 2),
        "improvement_vs_baseline": round(1 - mae(yt, pt) / mae(yt, pb), 3),
        "share_abs_err_le_30": round(float((np.abs(yt - pt) <= 30).mean()), 3),
        "n_long_delays": int(long_mask.sum()),
        "mae_without_long": round(mae(yt[~long_mask], pt[~long_mask]), 2),
        "long_delay_errors": [round(float(e), 0) for e in (yt[long_mask] - pt[long_mask])],
    }
    pd.DataFrame({"project_id": test["project_id"], "y_true": yt, "y_pred": pt.round(1)}).to_csv(
        REPORTS_DIR / "test_predictions.csv", index=False, encoding="utf-8")

    # важность признаков на тесте: перестановочная (рост MAE) и средний |SHAP|
    if best_kind == "catboost":
        Xt = to_catboost(test[FEATURES])
        shap_vals = final.model.get_feature_importance(type="ShapValues", data=Pool(Xt, cat_features=[0, 1, 2]))[:, :-1]
    else:
        import shap
        Xt = to_lightgbm(test[FEATURES])
        shap_vals = shap.TreeExplainer(final.model).shap_values(Xt)
    perm = permutation_importance(final.model, Xt, yt, scoring="neg_mean_absolute_error", n_repeats=10,
                                  random_state=SEED)
    imp = pd.DataFrame({"feature": FEATURES, "perm_mae_increase": perm.importances_mean.round(2),
                        "perm_std": perm.importances_std.round(2),
                        "mean_abs_shap": np.abs(shap_vals).mean(axis=0).round(2)}).sort_values("perm_mae_increase",
                                                                                                ascending=False)
    imp.to_csv(REPORTS_DIR / "importance_final.csv", index=False, encoding="utf-8")

    # --- 3. интервал P10–P90: квантильный LightGBM + конформная поправка по 2023 ---------------------
    lp = tuned["lgbm"]["params"]
    qp = {"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20, "subsample": 0.8,
          "colsample_bytree": 0.8, "n_estimators": 300}  # консервативные параметры для квантилей
    q10 = fit_quantile(train, train[TARGET], FEATURES, qp, 0.1)
    q90 = fit_quantile(train, train[TARGET], FEATURES, qp, 0.9)
    lo_v, hi_v = q10.predict(to_lightgbm(valid[FEATURES])), q90.predict(to_lightgbm(valid[FEATURES]))
    Q = conformal_q(valid[TARGET].to_numpy(), lo_v, hi_v, alpha=0.2)
    lo_t, hi_t = q10.predict(to_lightgbm(test[FEATURES])), q90.predict(to_lightgbm(test[FEATURES]))
    res["interval"] = {
        "raw_coverage_valid": round(float(((valid[TARGET] >= lo_v) & (valid[TARGET] <= hi_v)).mean()), 3),
        "raw_coverage_test": round(float(((yt >= lo_t) & (yt <= hi_t)).mean()), 3),
        "conformal_q_days": round(Q, 1),
        "coverage_test": round(float(((yt >= lo_t - Q) & (yt <= hi_t + Q)).mean()), 3),
        "median_width_test": round(float(np.median(hi_t - lo_t + 2 * Q)), 1),
    }

    # --- 4. флаг «задержка > 90 дней»: классификатор, порог по цене ошибок на 2023 -------------------
    # порог выбирается по цене ошибок на ВСЕХ прогнозах вне выборки (4 блока CV + 2023), а не на одном году
    cp = {"learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20, "subsample": 0.8,
          "colsample_bytree": 0.8, "n_estimators": 300}  # консервативные параметры → калиброванные вероятности

    def oof_proba(feats):
        y_oof, p_oof = [], []
        for tr_idx, va_idx in folds:
            tr, va = train.iloc[tr_idx], train.iloc[va_idx]
            c = fit_classifier(tr, (tr[TARGET] > RISK_THRESHOLD_DAYS).astype(int), feats, cp)
            p_oof.append(c.predict_proba(to_lightgbm(va[feats]))[:, 1])
            y_oof.append((va[TARGET] > RISK_THRESHOLD_DAYS).astype(int).to_numpy())
        c = fit_classifier(train, (train[TARGET] > RISK_THRESHOLD_DAYS).astype(int), feats, cp)
        p_oof.append(c.predict_proba(to_lightgbm(valid[feats]))[:, 1])
        y_oof.append((valid[TARGET] > RISK_THRESHOLD_DAYS).astype(int).to_numpy())
        return c, np.concatenate(y_oof), np.concatenate(p_oof)

    ytr = (train[TARGET] > RISK_THRESHOLD_DAYS).astype(int)
    clf, y_oof, p_oof = oof_proba(FEATURES)
    pv = clf.predict_proba(to_lightgbm(valid[FEATURES]))[:, 1]
    yv = (valid[TARGET] > RISK_THRESHOLD_DAYS).astype(int).to_numpy()
    thr, cost_table = best_threshold(y_oof, p_oof)
    cost_table.to_csv(REPORTS_DIR / "risk_threshold_costs.csv", index=False, encoding="utf-8")
    ptest = clf.predict_proba(to_lightgbm(test[FEATURES]))[:, 1]
    ytest = (yt > RISK_THRESHOLD_DAYS).astype(int)
    flag = ptest >= thr
    res["risk_flag"] = {"threshold": thr, "brier_valid": round(brier_score_loss(yv, pv), 3),
                        "brier_test": round(brier_score_loss(ytest, ptest), 3),
                        "test_positives": int(ytest.sum()), "test_caught": int((flag & (ytest == 1)).sum()),
                        "test_flagged": int(flag.sum()), "test_false_alarms": int((flag & (ytest == 0)).sum()),
                        "share_positive_train": round(float(ytr.mean()), 3), "n_threshold_selection": int(len(y_oof)),
                        "test_recall": round(float((flag & (ytest == 1)).sum() / max(ytest.sum(), 1)), 3)}

    # --- 5. модель «на момент подписания контракта» (признаки из выгрузки ЕИС) ----------------------
    ea_params = {k: v for k, v in tuned["catboost"]["params"].items()}
    ea = DelayModel("catboost", EX_ANTE_FEATURES, ea_params).fit(trval, trval[TARGET])
    ea_clf, ea_y, ea_p = oof_proba(EX_ANTE_FEATURES)
    ea_thr, _ = best_threshold(ea_y, ea_p)
    ea_ptest = ea_clf.predict_proba(to_lightgbm(test[EX_ANTE_FEATURES]))[:, 1]
    res["ex_ante"] = {"test_mae": round(mae(yt, ea.predict(test)), 2), "threshold": ea_thr,
                      "test_caught": int(((ea_ptest >= ea_thr) & (ytest == 1)).sum()),
                      "test_flagged": int((ea_ptest >= ea_thr).sum())}

    # --- сохранение ---------------------------------------------------------------------------------
    MODELS_DIR.mkdir(exist_ok=True)
    meta = {"features": FEATURES, "ex_ante_features": EX_ANTE_FEATURES, "target": TARGET,
            "best_model": best_kind, "risk_threshold_days": RISK_THRESHOLD_DAYS, "risk_proba_threshold": thr,
            "ex_ante_risk_proba_threshold": ea_thr, "conformal_q_days": Q, "data_sha256": data_hash,
            "train_years": "2018–2023 (итоговая модель)", "versions": versions(), "seed": SEED}
    joblib.dump({"model": final, "meta": meta}, MODELS_DIR / "delay_model.joblib", compress=3)
    joblib.dump({"q10": q10, "q90": q90, "conformal_q": Q, "features": FEATURES}, MODELS_DIR / "interval_p10_p90.joblib",
                compress=3)
    joblib.dump({"model": clf, "threshold": thr, "features": FEATURES}, MODELS_DIR / "risk_flag.joblib", compress=3)
    joblib.dump({"model": ea, "clf": ea_clf, "threshold": ea_thr, "features": EX_ANTE_FEATURES},
                MODELS_DIR / "ex_ante_model.joblib", compress=3)
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    res["tuning"] = {k: {"cv_mae": round(v["cv_mae"], 2), "trials": v["trials"], "seconds": v.get("seconds"),
                         "params": v["params"], "history": [round(h, 2) for h in v["history"]]}
                     for k, v in tuned.items()}
    res["comparison"] = comp.drop(columns=["params"]).to_dict(orient="records")
    res["data_sha256"] = data_hash
    res["total_seconds"] = round(time.time() - t0, 1)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float),
                                              encoding="utf-8")
    pd.DataFrame(log_rows).to_csv(REPORTS_DIR / "experiments.csv", index=False, encoding="utf-8")
    print(json.dumps({k: res[k] for k in ["best_model", "test", "interval", "risk_flag", "ex_ante", "leakage_check",
                                          "long_delays_oos", "paired"]},
                     ensure_ascii=False, indent=1, default=float))
    print(comp.drop(columns=["params"]).to_string())


if __name__ == "__main__":
    main()
