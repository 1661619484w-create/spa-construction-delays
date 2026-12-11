"""Шаг 5: расширенный эксперимент — 12 конфигураций × 30 независимых реализаций.

Запуск из корня проекта:  python scripts/run_causal_experiment.py [--reps 30] [--jobs 2]
(≈ 8 минут на 2 ядрах). Результаты: reports/causal_*.csv — их читает приложение.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spa.config import REPORTS_DIR  # noqa: E402
from spa.experiment import all_true_effects, design, one_job, summarize, te_key  # noqa: E402
from spa.utils import versions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()
    cfgs = design()
    te = all_true_effects(cfgs)
    te_rows = [{"strength": k[0], "n_latent": k[1], "nonlinear": k[2], **v.to_dict()} for k, v in te.items()]
    pd.DataFrame(te_rows).to_csv(REPORTS_DIR / "causal_true_effects.csv", index=False, encoding="utf-8")
    print(f"истинные эффекты: {time.time() - t0:.0f} c")

    jobs = [(cid, g, lvl, cfg, rep, te[te_key(cfg)]) for cid, (g, lvl, cfg) in enumerate(cfgs)
            for rep in range(1, args.reps + 1)]
    out = Parallel(n_jobs=args.jobs, verbose=5)(delayed(one_job)(*j) for j in jobs)
    runs = pd.DataFrame([o[0] for o in out])
    est = pd.concat([o[1] for o in out], ignore_index=True)
    runs.to_csv(REPORTS_DIR / "causal_runs.csv", index=False, encoding="utf-8")
    est.round(4).to_csv(REPORTS_DIR / "causal_estimates.csv", index=False, encoding="utf-8")
    summ = summarize(runs)
    summ.round(4).to_csv(REPORTS_DIR / "causal_summary.csv", index=False, encoding="utf-8")
    meta = {"configs": len(cfgs), "reps": args.reps, "runs": len(runs), "seconds": round(time.time() - t0, 1),
            "versions": versions()}
    (REPORTS_DIR / "causal_experiment_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                             encoding="utf-8")
    cols = ["group", "level", "naive_rel_err_mean", "dowhy_rel_err_mean", "dml_rel_err_mean", "perm_spearman_mean",
            "perm_agree_top3_share", "pc_shd_mean"]
    print(summ[cols].round(3).to_string())
    print(meta)


if __name__ == "__main__":
    main()
