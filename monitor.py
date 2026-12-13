"""Мониторинг модели credit-g: обучение -> дрифт -> Evidently -> fairness -> Prometheus."""
import json
import os
import time
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from evidently import Report
from evidently.presets import DataDriftPreset
from prometheus_client import Gauge, start_http_server
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

SEED = 42
OUT = Path("reports")


def load_data():
    data = fetch_openml("credit-g", version=1, as_frame=True)
    X, y = data.data.copy(), data.target
    for col in X.select_dtypes(["category", "object"]).columns:
        X[col] = X[col].astype(str)
    # пол зашит в personal_status: "male single", "female div/dep/mar" и т.д.
    sex = X["personal_status"].str.split().str[0].str.strip("'")
    # чувствительный признак не подаём в модель
    return X.drop(columns="personal_status"), (y == "good").astype(int), sex


def simulate_drift(X, y, sex, bad_share=0.7):
    """+5 лет к age и сдвиг классов: доля bad растёт с 30% до 70%."""
    n = len(y)
    n_bad = int(n * bad_share)
    idx = pd.concat([
        y[y == 0].sample(n_bad, replace=True, random_state=SEED),
        y[y == 1].sample(n - n_bad, replace=True, random_state=SEED),
    ]).index
    X_new = X.loc[idx].reset_index(drop=True)
    X_new["age"] += 5
    return X_new, y.loc[idx].reset_index(drop=True), sex.loc[idx].reset_index(drop=True)


def fairness(y, pred, sex):
    rows = {}
    for group in sorted(sex.unique()):
        m = (sex == group).to_numpy()
        yt, yp = y.to_numpy()[m], pred[m]
        rows[group] = {
            "n": int(m.sum()),
            "selection_rate": yp.mean(),          # доля одобренных
            "accuracy": accuracy_score(yt, yp),
            "f1": f1_score(yt, yp),
            "tpr": recall_score(yt, yp),          # одобрено хороших
            "fpr": yp[yt == 0].mean(),            # одобрено плохих
        }
    return pd.DataFrame(rows).T


def main():
    OUT.mkdir(exist_ok=True)
    X, y, sex = load_data()
    X_train, X_test, y_train, y_test, _, sex_test = train_test_split(
        X, y, sex, test_size=0.3, stratify=y, random_state=SEED)

    cat_cols = X.select_dtypes("object").columns.tolist()
    model = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05,
                               random_seed=SEED, verbose=0, allow_writing_files=False)
    model.fit(X_train, y_train, cat_features=cat_cols)

    X_cur, y_cur, sex_cur = simulate_drift(X_test, y_test, sex_test)
    pred_ref, pred_cur = model.predict(X_test).astype(int), model.predict(X_cur).astype(int)

    # вклад каждого дрифта по отдельности
    X_age = X_test.assign(age=X_test["age"] + 5)
    f1 = {
        "reference": f1_score(y_test, pred_ref),
        "age_drift_only": f1_score(y_test, model.predict(X_age).astype(int)),
        "current": f1_score(y_cur, pred_cur),
    }

    # Evidently: признаки + target + prediction
    ref = X_test.assign(target=y_test.astype(str), prediction=pred_ref.astype(str))
    cur = X_cur.assign(target=y_cur.astype(str), prediction=pred_cur.astype(str))
    snapshot = Report([DataDriftPreset(drift_share=0.3)]).run(current_data=cur, reference_data=ref)
    snapshot.save_html(str(OUT / "drift_report.html"))
    drift = {}
    for metric in snapshot.dict()["metrics"]:
        drift[metric["metric_name"]] = metric["value"]
    (OUT / "drift_metrics.json").write_text(json.dumps(drift, indent=2, default=float))

    fair = pd.concat({"reference": fairness(y_test, pred_ref, sex_test),
                      "current": fairness(y_cur, pred_cur, sex_cur)},
                     names=["data", "sex"])
    fair.to_csv(OUT / "fairness.csv")
    dpd, dir_ = {}, {}
    for name in ("reference", "current"):
        rate = fair.loc[name, "selection_rate"]
        dpd[name] = rate.max() - rate.min()
        dir_[name] = rate["female"] / rate["male"]

    summary = {"f1": f1, "demographic_parity_diff": dpd, "disparate_impact_ratio": dir_}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print(fair.round(3))
    return f1, dpd


def serve(f1, dpd):
    """Отдаём /metrics: сначала нормальные данные, потом дрифт (чтобы увидеть алерт)."""
    g_f1 = Gauge("credit_model_f1", "F1 на последнем батче")
    g_dpd = Gauge("credit_model_demographic_parity_diff", "Разница selection rate по sex")
    delay = int(os.getenv("DRIFT_AFTER", "90"))
    start_http_server(8000)
    g_f1.set(f1["reference"])
    g_dpd.set(dpd["reference"])
    print(f"Метрики: http://localhost:8000/metrics. Дрифт через {delay} с", flush=True)
    time.sleep(delay)
    g_f1.set(f1["current"])
    g_dpd.set(dpd["current"])
    print("Подан дрифтовый батч", flush=True)
    while True:
        time.sleep(60)


if __name__ == "__main__":
    results = main()
    if os.getenv("SERVE") == "1":
        serve(*results)
