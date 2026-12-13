# Мониторинг ML-модели (credit-g)

CatBoost → имитация дрифта → Evidently → fairness по sex → F1 в Prometheus → алерт.

## Запуск
```bash
docker compose up --build
```
- Evidently-отчёт: `reports/drift_report.html`
- Метрики: http://localhost:8000/metrics
- Prometheus: http://localhost:9090/alerts (график: `credit_model_f1`)
- Alertmanager: http://localhost:9093

Первые 90 с отдаётся F1 на обычном тесте, затем на дрифтовом батче. Ещё через ~30–40 с алерт `ModelF1Low` переходит Inactive → Pending → Firing.

Повторить демо: `docker compose restart monitor`.

Без Docker (только расчёты и отчёты): `pip install -r requirements.txt && python monitor.py`

## Как устроено
- **Модель:** CatBoost, целевой класс 1 = good. Пол берётся из `personal_status`, сам признак в модель не подаётся.
- **Дрифт:** `age + 5` и ресэмплинг теста: доля bad 30% → 70%.
- **Evidently:** `DataDriftPreset`, признаки + target + prediction. Порог датасетного дрифта снижен с 0.5 до 0.3 (доли дрейфующих колонок).
- **Fairness:** selection rate, accuracy, F1, TPR, FPR по полу; demographic parity difference и disparate impact (female/male). Всё в `reports/fairness.csv`.
- **Алерт:** `credit_model_f1 < 0.75` в течение 30 с.

## Выводы
- Сдвиг возраста сам по себе почти не меняет F1; падение вызвано сменой баланса классов (см. `reports/summary.json`).
- TPR и FPR меняются мало: модель ведёт себя примерно так же, но плохих заёмщиков стало больше, поэтому падает precision.
- Разрыв по полу мал, но FPR высокий в обеих группах: модель одобряет около половины плохих заёмщиков.
- Ограничения: выборка маленькая (около 100 женщин в тесте); F1 в проде требует отложенных истинных меток.
