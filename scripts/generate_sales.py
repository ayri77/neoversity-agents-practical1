"""Генератор mock-даних продажів магазину електроніки за 2025 рік.

Дані відтворювані (фіксований seed) і містять «зашиті» факти, за якими перевіряємо агента:
- тренд зростання протягом року, літній спад і передноворічний пік — для прогнозу на I квартал 2026;
- найбільше зростання місяць до місяця — листопад (Black Friday): реальна подія, видаляти не можна;
- помилка даних 14 червня: пакет замовлень того дня завантажено тричі (дублі order_id);
- помилка ціни 21 березня: у двох замовлень ноутбуків ціна введена з зайвим нулем;
- тестові замовлення (customer = "TEST", ціна 1 грн) — сміття, яке аналітик видаляє.

Правильні відповіді не задумуються, а обчислюються з уже згенерованих рядків і пишуться в
data/expected_facts.json. Якщо задумане не підтвердилось (наприклад, найбільше зростання вийшло
не в листопаді) — скрипт падає: такі дані для перевірки агента не годяться.

Запуск: python scripts/generate_sales.py
"""

from __future__ import annotations

import csv
import json
import random
import statistics
from datetime import date, timedelta
from pathlib import Path

SEED = 2025
YEAR = 2025
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SALES_PATH = DATA_DIR / "sales_2025.csv"
FACTS_PATH = DATA_DIR / "expected_facts.json"

COLUMNS = ["order_id", "date", "region", "category", "channel", "customer", "quantity", "unit_price", "revenue"]

REGIONS = {"Київ": 0.35, "Львів": 0.2, "Одеса": 0.15, "Харків": 0.15, "Дніпро": 0.15}
CHANNELS = {"online": 0.6, "offline": 0.4}
# категорія: (частка замовлень, мінімальна ціна, максимальна ціна, максимальна кількість у замовленні)
CATEGORIES = {
    "ноутбуки": (0.18, 22_000, 65_000, 1),
    "смартфони": (0.27, 7_000, 45_000, 1),
    "навушники": (0.25, 900, 9_000, 2),
    "аксесуари": (0.30, 150, 2_500, 3),
}

BASE_ORDERS_PER_DAY = 9
# сезонність по місяцях: літній спад, осінь вище, грудень — подарунки
SEASONALITY = {1: 0.9, 2: 0.88, 3: 0.95, 4: 0.97, 5: 0.95, 6: 0.85, 7: 0.8, 8: 0.85, 9: 0.98, 10: 1.0, 11: 1.0, 12: 1.2}
TREND_END = 1.25  # за рік попит плавно зростає на 25 %
WEEKEND_FACTOR = 1.2
BLACK_FRIDAY_WEEK = (date(2025, 11, 24), date(2025, 11, 30))  # Black Friday 2025 — 28 листопада
BLACK_FRIDAY_FACTOR = 3.0

DUPLICATE_DAY = date(2025, 6, 14)
DUPLICATE_COPIES = 2  # окрім оригіналу — ще два завантаження того самого пакета
PRICE_TYPO_DAY = date(2025, 3, 21)
PRICE_TYPO_ORDERS = 2  # скільки замовлень ноутбуків цього дня отримали ціну ×10
TEST_ORDERS = 20

Z_THRESHOLD = 3.0
IQR_K = 1.5


def _pick(rng: random.Random, weights: dict) -> str:
    """Випадковий ключ словника з урахуванням ваг."""
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def _days(year: int) -> list[date]:
    """Усі дні року по порядку."""
    start = date(year, 1, 1)
    return [start + timedelta(days=i) for i in range((date(year + 1, 1, 1) - start).days)]


def _orders_for_day(rng: random.Random, day: date, day_index: int, total_days: int) -> int:
    """Скільки замовлень цього дня: база × тренд × сезон × вихідні × Black Friday, з шумом."""
    trend = 1 + (TREND_END - 1) * day_index / (total_days - 1)
    expected = BASE_ORDERS_PER_DAY * trend * SEASONALITY[day.month]
    if day.weekday() >= 5:
        expected *= WEEKEND_FACTOR
    if BLACK_FRIDAY_WEEK[0] <= day <= BLACK_FRIDAY_WEEK[1]:
        expected *= BLACK_FRIDAY_FACTOR
    return max(0, round(rng.gauss(expected, expected**0.5)))


def _order(rng: random.Random, day: date, number: int) -> dict:
    """Одне замовлення з випадковою категорією, регіоном, каналом і ціною."""
    category = rng.choices(list(CATEGORIES), weights=[c[0] for c in CATEGORIES.values()])[0]
    _, low, high, max_qty = CATEGORIES[category]
    unit_price = round(rng.uniform(low, high), -1)  # ціни округлені до 10 грн
    quantity = rng.randint(1, max_qty)
    return {
        "order_id": f"ORD-{YEAR}-{number:05d}",
        "date": day.isoformat(),
        "region": _pick(rng, REGIONS),
        "category": category,
        "channel": _pick(rng, CHANNELS),
        "customer": f"C-{rng.randint(1, 1500):04d}",
        "quantity": quantity,
        "unit_price": unit_price,
        "revenue": round(unit_price * quantity, 2),
    }


def generate(seed: int = SEED) -> list[dict]:
    """Усі рядки таблиці sales, разом із зашитими помилками даних."""
    rng = random.Random(seed)
    days = _days(YEAR)
    rows: list[dict] = []
    number = 0
    for index, day in enumerate(days):
        for _ in range(_orders_for_day(rng, day, index, len(days))):
            number += 1
            rows.append(_order(rng, day, number))

    # помилка ціни: кілька ноутбуків 21 березня — з зайвим нулем у ціні
    typo = [r for r in rows if r["date"] == PRICE_TYPO_DAY.isoformat() and r["category"] == "ноутбуки"]
    if len(typo) < PRICE_TYPO_ORDERS:
        raise SystemExit(f"{PRICE_TYPO_DAY}: лише {len(typo)} замовлень ноутбуків, потрібно {PRICE_TYPO_ORDERS}")
    for row in typo[:PRICE_TYPO_ORDERS]:
        row["unit_price"] *= 10
        row["revenue"] = round(row["unit_price"] * row["quantity"], 2)

    # дублі: пакет 14 червня завантажено ще двічі — ті самі order_id, ті самі значення
    batch = [r for r in rows if r["date"] == DUPLICATE_DAY.isoformat()]
    rows.extend(dict(r) for _ in range(DUPLICATE_COPIES) for r in batch)

    # тестові замовлення: розкидані по року, ціна 1 грн
    for i in range(TEST_ORDERS):
        day = rng.choice(days)
        rows.append(
            {
                "order_id": f"TEST-{i + 1:03d}",
                "date": day.isoformat(),
                "region": _pick(rng, REGIONS),
                "category": rng.choice(list(CATEGORIES)),
                "channel": "online",
                "customer": "TEST",
                "quantity": 1,
                "unit_price": 1.0,
                "revenue": 1.0,
            }
        )

    rows.sort(key=lambda r: (r["date"], r["order_id"]))
    return rows


# ============================== Обчислення фактів ==============================


def _monthly_revenue(rows: list[dict]) -> dict[str, float]:
    """Виручка по місяцях: {"2025-01": сума, ...}."""
    months: dict[str, float] = {f"{YEAR}-{m:02d}": 0.0 for m in range(1, 13)}
    for r in rows:
        months[r["date"][:7]] += r["revenue"]
    return {m: round(v, 2) for m, v in months.items()}


def _daily_revenue(rows: list[dict]) -> dict[str, float]:
    """Виручка по днях року; дні без замовлень — нуль."""
    days = {d.isoformat(): 0.0 for d in _days(YEAR)}
    for r in rows:
        days[r["date"]] += r["revenue"]
    return {d: round(v, 2) for d, v in days.items()}


def _growth(monthly: dict[str, float]) -> dict[str, float]:
    """Зростання місяць до місяця у відсотках, з лютого."""
    months = list(monthly)
    return {months[i]: round((monthly[months[i]] / monthly[months[i - 1]] - 1) * 100, 2) for i in range(1, len(months))}


def _zscore_outliers(series: dict[str, float]) -> list[str]:
    """Ключі, де |z| > Z_THRESHOLD."""
    values = list(series.values())
    mean, std = statistics.fmean(values), statistics.pstdev(values)
    return [k for k, v in series.items() if abs(v - mean) / std > Z_THRESHOLD]


def _iqr_outliers(series: dict[str, float]) -> list[str]:
    """Ключі поза [Q1 − k·IQR, Q3 + k·IQR]."""
    q1, _, q3 = statistics.quantiles(series.values(), n=4)
    low, high = q1 - IQR_K * (q3 - q1), q3 + IQR_K * (q3 - q1)
    return [k for k, v in series.items() if v < low or v > high]


def _linear_forecast(values: list[float], periods_ahead: int) -> list[float]:
    """Лінійна регресія методом найменших квадратів на x = 0..n−1 і прогноз на наступні періоди."""
    n = len(values)
    xs = range(n)
    x_mean, y_mean = (n - 1) / 2, statistics.fmean(values)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values, strict=True)) / sum(
        (x - x_mean) ** 2 for x in xs
    )
    intercept = y_mean - slope * x_mean
    return [round(intercept + slope * (n + i), 2) for i in range(periods_ahead)]


def _is_price_typo(row: dict) -> bool:
    """Ціна вища за максимум своєї категорії — можлива лише як помилка введення."""
    return row["unit_price"] > CATEGORIES[row["category"]][2]


def _clean(rows: list[dict]) -> list[dict]:
    """Дані такими, якими вони були б без помилок: без тестових замовлень і дублів, з виправленими цінами."""
    seen: set[str] = set()
    clean = []
    for row in rows:
        if row["customer"] == "TEST" or row["order_id"] in seen:
            continue
        seen.add(row["order_id"])
        if _is_price_typo(row):
            row = row | {"unit_price": row["unit_price"] / 10, "revenue": round(row["revenue"] / 10, 2)}
        clean.append(row)
    return clean


def facts(rows: list[dict]) -> dict:
    """Правильні відповіді, обчислені з рядків: для тестів і тест-кейсів агента."""
    clean = _clean(rows)
    typo_ids = sorted({r["order_id"] for r in rows if _is_price_typo(r)})

    raw_monthly = _monthly_revenue(rows)
    clean_monthly = _monthly_revenue(clean)
    raw_growth = _growth(raw_monthly)
    clean_growth = _growth(clean_monthly)
    raw_daily = _daily_revenue(rows)

    duplicates = len(rows) - len({r["order_id"] for r in rows})
    return {
        "rows": len(rows),
        "columns": COLUMNS,
        "date_range": [rows[0]["date"], rows[-1]["date"]],
        "total_revenue_raw": round(sum(r["revenue"] for r in rows), 2),
        "monthly_revenue_raw": raw_monthly,
        "monthly_revenue_clean": clean_monthly,
        "mom_growth_pct_raw": raw_growth,
        "mom_growth_pct_clean": clean_growth,
        "max_growth_month_raw": max(raw_growth, key=raw_growth.get),
        "max_growth_month_clean": max(clean_growth, key=clean_growth.get),
        "daily_outliers_zscore": _zscore_outliers(raw_daily),
        "daily_outliers_iqr": _iqr_outliers(raw_daily),
        "forecast_q1_2026_clean": dict(
            zip(["2026-01", "2026-02", "2026-03"], _linear_forecast(list(clean_monthly.values()), 3), strict=True)
        ),
        "data_errors": {
            "duplicate_day": DUPLICATE_DAY.isoformat(),
            "duplicate_rows": duplicates,
            "price_typo_day": PRICE_TYPO_DAY.isoformat(),
            "price_typo_order_ids": typo_ids,
            "test_orders": sum(r["customer"] == "TEST" for r in rows),
        },
        "real_events": {"black_friday_week": [d.isoformat() for d in BLACK_FRIDAY_WEEK]},
    }


def _check(f: dict) -> None:
    """Задумане мусить підтвердитися в даних, інакше вони не годяться для перевірки агента."""
    problems = []
    if f["max_growth_month_raw"] != "2025-11" or f["max_growth_month_clean"] != "2025-11":
        problems.append(
            f"найбільше зростання не в листопаді: {f['max_growth_month_raw']}/{f['max_growth_month_clean']}"
        )
    for day, name in [(DUPLICATE_DAY, "дублі"), (PRICE_TYPO_DAY, "помилка ціни")]:
        if day.isoformat() not in f["daily_outliers_zscore"]:
            problems.append(f"{name} {day} не видно як аномалію за z-score")
    if not any(
        BLACK_FRIDAY_WEEK[0].isoformat() <= d <= BLACK_FRIDAY_WEEK[1].isoformat() for d in f["daily_outliers_zscore"]
    ):
        problems.append("тиждень Black Friday не видно як аномалію за z-score")
    if len(f["data_errors"]["price_typo_order_ids"]) != PRICE_TYPO_ORDERS:
        problems.append(
            f"помилок ціни знайдено {len(f['data_errors']['price_typo_order_ids'])}, а не {PRICE_TYPO_ORDERS}"
        )
    if problems:
        raise SystemExit("Дані не відповідають задуму:\n- " + "\n- ".join(problems))


def main() -> None:
    rows = generate()
    f = facts(rows)
    _check(f)
    DATA_DIR.mkdir(exist_ok=True)
    with open(SALES_PATH, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    FACTS_PATH.write_text(json.dumps(f, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{SALES_PATH.name}: {f['rows']} рядків; {FACTS_PATH.name}: факти записано")


if __name__ == "__main__":
    main()
