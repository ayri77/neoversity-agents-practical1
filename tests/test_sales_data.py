"""Контракт даних продажів: файли в data/ збігаються з тим, що дає генератор, а зашиті факти на місці.

Якщо хтось змінить генератор і забуде перегенерувати файли (або навпаки — поправить CSV руками),
тести агента почнуть перевіряти не ті відповіді. Ці тести ловлять розбіжність одразу.
"""

import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("generate_sales", ROOT / "scripts" / "generate_sales.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


@pytest.fixture(scope="module")
def rows():
    return gen.generate()


@pytest.fixture(scope="module")
def csv_rows():
    with open(gen.SALES_PATH, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_generator_is_deterministic(rows):
    assert gen.generate() == rows


def test_csv_matches_generator(rows, csv_rows):
    # CSV зберігає все рядками: порівнюємо в тому самому вигляді
    assert csv_rows == [{k: str(v) for k, v in r.items()} for r in rows]


def test_facts_file_matches_generator(rows):
    assert json.loads(gen.FACTS_PATH.read_text(encoding="utf-8")) == gen.facts(rows)


def test_csv_columns(csv_rows):
    assert list(csv_rows[0]) == gen.COLUMNS


def test_november_is_max_growth(rows):
    f = gen.facts(rows)
    assert f["max_growth_month_raw"] == f["max_growth_month_clean"] == "2025-11"


def test_data_errors_are_anomalies(rows):
    outliers = gen.facts(rows)["daily_outliers_zscore"]
    assert "2025-06-14" in outliers  # дублі
    assert "2025-03-21" in outliers  # помилка ціни
    assert "2025-11-28" in outliers  # Black Friday — реальна подія, теж аномалія за z-score


def test_duplicates_only_on_duplicate_day(rows):
    seen, duplicate_dates = set(), set()
    for r in rows:
        if r["order_id"] in seen:
            duplicate_dates.add(r["date"])
        seen.add(r["order_id"])
    assert duplicate_dates == {"2025-06-14"}


def test_test_orders(rows):
    test = [r for r in rows if r["customer"] == "TEST"]
    assert len(test) == gen.TEST_ORDERS
    assert all(r["order_id"].startswith("TEST-") and r["revenue"] == 1.0 for r in test)


def test_clean_data_has_no_errors(rows):
    clean = gen._clean(rows)
    assert len({r["order_id"] for r in clean}) == len(clean)
    assert not any(r["customer"] == "TEST" for r in clean)
    assert not any(gen._is_price_typo(r) for r in clean)


def test_forecast_on_straight_line():
    # на ідеальній прямій прогноз — її продовження
    assert gen._linear_forecast([10, 20, 30, 40], 2) == [50, 60]
