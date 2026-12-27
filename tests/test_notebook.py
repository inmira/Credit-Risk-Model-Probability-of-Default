"""Тесты для ноутбука Untitled8.ipynb.

Код берётся прямо из ячеек ноутбука и выполняется на небольших
искусственных данных, поэтому интернет и Google Drive не нужны.

Запуск из папки проекта:  python -m pytest tests -v
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # графики не открываются в отдельных окнах

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

NOTEBOOK = Path(__file__).resolve().parents[1] / "Untitled8.ipynb"


# --------------------------------------------------------------------------
# Чтение и запуск ячеек ноутбука
# --------------------------------------------------------------------------
def code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def run_cell(marker, namespace):
    """Выполнить единственную ячейку, которая начинается с marker."""
    found = [src for src in code_cells() if src.lstrip().startswith(marker)]
    assert len(found) == 1, f"Ожидалась одна ячейка {marker!r}, найдено {len(found)}"
    exec(found[0], namespace)


# --------------------------------------------------------------------------
# Искусственные данные в том же формате, что и исходные CSV
# --------------------------------------------------------------------------
# Числа, записанные в CSV текстом с запятой: "402,11"
COMMA_COLS = [
    "applicationprice", "avgbetweenapplications", "avgbetweenapprovedapplications",
    "avgextensions", "avgloanterm", "income_charge", "onavgdpd",
    "sum_positive_accounts", "amounttotal", "amounttotalopen",
    "swo_ind_active_loans_amount", "swo_ind_active_loans_open_amount", "chap_coef",
    "swo_ind_loans_amount_p0_1", "swo_ind_loans_amount_p0_3",
    "swo_ind_loans_amount_p0_7", "swo_ind_loans_amount_p0_30",
    "swo_ind_loans_amount_p0_90", "swo_ind_loans_amount_p0_210",
    "swo_ind_loans_amount_p0_360", "swo_ind_loans_amount_p0_plus",
    "avg_prepaid_days", "avg_dpd", "amount", "averagepaiddebt", "sumpaiddebt",
]
COUNT_COLS = [
    "swo_ind_overdue_loans_number", "swo_ind_same_ip_different_pesel_count",
    "swo_ind_same_ip_different_pesel_count_unique", "days_after_knownsince_pbd",
    "max_dpd", "daysafterregistration", "chap_countrejectedapplications",
    "min_prepaid_days", "max_prepaid_days", "days_after_last_positive_accounts",
    "num_positive_accounts", "days_after_first_positive_accounts",
    "swo_ind_active_loans_number", "creditstatusmax", "count",
    "num_paid_loans_with_dpd", "num_paid_loans_on_time", "num_prepaid_loans",
    "num_paid_loans_with_dpd_to_all", "swo_ind_closed_paid_loans_lenders_number",
    "swo_ind_loans_number", "oinformationcount", "informationcount",
    "debtorscount", "creditorscount", "averagepaymenttimeindays",
    "providerscount", "paidobligationscount",
]
# Столбцы, в которых в исходных данных нет пропусков
COMPLETE_COLS = [
    "applicationprice", "avgbetweenapplications", "avgbetweenapprovedapplications",
    "avgextensions", "avgloanterm", "income_charge", "onavgdpd",
] + [col for col in COMMA_COLS if col.startswith("swo_ind_loans_amount")]

ZERO_FILLED = ["num_positive_accounts", "sum_positive_accounts", "amounttotalopen"]
MEDIAN_FILLED = ["max_dpd", "avg_dpd", "avg_prepaid_days", "sumpaiddebt"]
FLAGGED = ["policyrule_partialdecision", "swo_ind_overdue_loans_number",
           "max_dpd", "avg_dpd"]


def make_raw(n, seed, scale, with_target):
    rng = np.random.default_rng(seed)

    def with_gaps(values, share=0.2):
        return pd.Series(values, dtype=object).mask(rng.random(n) < share)

    data = {
        "application_id": rng.permutation(np.arange(1000, 1000 + n)),
        "loan_date_created": pd.Series(
            pd.Timestamp("2020-10-01") + pd.to_timedelta(rng.integers(0, 150, n), "D")
        ).dt.strftime("%d.%m.%Y"),
        "applicationamount": rng.integers(100, 5000, n),
    }
    for col in COMMA_COLS:
        text = [f"{v:.2f}".replace(".", ",") for v in rng.uniform(0, 100 * scale, n)]
        data[col] = text if col in COMPLETE_COLS else with_gaps(text)
    for col in COUNT_COLS:
        data[col] = with_gaps(rng.integers(0, 20 * scale, n)).astype(float)

    sizes = ["S", "M", "L", "XL", "UNKNOWN"]
    colors = ["GREEN", "GREEN", "GREEN", "YELLOW", "RED"]
    data["citysize"] = rng.choice(["S", "M", "L", "XL", "XXL"], n)
    data["companiesinhouse"] = rng.choice(sizes, n)
    data["householdsize"] = rng.choice(["S", "M", "L", "UNKNOWN"], n)
    data["housesize"] = rng.choice(sizes, n)
    data["decision"] = with_gaps(rng.choice(colors, n), 0.05)
    data["score_partialdecision"] = rng.choice(colors, n)
    data["policyrule_partialdecision"] = with_gaps(rng.choice(colors, n), 0.9)
    data["gender"] = rng.choice(["MALE", "FEMALE"], n)
    data["housetype"] = rng.choice(["REGULAR", "PRIVATE_ONLY", "UNKNOWN"], n)
    data["identificationtype"] = rng.choice(["IDENTITY_IN_CITY", "NOT_IDENTIFIED"], n)
    data["legalform"] = with_gaps(rng.choice(["PERSON", "UNKNOWN"], n), 0.1)
    data["value"] = with_gaps(rng.choice(["ADULT", "ADULT", "UNKNOWN"], n), 0.05)

    if with_target:
        # Чем больше сумма заявки, тем выше риск: модели есть чему учиться
        risk = np.where(data["applicationamount"] > 3500, 0.75, 0.08)
        data["TARGET"] = (rng.random(n) < risk).astype(int)
    return pd.DataFrame(data)


@pytest.fixture(scope="module")
def raw():
    # scale различается, чтобы медианы train и test были разными
    return {
        "train": make_raw(1000, seed=1, scale=1, with_target=True),
        "test": make_raw(300, seed=2, scale=3, with_target=False),
    }


@pytest.fixture(scope="module")
def prepared(raw):
    """Все ячейки подготовки данных, кроме загрузки файлов и графиков."""
    ns = {"train": raw["train"].copy(), "testdf": raw["test"].copy()}
    for src in code_cells():
        if "read_csv" not in src and "plt." not in src:
            exec(src, ns)
        if src.lstrip().startswith("selected_features"):
            return ns
    pytest.fail("В ноутбуке не найдена ячейка selected_features")


@pytest.fixture(scope="module")
def trained(prepared):
    ns = dict(prepared)
    run_cell("import lightgbm as lgb\nfrom sklearn.model_selection", ns)
    run_cell("import lightgbm as lgb\n\nlgb_model", ns)
    run_cell("from sklearn.calibration import CalibratedClassifierCV", ns)
    run_cell("final_model = ", ns)
    run_cell("test_pd = final_model", ns)
    run_cell('submission = pd.DataFrame({\n    "application_id"', ns)
    return ns


@pytest.fixture(scope="module")
def ks():
    ns = {"pd": pd, "np": np}
    exec("import matplotlib.pyplot as plt", ns)
    run_cell("def ks_statistic", ns)
    run_cell("def plot_ks", ns)
    return ns


def to_number(series):
    return pd.to_numeric(series.astype(str).str.replace(",", "."), errors="coerce")


FRAMES = [("train", "train"), ("testdf", "test")]


# --------------------------------------------------------------------------
# Подготовка данных
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name, raw_name", FRAMES)
def test_rows_are_not_lost_or_reordered(prepared, raw, name, raw_name):
    assert (prepared[name]["application_id"].tolist()
            == raw[raw_name]["application_id"].tolist())


@pytest.mark.parametrize("name", ["train", "testdf"])
def test_no_missing_values_left(prepared, name):
    missing = prepared[name].isna().sum()
    assert missing[missing > 0].to_dict() == {}


@pytest.mark.parametrize("name, raw_name", FRAMES)
def test_decimal_comma_is_converted(prepared, raw, name, raw_name):
    expected = [float(v.replace(",", ".")) for v in raw[raw_name]["income_charge"]]
    assert prepared[name]["income_charge"].tolist() == pytest.approx(expected)


@pytest.mark.parametrize("name, raw_name", FRAMES)
def test_day_and_month_are_not_swapped(prepared, raw, name, raw_name):
    parts = raw[raw_name]["loan_date_created"].str.split(".", expand=True).astype(int)
    assert prepared[name]["loan_month"].tolist() == parts[1].tolist()
    assert prepared[name]["loan_year"].tolist() == parts[2].tolist()


@pytest.mark.parametrize("name, raw_name", FRAMES)
def test_decision_encoding(prepared, raw, name, raw_name):
    # Пропуск заменяется самым частым значением train, здесь это GREEN
    codes = {"GREEN": 0, "YELLOW": 1, "RED": 2}
    expected = raw[raw_name]["decision"].fillna("GREEN").map(codes)
    assert prepared[name]["decision"].tolist() == expected.tolist()


@pytest.mark.parametrize("name, raw_name", FRAMES)
@pytest.mark.parametrize("col", FLAGGED)
def test_missing_flags(prepared, raw, name, raw_name, col):
    expected = raw[raw_name][col].isna().astype(int)
    assert prepared[name][col + "_missing"].tolist() == expected.tolist()


@pytest.mark.parametrize("name, raw_name", FRAMES)
@pytest.mark.parametrize("col", ZERO_FILLED)
def test_missing_activity_becomes_zero(prepared, raw, name, raw_name, col):
    gaps = raw[raw_name][col].isna()
    assert gaps.any()
    assert (prepared[name].loc[gaps, col] == 0).all()


@pytest.mark.parametrize("name, raw_name", FRAMES)
@pytest.mark.parametrize("col", MEDIAN_FILLED)
def test_gaps_are_filled_with_train_median(prepared, raw, name, raw_name, col):
    """Медиана берётся только из train, иначе это утечка данных."""
    train_median = to_number(raw["train"][col]).median()
    assert train_median != to_number(raw["test"][col]).median()

    gaps = raw[raw_name][col].isna()
    assert gaps.any()
    assert prepared[name].loc[gaps, col].tolist() == pytest.approx(
        [train_median] * gaps.sum()
    )


# --------------------------------------------------------------------------
# Признаки
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["train", "testdf"])
def test_log_features(prepared, name):
    df = prepared[name]
    for col in prepared["skewed_cols"]:
        np.testing.assert_allclose(np.expm1(df[col + "_log"]), df[col], atol=1e-8)


@pytest.mark.parametrize("name", ["train", "testdf"])
def test_selected_features_are_ready_for_model(prepared, name):
    features = prepared["selected_features"]
    assert len(features) == len(set(features))
    assert np.isfinite(prepared[name][features].to_numpy(dtype=float)).all()


def test_target_and_id_are_not_features(prepared):
    assert not {"TARGET", "application_id"} & set(prepared["selected_features"])


# --------------------------------------------------------------------------
# Модель и итоговый файл
# --------------------------------------------------------------------------
def test_split_is_stratified_without_overlap(trained):
    train_idx, val_idx = trained["X_train"].index, trained["X_val"].index
    assert len(val_idx) == 200
    assert len(train_idx) == 800
    assert set(train_idx).isdisjoint(val_idx)
    assert trained["y_train"].mean() == pytest.approx(trained["y_val"].mean(), abs=0.01)


def test_cross_validation_keeps_validation_set(trained):
    """Кросс-валидация не должна подменять X_val и y_val: по ним считается KS."""
    ns = dict(trained)
    run_cell("from sklearn.model_selection import StratifiedKFold", ns)
    assert len(ns["auc_scores"]) == 5
    assert ns["y_val"] is trained["y_val"]
    assert ns["X_val"] is trained["X_val"]


def test_model_finds_signal(trained):
    # 0.5 — случайное угадывание. Это не качество на настоящих данных (там ≈ 0.81)
    assert roc_auc_score(trained["y_val"], trained["pred_lgb"]) > 0.65


def test_submission_file(trained, raw, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # файл сохраняется во временную папку
    run_cell("submission.to_csv", trained)
    result = pd.read_csv(tmp_path / "pd_predictions.csv")

    assert list(result.columns) == ["application_id", "PD"]
    assert result["application_id"].tolist() == raw["test"]["application_id"].tolist()
    assert result["PD"].between(0, 1).all()
    assert result["PD"].nunique() > 1


# --------------------------------------------------------------------------
# Метрика KS
# --------------------------------------------------------------------------
@pytest.mark.parametrize("y, score, expected", [
    ([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 1.0),  # классы полностью разделены
    ([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4], 0.5),  # посчитано вручную
    ([1, 0, 1, 0], [0.4, 0.1, 0.2, 0.3], 0.5),  # то же, но строки перемешаны
])
def test_ks_known_values(ks, y, score, expected):
    assert ks["ks_statistic"](y, score) == pytest.approx(expected)


def test_ks_matches_scipy_and_plot(ks):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    score = rng.random(500) + 0.3 * y
    expected = ks_2samp(score[y == 1], score[y == 0]).statistic

    assert ks["ks_statistic"](y, score) == pytest.approx(expected)
    assert ks["plot_ks"](y, score) == pytest.approx(expected)


@pytest.mark.parametrize("function", ["ks_statistic", "plot_ks"])
@pytest.mark.parametrize("y, score, expected", [
    # Одинаковый прогноз для всех ничего не разделяет, KS должен быть 0
    ([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5], 0.0),
    # Совпадает только часть прогнозов, посчитано вручную
    ([0, 1, 0, 1], [0.1, 0.5, 0.5, 0.9], 0.5),
    ([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9], 0.5),
])
def test_ks_with_equal_scores(ks, function, y, score, expected):
    assert ks[function](y, score) == pytest.approx(expected)
