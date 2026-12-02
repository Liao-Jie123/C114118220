# -*- coding: utf-8 -*-
"""
信用資料清洗腳本
輸入：credit-dirty.csv
輸出：credit-clean.csv、credit-quarantine.csv、transformation_summary.json

執行：
python clean_credit_data.py
"""

import random
import json
from pathlib import Path

import numpy as np
import pandas as pd

# 固定隨機種子，確保重跑結果一致
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

INPUT_FILE = Path("credit-dirty.csv")
OUTPUT_FILE = Path("credit-clean.csv")
QUARANTINE_FILE = Path("credit-quarantine.csv")
SUMMARY_FILE = Path("transformation_summary.json")

REQUIRED_COLUMNS = [
    "ID", "AGE", "MARITAL_STATUS", "PAY_0",
    "BILL_AMT1", "default", "signup_at",
    "LEAK_FUTURE_DEFAULT"
]

MISSING_TOKENS = {"", "null", "n/a", "na", "unknown", "??"}


def is_missing_token(series):
    """依 QA 指定的缺值標記判斷缺值。"""
    text = series.astype("string").str.strip()
    return text.isna() | text.str.lower().isin(MISSING_TOKENS)


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"找不到 {INPUT_FILE}。請將原始資料放在本程式同一個資料夾。"
        )

    # 全部先以字串讀取，避免 pandas 自動改寫原始值
    raw = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=False)
    rows_in = len(raw)

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_columns:
        raise ValueError(f"原始資料缺少必要欄位：{missing_columns}")

    raw["_source_row"] = np.arange(2, rows_in + 2)

    # 1. 完全相同的原始資料只保留一筆；重複列放入隔離檔
    original_columns = REQUIRED_COLUMNS
    duplicate_mask = raw.duplicated(subset=original_columns, keep="first")
    duplicate_rows = raw.loc[duplicate_mask].copy()
    duplicate_rows["quarantine_reason"] = "exact_duplicate_export"

    work = raw.loc[~duplicate_mask].copy()

    # 2. 缺少 ID 的真實申請紀錄隔離，不自行編號
    blank_id_mask = is_missing_token(work["ID"])
    blank_id_rows = work.loc[blank_id_mask].copy()
    blank_id_rows["quarantine_reason"] = "blank_application_id"

    quarantine = pd.concat(
        [duplicate_rows, blank_id_rows], ignore_index=True
    )
    quarantine = quarantine.rename(columns={"_source_row": "source_row"})

    clean = work.loc[~blank_id_mask].copy()
    clean = clean.drop(columns=["_source_row"])

    rows_out = len(clean)
    if rows_in != rows_out + len(quarantine):
        raise AssertionError("資料筆數無法對帳，請檢查重複列與隔離列。")

    # 3. AGE：保留原始值、缺失旗標與原因；以有效年齡中位數補值

    # 3. AGE：保留原始值、缺失旗標與原因；以有效年齡中位數補值
    clean["AGE_original"] = clean["AGE"]
    age_raw = clean["AGE"].astype("string").str.strip()
    age_num = pd.to_numeric(age_raw, errors="coerce")

    age_reason = pd.Series("none", index=clean.index, dtype="string")
    age_reason.loc[age_raw.eq("-1")] = "legacy_default"
    age_reason.loc[age_raw.str.lower().eq("unknown")] = "illegible"
    age_reason.loc[age_raw.eq("")] = "blank"

    # 小於18歲或大於100歲，都視為不符合年齡規格
    invalid_age = (
        age_num.notna()
        & ~age_num.between(18, 100)
        & age_raw.ne("-1")
    )
    age_reason.loc[invalid_age] = "out_of_range"

    other_invalid = (
        age_num.isna()
        & ~age_raw.isin(["-1", "unknown", ""])
    )
    age_reason.loc[other_invalid] = "invalid_numeric"

    # 所有需要處理的年齡都標記為缺失
    age_missing = age_reason.ne("none")

    # 關鍵修正：先把不符合規格的年齡轉成真正的 NaN
    age_clean = age_num.mask(age_missing)

    # 只使用18至100歲的有效年齡計算中位數
    valid_ages = age_clean.dropna()
    if valid_ages.empty:
        raise ValueError("AGE 沒有可用的有效年齡，無法計算中位數。")

    age_median = float(valid_ages.median())

    clean["AGE_missing"] = age_missing.astype(int)
    clean["AGE_missing_reason"] = age_reason

    # 使用有效年齡中位數補齊缺失與不符合規格的年齡
    clean["AGE"] = (
        age_clean.fillna(age_median)
        .round()
        .astype("Int64")
    )


    # 4. MARITAL_STATUS：允許值只保留 single/married/divorced。
    # ?? 與 NULL 代表拒答，法律上不可用於信用決策，因此正式欄位設為缺值；
    # 原始內容保留在 MARITAL_STATUS_original 以供追溯。
    clean["MARITAL_STATUS_original"] = clean["MARITAL_STATUS"]
    marital = clean["MARITAL_STATUS"].astype("string").str.strip().str.lower()
    allowed_marital = {"single", "married", "divorced"}
    marital_reason = pd.Series("none", index=clean.index, dtype="string")
    refused_mask = marital.isin(["??", "null", ""])
    marital_reason.loc[refused_mask] = "refused"
    invalid_marital = ~marital.isin(allowed_marital) & ~refused_mask
    marital_reason.loc[invalid_marital] = "invalid_category"

    clean["MARITAL_STATUS_missing_reason"] = marital_reason
    clean["MARITAL_STATUS"] = marital.where(
        marital.isin(allowed_marital), pd.NA
    )

    # 5. PAY_0：轉成數值；late 無法得知逾期月數，不臆測，設為缺值
    clean["PAY_0_original"] = clean["PAY_0"]
    pay_raw = clean["PAY_0"].astype("string").str.strip()
    pay_num = pd.to_numeric(pay_raw, errors="coerce")
    pay_reason = pd.Series("none", index=clean.index, dtype="string")
    pay_reason.loc[pay_raw.eq("")] = "blank"
    pay_reason.loc[pay_raw.str.lower().eq("late")] = "legacy_overdue_unknown_month"
    other_pay_invalid = pay_num.isna() & ~pay_raw.str.lower().isin(["", "late"])
    pay_reason.loc[other_pay_invalid] = "invalid_non_numeric"
    clean["PAY_0_missing_reason"] = pay_reason
    clean["PAY_0"] = pay_num.astype("Int64")

    # 6. BILL_AMT1：空白=未出帳；n/a=同步失敗；不以 0 補值
    clean["BILL_AMT1_original"] = clean["BILL_AMT1"]
    bill_raw = clean["BILL_AMT1"].astype("string").str.strip()
    bill_num = pd.to_numeric(bill_raw, errors="coerce")
    bill_reason = pd.Series("none", index=clean.index, dtype="string")
    bill_reason.loc[bill_raw.eq("")] = "not_issued"
    bill_reason.loc[bill_raw.str.lower().isin(["n/a", "na", "null"])] = "sync_failed"
    invalid_bill = bill_num.isna() & bill_reason.eq("none")
    bill_reason.loc[invalid_bill] = "invalid_numeric"
    clean["BILL_AMT1_missing_reason"] = bill_reason
    clean["BILL_AMT1"] = bill_num

    # 7. signup_at：統一轉成 UTC ISO-8601；舊格式日期視為台北時間
    clean["signup_at_original"] = clean["signup_at"]
    signup_raw = clean["signup_at"].astype("string").str.strip()
    signup_parsed = pd.Series(pd.NaT, index=clean.index, dtype="datetime64[ns, UTC]")

    branch_mask = signup_raw.str.match(
        r"^\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}\+08:00$", na=False
    )
    if branch_mask.any():
        branch_dt = pd.to_datetime(
            signup_raw.loc[branch_mask],
            format="%Y/%m/%d %H:%M%z",
            errors="coerce",
            utc=True
        )
        signup_parsed.loc[branch_mask] = branch_dt

    legacy_mask = signup_raw.str.match(r"^\d{2}/\d{2}/\d{4}$", na=False)
    if legacy_mask.any():
        legacy_dt = pd.to_datetime(
            signup_raw.loc[legacy_mask],
            format="%m/%d/%Y",
            errors="coerce"
        ).dt.tz_localize("Asia/Taipei").dt.tz_convert("UTC")
        signup_parsed.loc[legacy_mask] = legacy_dt

    iso_mask = signup_raw.str.contains("T", na=False) & ~branch_mask
    if iso_mask.any():
        iso_dt = pd.to_datetime(
            signup_raw.loc[iso_mask], errors="coerce", utc=True
        )
        signup_parsed.loc[iso_mask] = iso_dt

    signup_reason = pd.Series("none", index=clean.index, dtype="string")
    signup_reason.loc[signup_parsed.isna()] = "invalid_corrupted"
    clean["signup_at_missing_reason"] = signup_reason
    clean["signup_at"] = signup_parsed.map(
        lambda x: x.isoformat().replace("+00:00", "Z") if pd.notna(x) else ""
    )

    # 8. default：目標欄位，保留原始 0/1，不補值、不改動
    default_raw = clean["default"].astype("string").str.strip()
    if not default_raw.isin(["0", "1"]).all():
        raise ValueError("default 出現非 0/1 或缺值；依業務規則不得自行補值。")
    clean["default"] = default_raw.astype("int64")

    # 9. 移除未來資訊欄位，避免資料洩漏
    clean = clean.drop(columns=["LEAK_FUTURE_DEFAULT"])

    # 10. QA 指定缺漏率：只看 ID、PAY_0、default。
    # 任一指定欄位出現空白、NULL、n/a、na、unknown、?? 即算該列缺值。
    qa_columns = ["ID", "PAY_0", "default"]
    row_missing = pd.Series(False, index=clean.index)
    for col in qa_columns:
        row_missing |= is_missing_token(clean[col])
    qa_missing_rows = int(row_missing.sum())
    qa_missing_rate = qa_missing_rows / rows_out if rows_out else 0.0

    # 基本品質檢查
    if clean["ID"].duplicated().any():
        raise AssertionError("清洗後 ID 仍有重複值。")
    if clean["ID"].map(lambda x: str(x).strip()).eq("").any():
        raise AssertionError("清洗後仍有空白 ID。")
    if clean["PAY_0"].notna().any() and not pd.api.types.is_numeric_dtype(clean["PAY_0"]):
        raise AssertionError("PAY_0 未成功轉成數值型別。")
    if not clean["default"].isin([0, 1]).all():
        raise AssertionError("default 出現非 0/1 值。")
    if "LEAK_FUTURE_DEFAULT" in clean.columns:
        raise AssertionError("未來資訊欄位未移除。")

    clean.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    quarantine.to_csv(QUARANTINE_FILE, index=False, encoding="utf-8-sig")

    summary = {
        "random_seed": RANDOM_SEED,
        "rows_in": rows_in,
        "rows_out_clean": rows_out,
        "rows_quarantined": len(quarantine),
        "quarantine_reasons": {
            "exact_duplicate_export": int(len(duplicate_rows)),
            "blank_application_id": int(len(blank_id_rows))
        },
        "age_median_used": age_median,
        "marital_status_allowed_values": sorted(allowed_marital),
        "marital_status_missing_reasons": {
            str(k): int(v) for k, v in clean["MARITAL_STATUS_missing_reason"].value_counts().items()
        },
        "pay_0_missing_reasons": {
            str(k): int(v) for k, v in clean["PAY_0_missing_reason"].value_counts().items()
        },
        "qa_missing_rate": {
            "columns": qa_columns,
            "missing_rows": qa_missing_rows,
            "output_rows": rows_out,
            "rate": round(qa_missing_rate, 6),
            "pass": qa_missing_rate < 0.20,
            "missing_tokens": ["", "NULL", "n/a", "na", "unknown", "??"]
        },
        "removed_columns": ["LEAK_FUTURE_DEFAULT"]
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("========== 清洗完成 ==========")
    print(f"random seed：{RANDOM_SEED}")
    print(f"處理前總列數：{rows_in}")
    print(f"處理後總列數：{rows_out}")
    print(f"隔離總列數：{len(quarantine)}")
    print(f"完全重複資料：{len(duplicate_rows)}")
    print(f"缺少 ID 資料：{len(blank_id_rows)}")
    print(f"AGE 中位數：{age_median}")
    print(f"QA 缺值列數（ID/PAY_0/default）：{qa_missing_rows}")
    print(f"QA missing_rate：{qa_missing_rate:.2%}")
    print(f"QA 門檻是否通過（<20%）：{'是' if qa_missing_rate < 0.20 else '否'}")
    print(f"已輸出：{OUTPUT_FILE}、{QUARANTINE_FILE}、{SUMMARY_FILE}")


if __name__ == "__main__":
    main()
