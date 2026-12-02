
import pandas as pd
import json
from datetime import datetime, timezone, timedelta

# =============================================
# 1. 讀取原始資料
# =============================================

df = pd.read_csv(
    "credit-dirty.csv",
    dtype="string",
    keep_default_na=False
)

original_rows = len(df)
original_columns = df.columns.tolist()

print("原始資料筆數：", original_rows)


# =============================================
# 2. 移除完全重複的資料
# =============================================

df["_source_row"] = range(2, len(df) + 2)

duplicate_mask = df.duplicated(
    subset=original_columns,
    keep="first"
)

duplicate_data = df.loc[duplicate_mask].copy()
duplicate_data["quarantine_reason"] = "exact_duplicate_export"

df_work = df.loc[~duplicate_mask].copy()

print("完全重複資料：", len(duplicate_data))
print("移除重複後：", len(df_work))


# =============================================
# 3. 隔離缺少 ID 的資料
# =============================================

missing_id_mask = df_work["ID"].str.strip() == ""

missing_id_data = df_work.loc[missing_id_mask].copy()
missing_id_data["quarantine_reason"] = "blank_application_id"

df_clean = df_work.loc[~missing_id_mask].copy()

print("缺少 ID 的資料：", len(missing_id_data))
print("目前正式資料筆數：", len(df_clean))


# =============================================
# 4. 合併隔離資料
# =============================================

df_quarantine = pd.concat(
    [duplicate_data, missing_id_data],
    ignore_index=True
)

# 整理隔離資料欄位
df_quarantine = df_quarantine[
    ["_source_row"] + original_columns + ["quarantine_reason"]
]

df_quarantine = df_quarantine.rename(
    columns={"_source_row": "source_row"}
)

df_clean = df_clean.drop(columns=["_source_row"])


# =============================================
# 5. 移除資料洩漏欄位
# =============================================

if "LEAK_FUTURE_DEFAULT" in df_clean.columns:
    df_clean = df_clean.drop(
        columns=["LEAK_FUTURE_DEFAULT"]
    )

print("已移除 LEAK_FUTURE_DEFAULT")


# =============================================
# 6. AGE 年齡清洗
# =============================================

# 保留原始年齡
df_clean["AGE_original"] = df_clean["AGE"]

age_raw = df_clean["AGE"].str.strip()
age_numeric = pd.to_numeric(age_raw, errors="coerce")

# 判斷年齡缺失原因
age_reason = pd.Series(
    "none",
    index=df_clean.index,
    dtype="string"
)

age_reason.loc[age_raw == "-1"] = "legacy_default"
age_reason.loc[age_raw.str.lower() == "unknown"] = "illegible"
age_reason.loc[age_raw == ""] = "blank"

# 年齡必須介於 18 到 100 歲
invalid_age = (
    age_numeric.notna()
    & ~age_numeric.between(18, 100)
    & (age_raw != "-1")
)

age_reason.loc[invalid_age] = "out_of_range"

# 無法轉換成數字，且不是已知缺失代碼
invalid_text_age = (
    age_numeric.isna()
    & ~age_raw.isin(["-1", "unknown", ""])
)

age_reason.loc[invalid_text_age] = "invalid_numeric"

# 建立缺失旗標
df_clean["AGE_missing"] = (
    age_reason != "none"
).astype(int)

# 保留缺失原因
df_clean["AGE_missing_reason"] = age_reason

# 只有有效年齡可以參與中位數計算
valid_age = age_numeric.where(age_reason == "none")

age_median = valid_age.median()

if pd.isna(age_median):
    raise ValueError("AGE 沒有任何有效年齡，無法計算中位數")

# 使用有效年齡中位數填補
df_clean["AGE"] = valid_age.fillna(age_median).astype("Int64")

print("AGE 有效年齡中位數：", age_median)
print("AGE 缺失筆數：", int((age_reason != "none").sum()))


# =============================================
# 7. MARITAL_STATUS 婚姻狀態清洗
# =============================================

df_clean["MARITAL_STATUS_original"] = df_clean["MARITAL_STATUS"]

marital_raw = df_clean["MARITAL_STATUS"].str.strip().str.lower()

# ?? 與 NULL 都代表拒絕回答
marital_map = {
    "single": "single",
    "married": "married",
    "divorced": "divorced",
    "??": "refused",
    "null": "refused",
    "": "missing"
}

df_clean["MARITAL_STATUS"] = marital_raw.map(
    marital_map
).fillna("other")

# 此欄位依法不得作為授信決策特徵
# 保留資料供稽核，不代表允許模型使用


# =============================================
# 8. PAY_0 繳款紀錄清洗
# =============================================

df_clean["PAY_0_original"] = df_clean["PAY_0"]

# 保留原始代碼，不強行轉換 late
df_clean["PAY_0"] = df_clean["PAY_0"].str.strip()

# -2：當期無應繳款
# -1：全額繳清
# late：舊系統逾期標籤，沒有逾期月份資訊


# =============================================
# 9. BILL_AMT1 帳單金額清洗
# =============================================

df_clean["BILL_AMT1_original"] = df_clean["BILL_AMT1"]

bill_raw = df_clean["BILL_AMT1"].str.strip().str.lower()

bill_reason = pd.Series(
    "none",
    index=df_clean.index,
    dtype="string"
)

bill_reason.loc[bill_raw == ""] = "not_issued"
bill_reason.loc[bill_raw == "n/a"] = "sync_failed"

bill_numeric = pd.to_numeric(
    bill_raw,
    errors="coerce"
)

invalid_bill = (
    bill_numeric.isna()
    & ~bill_raw.isin(["", "n/a"])
)

bill_reason.loc[invalid_bill] = "invalid_numeric"

# 保留數值；缺失維持空值，不填成 0
df_clean["BILL_AMT1"] = bill_numeric

df_clean["BILL_AMT1_missing_reason"] = bill_reason


# =============================================
# 10. signup_at 日期時間清洗
# =============================================

df_clean["signup_at_original"] = df_clean["signup_at"]

def parse_signup(value):

    value = str(value).strip()

    if value == "":
        return "", "blank"

    try:
        # 分行申請：台北時間，包含 +08:00
        if "/" in value and "+" in value:
            dt = datetime.strptime(
                value,
                "%Y/%m/%d %H:%M%z"
            )

        # 舊系統：MM/DD/YYYY，台北時間
        elif "/" in value:
            dt = datetime.strptime(
                value,
                "%m/%d/%Y"
            )

            taipei_timezone = timezone(timedelta(hours=8))
            dt = dt.replace(tzinfo=taipei_timezone)

        # 網路申請：ISO-8601 UTC
        else:
            dt = pd.to_datetime(
                value,
                utc=True,
                errors="raise"
            ).to_pydatetime()

        # 全部轉換為 UTC
        dt = dt.astimezone(timezone.utc)

        return dt.isoformat().replace("+00:00", "Z"), "none"

    except (ValueError, TypeError):
        return "", "invalid_corrupted"


signup_results = df_clean["signup_at"].apply(parse_signup)

df_clean["signup_at"] = signup_results.apply(
    lambda result: result[0]
)

df_clean["signup_at_missing_reason"] = signup_results.apply(
    lambda result: result[1]
)


# =============================================
# 11. default 預測目標檢查
# =============================================

df_clean["default"] = pd.to_numeric(
    df_clean["default"],
    errors="coerce"
)

if df_clean["default"].isna().any():
    raise ValueError("default 存在無法辨識的數值")

if not df_clean["default"].isin([0, 1]).all():
    raise ValueError("default 必須只有 0 或 1")

df_clean["default"] = df_clean["default"].astype(int)


# =============================================
# 12. 資料品質檢查
# =============================================

required_columns = ["ID", "PAY_0", "default"]

for column in required_columns:
    if column not in df_clean.columns:
        raise ValueError(f"缺少必要欄位：{column}")

if df_clean["ID"].duplicated().any():
    raise ValueError("清洗後仍有重複 ID")

if df_clean["ID"].str.strip().eq("").any():
    raise ValueError("清洗後仍有空白 ID")

if "LEAK_FUTURE_DEFAULT" in df_clean.columns:
    raise ValueError("資料洩漏欄位尚未移除")

# 確認資料筆數可以對帳
assert (
    original_rows
    == len(df_clean) + len(df_quarantine)
)


# =============================================
# 13. 計算清洗後缺失率
# =============================================

missing_summary = {}

for column in df_clean.columns:

    missing_count = int(
        df_clean[column].isna().sum()
    )

    # 字串欄位的空字串也視為缺失
    if pd.api.types.is_string_dtype(df_clean[column]):
        missing_count += int(
            (df_clean[column].str.strip() == "").sum()
        )

    missing_summary[column] = {
        "missing_count": missing_count,
        "missing_rate": round(
            missing_count / len(df_clean),
            4
        )
    }


# =============================================
# 14. 輸出清洗後資料
# =============================================

df_clean.to_csv(
    "credit-clean.csv",
    index=False,
    encoding="utf-8-sig"
)

df_quarantine.to_csv(
    "credit-quarantine.csv",
    index=False,
    encoding="utf-8-sig"
)


# =============================================
# 15. 輸出清洗統計報告
# =============================================

summary = {
    "rows_in": original_rows,
    "rows_out_clean": len(df_clean),
    "rows_quarantined": len(df_quarantine),

    "quarantine_reasons": {
        "exact_duplicate_export": len(duplicate_data),
        "blank_application_id": len(missing_id_data)
    },

    "age_median_used": float(age_median),
    "age_missing_reasons": {
        str(key): int(value)
        for key, value in age_reason.value_counts().items()
    },

    "marital_status_distribution": {
        str(key): int(value)
        for key, value in df_clean["MARITAL_STATUS"].value_counts().items()
    },

    "bill_missing_reasons": {
        str(key): int(value)
        for key, value in bill_reason.value_counts().items()
    },

    "signup_missing_reasons": {
        str(key): int(value)
        for key, value in df_clean["signup_at_missing_reason"].value_counts().items()
    },

    "removed_columns": ["LEAK_FUTURE_DEFAULT"],

    "excluded_from_credit_model_features": [
        "ID",
        "MARITAL_STATUS",
        "default"
    ],

    "missing_rate_calculation": (
        "missing_count / rows_out_clean; "
        "includes null values and empty strings"
    ),

    "missing_summary": missing_summary
}

with open(
    "transformation_summary.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=4
    )


# =============================================
# 16. 顯示最終結果
# =============================================

print("\n========== 清洗完成 ==========")

print("原始資料：", original_rows)
print("完全重複資料：", len(duplicate_data))
print("缺少 ID 資料：", len(missing_id_data))
print("正式清洗資料：", len(df_clean))
print("隔離資料：", len(df_quarantine))

print("\n清洗後欄位：")
print(df_clean.columns.tolist())

print("\n前三筆清洗後資料：")
print(df_clean.head(3))

print("\n已輸出：")
print("1. credit-clean.csv")
print("2. credit-quarantine.csv")
print("3. transformation_summary.json")
