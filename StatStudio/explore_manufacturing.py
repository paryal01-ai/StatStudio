def _load_table():
    sdk_obj = globals().get("sdk")
    if sdk_obj is None:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

        import numpy as np
        import pandas as pd

        from statstudio import stats
        from statstudio.io.sample_data import load_sample

        return load_sample("Manufacturing"), np, pd, stats

    names = sdk_obj.datasets()
    if not names:
        raise RuntimeError("No data tables are open.")

    name = next((item for item in names if "manufact" in item.lower()), names[0])
    return sdk_obj.dataset(name), np, pd, stats


t, np, pd, stats = _load_table()
df = t.analysis_df().copy()


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


section(f"TABLE: {t.name}")
print(
    f"Raw rows: {len(t.data):,} | Analysis rows: {len(df):,} | "
    f"Plot rows: {len(t.plot_df()):,}"
)
print(f"Columns ({len(df.columns)}): {list(df.columns)}")
print("\nDtypes:")
print(df.dtypes.to_string())
print("\nFirst 8 rows:")
print(df.head(8).to_string(index=False))

section("DATA QUALITY")
missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("Missing values:")
print(missing.to_string() if len(missing) else "None")
print(f"Duplicate rows: {df.duplicated().sum():,}")

if "Date" in df.columns:
    dates = pd.to_datetime(df["Date"])
    print(f"Date range: {dates.min().date()} to {dates.max().date()}")

section("NUMERIC SUMMARY")
num_cols = list(df.select_dtypes(include=np.number).columns)
print(df[num_cols].describe().T.round(3).to_string())

section("CATEGORY COUNTS")
for col in ["Batch", "Machine", "Operator"]:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].value_counts(dropna=False).to_string())

section("DEFECT / QUALITY SUMMARY")
if "Defects" in df.columns:
    print(f"Total defects: {df['Defects'].sum():,.0f}")
    print(f"Average defects per run: {df['Defects'].mean():.3f}")
    print(f"Runs with any defect: {(df['Defects'] > 0).mean() * 100:.1f}%")

    for col in ["Machine", "Operator", "Batch"]:
        if col not in df.columns:
            continue
        summary = (
            df.groupby(col, dropna=False)
            .agg(
                Runs=("Defects", "size"),
                Defects=("Defects", "sum"),
                AvgDefects=("Defects", "mean"),
                PctRunsWithDefect=("Defects", lambda values: (values > 0).mean() * 100),
                AvgStrength=("Strength", "mean"),
            )
            .sort_values("AvgDefects", ascending=False)
        )
        print(f"\nBy {col}:")
        print(summary.round(2).to_string())

section("CORRELATIONS")
corr_cols = [
    col
    for col in ["Temperature", "Pressure", "Speed", "Strength", "Defects"]
    if col in df.columns
]
print(df[corr_cols].corr().round(3).to_string())

if {"Date", "Strength", "Defects"}.issubset(df.columns):
    monthly = (
        df.assign(Date=pd.to_datetime(df["Date"]))
        .set_index("Date")
        .resample("MS")
        .agg(
            Runs=("Strength", "size"),
            AvgStrength=("Strength", "mean"),
            Defects=("Defects", "sum"),
        )
    )
    section("MONTHLY TREND")
    print(monthly.round(2).to_string())

section("QUICK STRENGTH MODEL")
predictors = [col for col in ["Temperature", "Pressure", "Speed"] if col in df.columns]
if "Strength" in df.columns and predictors:
    model = stats.regression.linear_regression(df, "Strength", predictors)
    for table in model.tables:
        print(f"\n{table.title}:")
        print(table.frame.round(4).to_string(index=False))
else:
    print("Strength or its predictors are not present; model skipped.")
