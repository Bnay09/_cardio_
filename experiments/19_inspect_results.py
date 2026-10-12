from pathlib import Path
import pandas as pd

root = Path("outputs/results")
files = sorted(root.glob("*.csv"))

for path in files:
    try:
        df = pd.read_csv(path)
        print("\n" + "=" * 90)
        print(f"FILE: {path.name}")
        print(f"ROWS: {len(df)}")
        print("COLUMNS:", ", ".join(df.columns.astype(str)))

        if len(df):
            print("SAMPLE:")
            print(df.head(2).to_string(index=False, max_colwidth=35))
    except Exception as e:
        print(f"\nERROR reading {path.name}: {e}")
