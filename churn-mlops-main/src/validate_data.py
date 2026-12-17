
import pandas as pd
import pandera as pa
from pandera import Column, DataFrameSchema, Check

schema = DataFrameSchema(
    {
        "age": Column(int, Check.in_range(18, 100)),
        "gender": Column(str, Check.isin(["M", "F", "Other"])),
        "tenure": Column(int, Check.in_range(0, 72)),
        "monthly_charges": Column(float, Check.gt(0)),
        "churn": Column(int, Check.isin([0, 1])),
    },
    strict=True,
)

def validate(path: str = "data/raw.csv") -> pd.DataFrame:
    df = pd.read_csv(path)

    schema.validate(df, lazy=True)

    print(
        f"Validation OK : {len(df)} lignes, "
        f"{len(df.columns)} colonnes"
    )

    with open("data/validated.flag", "w") as f:
        f.write("validated")

    return df

if __name__ == "__main__":
    validate()