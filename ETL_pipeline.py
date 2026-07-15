#   AIRFLOW CALLING FUNCTIONS
import os
import kagglehub
from sqlalchemy import create_engine

def extract():
    csv_dir = os.path.abspath(path)
    csv_file = os.path.join(csv_dir, os.listdir(csv_dir)[0])

    df = pd.read_csv(csv_file)

    print("Data Extracted Successfully")
    print("Shape:", df.shape)

    return df


def transform(df):
    print("\nMissing Values")
    print(df.isnull().sum())

    print("\nClass Distribution")
    print(df["Class"].value_counts())

    df.drop_duplicates(inplace=True)

    numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns

    for col in numerical_columns:
        df[col] = df[col].fillna(df[col].mean())

    categorical_columns = df.select_dtypes(include=["object", "category"]).columns

    for col in categorical_columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    print("\nTransformation Completed")
    print("Shape After Cleaning:", df.shape)

    return df


def load(df):
    df.to_sql(
        name="credit_card_transactions",
        con=engine,
        if_exists="replace",
        index=False
    )

    print("Data Loaded Successfully into MySQL")


def main():
    df = extract()
    df = transform(df)
    load(df)


if __name__ == "__main__":
    main()