from pathlib import Path
import pandas as pd
import numpy as np

def load_clean_data(file_path: str | Path) -> pd.DataFrame:

    # Load a CSV file into a pandas DataFrame
    csv_path = Path(file_path)
    df = pd.read_csv(csv_path)

    # Filter out unnecessary rows
    df = df[
        (df["Standard Type"] == "IC50") &
        (df["Standard Units"].isin(["nM", "/uM"])) &
        (df["Standard Relation"].isin(["'='", "'<'", "'>'"]))
    ].copy()

    # Convert all measurements to nanometers
    df.loc[df["Standard Units"] == "/uM", "Standard Value"] = df["Standard Value"] * 1000
    df.loc[df["Standard Units"] == "/uM", "Standard Units"] = "nM"  

    # Convert IC50 values to numeric and drop NAs
    df["Standard Value"] = pd.to_numeric(df["Standard Value"], errors='coerce')
    df = df.dropna(subset=["Standard Value", "Smiles"])

    # Create Activity Class column: Active if IC50 <= 1000 nM, else Inactive
    df["Activity Class"] = df["Standard Value"].apply(lambda x: "Active" if x <= 1000 else "Inactive")

    # Create pIC50 column
    df["pIC50"] = 9 - np.log10(df["Standard Value"])

    return df

