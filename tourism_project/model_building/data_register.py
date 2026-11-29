import os
import pandas as pd

def main():
    data_path = "tourism_project/data/tourism.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset missing at {data_path}")
    df = pd.read_csv(data_path)
    print("Dataset successfully registered.")
    print(f"Shape: {df.shape}")

if __name__ == "__main__":
    main()
