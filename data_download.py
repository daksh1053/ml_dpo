from datasets import load_dataset
import pandas as pd

# Load a dataset, for example, the 'imdb' dataset
# This will return a DatasetDict if multiple splits exist
dataset_dict = load_dataset("openai/gsm8k", "main")

df_train = dataset_dict["train"].to_pandas()
df_test = dataset_dict["test"].to_pandas()


def process(row):
    return int(row["answer"].split("####")[-1].strip().replace(",",""))

df_train["correct"] = df_train.apply(process, axis=1)
df_train["used"] = 0
df_test["correct"] = df_test.apply(process, axis=1)
df_test["used"] = 0

print(df_train.head())

df_train.to_csv("gsm8k_train.csv", index=False)
df_test.to_csv("gsm8k_test.csv", index=False)