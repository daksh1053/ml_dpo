import pandas as pd
import os
import json
from datasets import Dataset
from huggingface_hub import HfApi

os.environ["HF_TOKEN"] = ""

df_teacher = pd.read_csv("teacher_gen.csv")
df_student = pd.read_csv("student_gen.csv")

question = df_teacher["question"].tolist()
t_prompts = df_teacher["generated"].tolist()
s_prompts = df_student["generated"].tolist()

data = []

for q, t, s in zip(question, t_prompts, s_prompts):
    data.append(
    {
        "messages": [
            {
                "role": "user",
                "content": q
            }
        ],
        "chosen": {
            "role": "assistant",
            "content": t
        },
        "rejected": {
            "role": "assistant",
            "content": s
        }
    }
    )

hf_dataset = Dataset.from_list(data)
hf_dataset.push_to_hub("Daksh1/dpo", token=os.environ["HF_TOKEN"])

# Save as JSONL file

