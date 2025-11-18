# 

import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"
from vllm import LLM
import json
import time
import pandas as pd


max_tokens = 2048
temperature = 0.2
top_p = 0.95
top_k = 40
out_file = "test_res_3.csv"

# Create an LLM
llm = LLM(
    model="./saved_models/qwen3-4b-dpo-ckpt-3",
    tensor_parallel_size=2,  # Use both GPUs
    gpu_memory_utilization=0.90,  # Adjust if needed (0.85-0.95 range)
)


# Create sampling params object
sampling_params = llm.get_default_sampling_params()
if max_tokens is not None:
    sampling_params.max_tokens = max_tokens
if temperature is not None:
    sampling_params.temperature = temperature
if top_p is not None:
    sampling_params.top_p = top_p
if top_k is not None:
    sampling_params.top_k = top_k


prompts = []


test_df = pd.read_csv("gsm8k_test.csv")

test_prompts = test_df["question"].tolist()
test_answers = test_df["correct"].tolist()

template = """GIve step by step reasoning to solve the question. Write the final answer after ####.

Question: {question}
"""

for prompt, answer in zip(test_prompts, test_answers):
    prompts.append([{"role": "user", "content": template.format(question=prompt)}])


time_start = time.time()

# outputs = llm.chat(prompts[100:200], sampling_params, use_tqdm=True)
outputs = llm.chat(prompts, sampling_params, use_tqdm=True)

time_end = time.time()
print(f"Time taken: {time_end - time_start} seconds")

answers = []

for output in outputs:
    generated_text = output.outputs[0].text
    # with open(out_file, "a") as f:
    #     f.write(json.dumps({"prompt": prompt, "generated_text": generated_text}) + "\n")

    answer = generated_text.split("####")[-1].strip().replace(",","")
    digits_list = [char for char in answer if char.isdigit()]

    if len(digits_list) == 0 or len(digits_list) > 10:
        combined_digits_str = "0"
    else:
        combined_digits_str = "".join(digits_list)

    # print(combined_digits_str)

    combined_integer = int(combined_digits_str)
    answers.append(combined_integer)

# df = pd.DataFrame({"correct": test_answers[100:200], "answer": answers})
df = pd.DataFrame({"correct": test_answers, "answer": answers})
df.to_csv(out_file, index=False)

correct_count = 0
# for correct, answer in zip(test_answers[100:200], answers):
for correct, answer in zip(test_answers, answers):    
    if correct == answer:
        correct_count += 1

# print(f"Accuracy: {correct_count / len(test_answers[100:200])}")
print(f"Accuracy: {correct_count / len(test_answers)}")

with open(out_file, "a") as f:
    f.write(json.dumps({"accuracy": correct_count / len(test_answers)}) + "\n")