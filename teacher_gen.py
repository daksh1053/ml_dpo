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
out_file = "teacher_gen.csv"

# Create an LLM
llm = LLM(
    model="Qwen/Qwen3-30B-A3B-Instruct-2507",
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


test_df = pd.read_csv("gsm8k_train.csv")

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
generated = []

for i,output in enumerate(outputs):
    generated_text = output.outputs[0].text
    # with open(out_file, "a") as f:
    #     f.write(json.dumps({"prompt": prompt, "generated_text": generated_text}) + "\n")

    answer = generated_text.split("####")[-1].strip().replace(",","")
    digits_list = []
    for char in answer:
        if char in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]:
            digits_list.append(char)
        elif char == ".":
            break

    if len(digits_list) == 0 or len(digits_list) > 10:
        combined_digits_str = "0"
    else:
        combined_digits_str = "".join(digits_list)

    # print(combined_digits_str)

    txt = generated_text.split("####")
    txt[-1] = f"#### {combined_digits_str}"
    generated_text = "".join(txt)

    try:
        combined_integer = int(combined_digits_str)
    except:
        print(f"[{i}/{len(outputs)}] {combined_digits_str}")
        combined_digits_str = 0
    answers.append(combined_integer)
    generated.append(generated_text)
    

teacher_correct = []

correct_count = 0
# for correct, answer in zip(test_answers[100:200], answers):
for correct, answer in zip(test_answers, answers):
    if correct == answer:
        correct_count += 1
    teacher_correct.append(correct == answer)

# print(f"Accuracy: {correct_count / len(test_answers[100:200])}")
print(f"Accuracy: {correct_count / len(test_answers)}")

# test_df = test_df.iloc[100:200, :]

test_df["teacher_correct"] = teacher_correct
test_df["generated"] = generated
test_df["generated_answer"] = answers
test_df.to_csv(out_file, index=False)


# with open(out_file, "a") as f:
#     f.write(json.dumps({"accuracy": correct_count / len(test_answers)}) + "\n")