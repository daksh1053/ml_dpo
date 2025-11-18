import os
import glob
import shutil
from pathlib import Path
from huggingface_hub import HfApi, create_repo

# Set your HF token
os.environ["HF_TOKEN"] = ""

def find_all_checkpoints(output_dir="./outputs/qwen3-4b-base-grpo"):
    """Find all checkpoints in the output directory"""
    checkpoint_dirs = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    
    if not checkpoint_dirs:
        raise ValueError(f"No checkpoints found in {output_dir}")
    
    # Sort by checkpoint number
    checkpoint_dirs.sort(key=lambda x: int(x.split("-")[-1]))
    
    print(f"Found {len(checkpoint_dirs)} checkpoints:")
    for ckpt in checkpoint_dirs:
        print(f"  - {ckpt}")
    
    return checkpoint_dirs

def extract_model_only(checkpoint_path, save_dir):
    """Copy only model weights and tokenizer files (no optimizer states)"""
    
    print(f"\nProcessing {checkpoint_path}...")
    print(f"  Saving to: {save_dir}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    try:
        # Files to copy (model weights + tokenizer + configs)
        files_to_copy = [
            # Model weights (safetensors only)
            "model*.safetensors",
            "model.safetensors.index.json",
            
            # Tokenizer files
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.json",
            "merges.txt",
            "added_tokens.json",
            
            # Config files
            "config.json",
            "generation_config.json",
            "chat_template.jinja",
        ]
        
        # Copy files matching patterns
        copied_files = []
        total_size = 0
        
        for pattern in files_to_copy:
            if "*" in pattern:
                # Handle wildcards
                matching_files = glob.glob(os.path.join(checkpoint_path, pattern))
                for src_file in matching_files:
                    dst_file = os.path.join(save_dir, os.path.basename(src_file))
                    shutil.copy2(src_file, dst_file)
                    file_size = os.path.getsize(dst_file)
                    total_size += file_size
                    copied_files.append(os.path.basename(src_file))
                    print(f"  Copied {os.path.basename(src_file)} ({file_size / (1024**3):.2f} GB)")
            else:
                # Single file
                src_file = os.path.join(checkpoint_path, pattern)
                if os.path.exists(src_file):
                    dst_file = os.path.join(save_dir, pattern)
                    shutil.copy2(src_file, dst_file)
                    file_size = os.path.getsize(dst_file)
                    total_size += file_size
                    copied_files.append(pattern)
                    size_mb = file_size / (1024**2)
                    if size_mb > 1:
                        print(f"  Copied {pattern} ({size_mb:.1f} MB)")
        
        # Verify no .bin or optimizer files were copied
        unwanted_patterns = ["*.bin", "optimizer.pt", "scheduler.pt", "rng_state*.pth", 
                           "trainer_state.json", "training_args.bin"]
        for pattern in unwanted_patterns:
            unwanted_files = glob.glob(os.path.join(save_dir, pattern))
            for unwanted_file in unwanted_files:
                os.remove(unwanted_file)
                print(f"  Removed {os.path.basename(unwanted_file)}")
        
        print(f"\n  ✓ Model saved to {save_dir}")
        print(f"  ✓ Total size: {total_size / (1024**3):.2f} GB")
        print(f"  ✓ Files copied: {len(copied_files)}")
        
        return save_dir
        
    except Exception as e:
        print(f"  ✗ Error extracting model: {e}")
        raise

def create_model_card(checkpoint_num, total_checkpoints, base_model="Qwen/Qwen3-4B-Base"):
    """Create a model card for each checkpoint"""
    model_card = f"""---
base_model: {base_model}
tags:
- dpo
- fine-tuned
- qwen3
- checkpoint-{checkpoint_num}
- vllm
library_name: transformers
---

# Qwen3-4B DPO Fine-tuned - Checkpoint {checkpoint_num}/{total_checkpoints}

This model is checkpoint {checkpoint_num} of {total_checkpoints} from DPO (Direct Preference Optimization) fine-tuning of {base_model}.

**Format**: Safetensors only (~8 GB) - optimized for vLLM inference.

## Training Details

- **Base Model**: {base_model}
- **Training Method**: DPO
- **Checkpoint**: {checkpoint_num}/{total_checkpoints}
- **Sequence Length**: 2048
- **Learning Rate**: 5e-6
- **Batch Size**: 1 (micro) × 16 (gradient accumulation)
- **Format**: Safetensors (no optimizer states)

## Usage with Transformers
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    "Daksh1/qwen3-4b-dpo-ckpt-{checkpoint_num}",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(
    "Daksh1/qwen3-4b-dpo-ckpt-{checkpoint_num}",
    trust_remote_code=True
)

# Generate
messages = [
    {{"role": "user", "content": "Your question here"}}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Usage with vLLM (Recommended)
```python
from vllm import LLM, SamplingParams

# Initialize vLLM
llm = LLM(
    model="Daksh1/qwen3-4b-dpo-ckpt-{checkpoint_num}",
    trust_remote_code=True,
    dtype="bfloat16",
    max_model_len=2048
)

# Create sampling parameters
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=512
)

# Generate
prompts = ["Your question here"]
outputs = llm.generate(prompts, sampling_params)

for output in outputs:
    print(output.outputs[0].text)
```

## Usage with vLLM (Local Path)
```python
from vllm import LLM, SamplingParams

# Use local path
llm = LLM(
    model="./saved_models/qwen3-4b-dpo-ckpt-{checkpoint_num}",
    trust_remote_code=True,
    dtype="bfloat16",
    max_model_len=2048
)
```

## Model Size

- **Safetensors**: ~8 GB (inference-ready)
- **No optimizer states** - 75% smaller than training checkpoints

## Related Checkpoints

- Checkpoint 1: `Daksh1/qwen3-4b-dpo-ckpt-1`
- Checkpoint 2: `Daksh1/qwen3-4b-dpo-ckpt-2`
- Checkpoint 3: `Daksh1/qwen3-4b-dpo-ckpt-3`
- Checkpoint 4: `Daksh1/qwen3-4b-dpo-ckpt-4`
"""
    
    return model_card

def upload_model_to_hf(model_dir, repo_name, checkpoint_num, total_checkpoints, private=False):
    """Upload the model to Hugging Face Hub"""
    
    api = HfApi(token=os.environ["HF_TOKEN"])
    
    # Create model card
    model_card = create_model_card(checkpoint_num, total_checkpoints)
    with open(os.path.join(model_dir, "README.md"), "w") as f:
        f.write(model_card)
    
    # Create repository if it doesn't exist
    try:
        create_repo(
            repo_id=repo_name,
            token=os.environ["HF_TOKEN"],
            private=private,
            exist_ok=True
        )
        print(f"  Repository {repo_name} is ready")
    except Exception as e:
        print(f"  Repository might already exist: {e}")
    
    # Upload the model
    print(f"  Uploading to {repo_name}...")
    api.upload_folder(
        folder_path=model_dir,
        repo_id=repo_name,
        token=os.environ["HF_TOKEN"],
        commit_message=f"Upload checkpoint {checkpoint_num} (safetensors only, ~8GB)"
    )
    
    print(f"  ✓ Uploaded to https://huggingface.co/{repo_name}")

if __name__ == "__main__":
    # Configuration
    OUTPUT_DIR = "./outputs/qwen3-4b-base-grpo"
    SAVE_BASE_DIR = "./saved_models"  # Permanent directory for local inference
    BASE_REPO_NAME = "Daksh1/qwen3-4b-dpo-ckpt"  # Will append -1, -2, -3, -4
    PRIVATE = False  # Set to True if you want private repos
    UPLOAD_TO_HF = True  # Set to False if you only want to save locally
    
    try:
        # Find all checkpoints
        checkpoints = find_all_checkpoints(OUTPUT_DIR)
        total_checkpoints = len(checkpoints)
        
        print(f"\n{'='*60}")
        print(f"Processing {total_checkpoints} checkpoints")
        print(f"Method: Direct file copy (no model loading)")
        print(f"Saving to: {SAVE_BASE_DIR}")
        print(f"Upload to HF: {UPLOAD_TO_HF}")
        print(f"{'='*60}\n")
        
        # Create base save directory
        os.makedirs(SAVE_BASE_DIR, exist_ok=True)
        
        # Process each checkpoint
        for i, checkpoint_path in enumerate(checkpoints, 1):
            print(f"\n[{i}/{total_checkpoints}] Processing checkpoint {i}...")
            
            # Permanent save directory
            save_dir = os.path.join(SAVE_BASE_DIR, f"qwen3-4b-dpo-ckpt-{i}")
            repo_name = f"{BASE_REPO_NAME}-{i}"
            
            try:
                # Extract model only (direct file copy - much faster!)
                model_dir = extract_model_only(checkpoint_path, save_dir)
                
                # Upload to HuggingFace (optional)
                if UPLOAD_TO_HF:
                    upload_model_to_hf(
                        model_dir=model_dir,
                        repo_name=repo_name,
                        checkpoint_num=i,
                        total_checkpoints=total_checkpoints,
                        private=PRIVATE
                    )
                
                print(f"  ✓ Checkpoint {i} completed!\n")
                
            except Exception as e:
                print(f"  ✗ Error processing checkpoint {i}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\n{'='*60}")
        print("✓ All checkpoints processed successfully!")
        print(f"{'='*60}\n")
        
        print("Local models saved at:")
        for i in range(1, total_checkpoints + 1):
            local_path = os.path.join(SAVE_BASE_DIR, f"qwen3-4b-dpo-ckpt-{i}")
            if os.path.exists(local_path):
                size = sum(
                    os.path.getsize(os.path.join(local_path, f)) 
                    for f in os.listdir(local_path) 
                    if os.path.isfile(os.path.join(local_path, f))
                )
                print(f"  - {local_path} ({size / (1024**3):.2f} GB)")
        
        if UPLOAD_TO_HF:
            print("\nHugging Face repos:")
            for i in range(1, total_checkpoints + 1):
                print(f"  - https://huggingface.co/{BASE_REPO_NAME}-{i}")
        
        print("\n" + "="*60)
        print("Quick vLLM Test:")
        print("="*60)
        print(f"""
from vllm import LLM, SamplingParams

llm = LLM(
    model="{os.path.join(SAVE_BASE_DIR, 'qwen3-4b-dpo-ckpt-4')}",
    trust_remote_code=True,
    dtype="bfloat16"
)

sampling_params = SamplingParams(temperature=0.7, max_tokens=512)
outputs = llm.generate(["What is AI?"], sampling_params)
print(outputs[0].outputs[0].text)
""")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()