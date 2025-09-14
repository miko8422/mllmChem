# MLLMCHEM

This is a repo to host dataset building project for mllmChem. It includes four major parts:
1. Dataset Build
2. Dataset Upload
3. Server Inference
4. Result Evaluate

# Env Setup

Project is open-box to use, you can just simply run

```
git clone https://github.com/miko8422/MMChem
pip install -e .
```
Highly suggest you create a virtual env for environment building.
```
conda create -n mllmChem python=3.10
```

As FRP setting, we don't give instruction here, server is personal server, please refer to conf/frpc.ini to setup your own server bridge for inferencing. When host server is changed, utils/get_prediction.py need to change correlated Address.

For VLLM inference, kindly refer to https://docs.vllm.ai/en/latest/getting_started/quickstart.html#prerequisites for vllm install and once environment is configured, run correlated vllm code in predict/host/vllm or predict/host/llm for inference. As service side, refer to predict/README.md

# Build-Dataset

This repository includes `utils/build_dataset_clean.py`, a cleaned-up, parameterised replacement for the original `utils/build_dataset.py`.  It produces image-prompt pairs for a variety of molecule–chemistry tasks (OCSR, FRP …​) while letting you control **all** key generation settings from the command line.


---
## 1. Basic Usage

```
python utils/build_dataset_clean.py \
    --mol_size 640 \
    --bond_line_width 3.0 \
    --padding 0.05 \
    --additional_info True \
    --seq_info True \
    --task_name OCSR10_MDG10_FRP10_RT10_RP10_PP10 \
    --image_path ./datasets/trainingset/images \
    --train_dir ./datasets/trainingset/trainingset \
    --num_lines 10000
```

The script will:
* Append a timestamp to the given prefix (e.g. `OCSR10_MDG10_…​_PP10_<YYYYMMDDHHMMSS>`).
* Create two directories:
  * `<image_path>/<task_name_full>/` – rendered images.
  * `<train_dir>/<task_name_full>/` – a single JSON file `{task_name_full}.json` containing prompts/answers.

---
## 2. Parameter Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--mol_size` | `640` | Image size in pixels (square). `(mol_size, mol_size)` passed to RDKit drawer.
| `--bond_line_width` | `3.0` | Thickness of bond lines.
| `--padding` | `0.05` | Relative whitespace around a molecule.
| `--additional_info` | `True` | Whether `img_gen` embeds extra metadata in prompts.
| `--seq_info` | `True` | Forwarded to `img_gen` to include sequential-rendering information.
| `--task_name` | `OCSR10_MDG10_FRP10_RT10_RP10_PP10` | **Prefix** for dataset name; timestamp appended automatically.
| `--image_path` | `./datasets/trainingset/images` | Base directory for images (script appends the task name).
| `--train_dir` | `./datasets/trainingset/trainingset` | Base directory for JSON prompt files (task name appended).
| `--tasks` | *(all six tasks)* | Comma-separated list of tasks to generate; skip any by omitting them.
| `--num_lines` | `10000` | Maximum samples per task (see below for per-task overrides).

### Per-task `--num_lines` overrides
*Pass a single integer* → applies to **all** tasks.

```
--num_lines 5000       # 5 000 samples for every task
```

*Pass comma-separated `TASK=INT` pairs* → sets individual limits; unspecified tasks fall back to the default (`10000`).

```
--num_lines OCSR=8000,retrosynthesis=2000,property_prediction=100
```

Task identifiers correspond exactly to the names accepted in `--tasks`.

---
## 3. Examples

### 3.1 OCSR only, smaller sample
```
python utils/build_dataset_clean.py \
    --tasks OCSR \
    --num_lines 2000 \
    --task_name OCSR_experiment
```

### 3.2 Custom rendering style & per-task limits
```
python utils/build_dataset_clean.py \
    --mol_size 512 \
    --bond_line_width 2.0 \
    --padding 0.02 \
    --tasks OCSR,forward_reaction_prediction,retrosynthesis \
    --num_lines OCSR=10000,forward_reaction_prediction=5000,retrosynthesis=3000 \
    --task_name mySuite
```

---
## 4. Output Structure

```
<image_path>/<task_name_full>/
    1.png
    2.png
    …

<train_dir>/<task_name_full>/
    <task_name_full>.json   # combined prompt/answer list
```

Each JSON entry contains similar structure like this:

```jsonc
  {
    "messages": [
      {
        "role": "user",
        "content": "<prompt>"
      },
      {
        "role": "assistant",
        "content": "<target-output>"
      }
    ],
    "images": [
      "<task-name>/1.png"
    ]
  },
```

*<task-name> was actually included time-stamp, based on what you actually get in the final dataset generation*


# Dataset Upload

After generating a dataset you can push it (including train + test splits and image references) to the Hugging Face Hub using `datasets/processing/upload_dataset_clean.py`.

## Basic example
```bash
python datasets/processing/upload_dataset_clean.py \
    --train_file OCSR10_MDG10_FRP10_RT10_RP10_PP10_20250709015503 \
    --train_dir ./datasets/trainingset/trainingset \
    --image_path ./datasets/trainingset/images \
    --test_dir ./datasets/testset/testset \
    --hf_token <YOUR_HF_TOKEN> \
    --repo_name Neroism8422/OCSR10_MDG10_FRP10_RT10_RP10_PP10_20250709015503 \
    --private True
```

## Flag description
| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--train_file` | yes | — | Prefix for both the training folder and JSON file produced by `build_dataset_clean.py`.
| `--train_dir` | no | `./datasets/trainingset/trainingset` | Base directory containing the training sub-folder.
| `--image_path` | no | `./datasets/trainingset/images` | Base directory where training images are stored (should NOT include the task sub-folder).
| `--test_image_path` | no | `./datasets/testset` | Base directory where test images are stored.
| `--test_dir` | no | `./datasets/testset/testset` | Folder with one JSON per test split (each becomes `test_<name>`).
| `--hf_token` | yes | — | Personal access token for the Hub (`huggingface_hub.login`).
| `--repo_name` | yes | — | Destination repo name, e.g. `username/my_dataset`.
| `--private` | no | `True` | Whether to create / push to a private repo.

The script will:
1. Verify paths & log in with the supplied token.
2. Build a `DatasetDict` (train + each test file).
3. Prepend correct root paths to every image reference.
4. Upload the dataset to the specified repository.

## LLamaFactory Setting
That’s it—once the upload finishes your dataset is ready for sharing or fine-tuning on the Hub. And that is our way of calling the dataset on our LlamaFactory Tuning Process, directly modify the dataset_info.json on LlamaFactory project to add the dataset for calling.

Here is an example:
```
  "OCSR10_MDG10_FRP10_RT10_RP10_PP10_cx0-200_202505240001": {
    "hf_hub_url": "Neroism8422/OCSR10_MDG10_FRP10_RT10_RP10_PP10_cx0-200_202505240001",
    "formatting": "sharegpt",
    "columns": {
      "messages": "messages",
      "images": "images"
    },
    "tags": {
      "role_tag": "role",
      "content_tag": "content",
      "user_tag": "user",
      "assistant_tag": "assistant"
    }
  },
```

Remember, if your server don't have access to huggingface, please refer to hf-mirror.com.

Here is a short example to use hf-mirror, if your dataset upload doesn't work, you can also try this solution.
```
# Open enviroment config
vim ~/.bashrc

# Add this line to ~/.bashrc, enable hf-mirror
export HF_ENDPOINT=https://hf-mirror.com

# Apply Changes
source ~/.bashrc
```
Another easy way to use hf-mirror was by directly add HF_ENDPOINT
```
HF_ENDPOINT=https://hf-mirror.com python your_script.py
```

# Server Inference

## Service

For Server Inference, make sure you've installed vllm or configured huggingface transformers lib(if you don't want to use vllm. VLLM has 5%-10% of inference speed boost in our case.)

How to configure vllm env can refer to https://docs.vllm.ai/en/latest/getting_started/quickstart.html#prerequisites

As transformers lib, you can simply install all necessarily lib by
```
pip install datasets evaluate rouge_score transformers tqdm sacrebleu sacremoses sentencepiece accelerate
```

After env is set up, change correlated vllm or transformer version of code, change model_name or repo_name to your uploaded tuned model.

Like for predict.py on predict/host/mllm, change ```line 45``` ```"Neroism8422/OCSR0_MDG0_FRP0_RT0_RP0_PP60_202505212032"``` to your model.

## Local

There will be an easier way of calling prediction api build on previous step, but once your service side is set up, you don't need to worry about which model is, you can just simply change the ``` task_name``` based on your needs and run ```python get_prediction.py``` is ok.

# Result Evaluate

As this part, there is no easy hands on config so far, as well as the Server Inference code. For Result Evaluate, please change code in dataset/analysis/evaluate.py

Change line 637 ```prediction_folder = "claude-3-haiku-20240307"``` to your prediction_folder name in predictions can generate evaluation results.

There will be an update on this one later.
