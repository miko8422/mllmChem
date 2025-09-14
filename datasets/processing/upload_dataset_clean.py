import argparse
import json
import os
from typing import Sequence

from datasets import Dataset, DatasetDict, Features, Image, Sequence as Seq, Value
from huggingface_hub import login

# ---------------------------------------------------------------------------
# Helper utils
# ---------------------------------------------------------------------------

def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in {"yes", "true", "t", "y", "1"}:
        return True
    if v.lower() in {"no", "false", "f", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _normalise(p: str) -> str:
    """Ensure forward-slash separators (HF datasets accept both)."""
    return p.replace("\\", "/")


# ---------------------------------------------------------------------------
# Core routine
# ---------------------------------------------------------------------------

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Update signature to accept test_image_root
def make_dataset_dict(
    *,
    train_json: str,
    train_images_root: str,
    test_dir: str,
    test_image_root: str,
) -> DatasetDict:
    """Create a DatasetDict with one *train* split and N *test_* splits."""

    train_data = load_json(train_json)

    features = Features(
        {
            "messages": [
                {
                    "role": Value("string"),
                    "content": Value("string"),
                }
            ],
            "images": Seq(feature=Image(decode=True), length=-1),
        }
    )

    def add_train_prefix(item):
        return {
            "messages": item["messages"],
            "images": [f"{train_images_root}/{img}" for img in item["images"]],
        }

    train_dataset = Dataset.from_generator(lambda: (add_train_prefix(i) for i in train_data), features=features)
    ddict = {"train": train_dataset}

    # Test splits
    if os.path.isdir(test_dir):
        for fname in sorted(os.listdir(test_dir)):
            if not fname.endswith(".json"):
                continue
            test_json = os.path.join(test_dir, fname)
            test_data = load_json(test_json)
            split_name = f"test_{os.path.splitext(fname)[0]}"

            def add_test_prefix(item):
                return {
                    "messages": item["messages"],
                    "images": [f"{test_image_root}/{img}" for img in item["images"]],
                }

            test_dataset = Dataset.from_generator(lambda: (add_test_prefix(i) for i in test_data), features=features)
            ddict[split_name] = test_dataset
    return DatasetDict(ddict)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Upload generated datasets to Hugging Face Hub with flexible parameters.",
    )

    parser.add_argument("--train_file", required=True, type=str, help="Dataset *prefix* (folder & JSON name)")
    parser.add_argument("--train_dir", default="./datasets/trainingset/trainingset", type=str, help="Base directory where training JSONs are stored")
    parser.add_argument("--image_path", default="./datasets/trainingset/images", type=str, help="Base directory where training images are stored (should NOT include the task folder)")
    parser.add_argument("--test_dir", default="./datasets/testset/testset", type=str, help="Directory containing test JSON files")
    parser.add_argument("--test_image_path", default="./datasets/testset", type=str, help="Base directory where test images are stored")

    parser.add_argument("--hf_token", required=True, type=str, help="Hugging Face access token")
    parser.add_argument("--repo_name", required=True, type=str, help="Repository name, e.g. 'username/repo' ")
    parser.add_argument("--private", default=True, type=_str2bool, help="Create repository as private (default: True)")

    args = parser.parse_args()

    # Normalise bases
    train_dir = _normalise(args.train_dir)
    image_root = _normalise(args.image_path)
    test_dir = _normalise(args.test_dir)
    test_image_root = _normalise(args.test_image_path)

    train_json_path = _normalise(os.path.join(train_dir, args.train_file, f"{args.train_file}.json"))

    if not os.path.exists(train_json_path):
        raise FileNotFoundError(f"Training JSON not found: {train_json_path}")

    # Login
    login(token=args.hf_token)

    # Build dataset dict
    dataset_dict = make_dataset_dict(
        train_json=train_json_path,
        train_images_root=image_root,  # base path only; img names already include subfolder
        test_dir=test_dir,
        test_image_root=test_image_root,
    )

    # Summary
    print("\nDataset summary:")
    for split, ds in dataset_dict.items():
        print(f"{split}: {len(ds)} samples")

    # Push
    print(f"\nUploading to {args.repo_name} (private={args.private}) …")
    dataset_dict.push_to_hub(args.repo_name, private=args.private)
    print("✔ Upload complete.")


if __name__ == "__main__":
    main() 