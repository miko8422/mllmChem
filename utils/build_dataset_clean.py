import argparse
import datetime as _dt
import json
import os
import random
from typing import Dict, List, Tuple, Union

import selfies
from tqdm import tqdm  # noqa: F401 – kept for parity with original script

from utils.extract_instructions import extract_instructions
from utils.gen_images import (
    img_gen,
    normalize_smiles,
    selfies2smiles,
    smiles2selfies,
)
from utils.check_complexity import bertz

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _str2bool(v: str) -> bool:
    """Parse typical boolean CLI strings into bools."""
    if isinstance(v, bool):
        return v
    if v.lower() in {"yes", "true", "t", "y", "1"}:
        return True
    if v.lower() in {"no", "false", "f", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _parse_num_lines(arg: str, default: int) -> Dict[str, int]:
    """Parse num_lines argument.

    Supports either a single integer (uniform across tasks) or a comma-separated
    list like ``OCSR=5000,PP=200``. Missing tasks fall back to *default*.
    """
    if arg is None:
        return {}

    if arg.isdigit():
        return {"__all__": int(arg)}

    result: Dict[str, int] = {}
    for part in arg.split(","):
        if not part:
            continue
        if "=" not in part:
            raise argparse.ArgumentTypeError(
                "Each num_lines override must be TASK=INT (got %s)" % part
            )
        k, v = part.split("=", 1)
        if not v.isdigit():
            raise argparse.ArgumentTypeError(
                f"num_lines for task {k} must be an integer (got {v})"
            )
        result[k.strip()] = int(v)
    return result


def get_last_image_id(img_dir: str) -> int:
    """Return the highest numeric filename (<id>.png) in *img_dir* or 0."""
    if not os.path.exists(img_dir):
        return 0
    try:
        files = [f for f in os.listdir(img_dir) if f.endswith(".png")]
    except FileNotFoundError:
        return 0
    ids: List[int] = []
    for fname in files:
        try:
            ids.append(int(fname.split(".")[0]))
        except (ValueError, IndexError):
            continue
    return max(ids) if ids else 0

# ---------------------------------------------------------------------------
# Core generation logic (adapted from utils/build_dataset.py)
# ---------------------------------------------------------------------------

def image_gen(
    task: str,
    *,
    sample_complexity: Union[Tuple[float, float], None] = None,
    img_path: str = "./dataset/images",
    num_lines: int = 10_000,
    train_source: str = "./datasets/source/mol-instruction",
    additional_info: bool = True,
    bond_line_width: float = 3.0,
    mol_size: Tuple[int, int] = (640, 640),
    padding: float = 0.05,
    seq_info: bool = True,
) -> List[dict]:
    """Generate prompts & images for a single *task*.

    Parameters mirror the original implementation with a few extra knobs so the
    caller can fully control rendering details from the CLI.
    """
    last_id = get_last_image_id(img_path)
    random.seed(42)

    # Pre-load instruction templates (kept identical to original script)
    OCSR_prompts = extract_instructions("all_datasets.json")
    MDG_prompts = extract_instructions("train_molecular_description_generation.json")
    FRP_prompts = extract_instructions("train_forward_reaction_prediction.json")
    RT_prompts = extract_instructions("train_retrosynthesis.json")
    RP_prompts = extract_instructions("train_reagent_prediction.json")
    PP_prompts = extract_instructions("train_property_prediction.json")

    # Convenience lambda to funnel common kwargs into *img_gen* calls
    _render = lambda data, p, a_p: img_gen(  # noqa: E731
        data,
        task,
        img_path,
        p,
        a_p,
        bond_line_width=bond_line_width,
        mol_size=mol_size,
        padding=padding,
        num_data=None,
        additional_info=additional_info,
        seq_info=seq_info,
    )

    # ------ OCSR ------
    if task == "OCSR":
        prompt = [
            "You are a chemical assistant that outputs SELFIES notation for molecular graphs. "
            "When shown a molecular graph image, respond ONLY with the correct SELFIES formula "
            "string - no explanations or additional text. <image> " + i
            for i in OCSR_prompts
        ]
        dataset_path = "./datasets/source/PubChem/all_datasets.json"
        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        random.shuffle(raw_data)

        sampled, assistant = [], []
        for idx, itm in enumerate(raw_data):
            if len(sampled) >= num_lines:
                break
            smi = normalize_smiles(itm["smiles"])
            if sample_complexity is not None:
                try:
                    score = bertz(smi)
                except TypeError:
                    continue
                if not (sample_complexity[0] <= score < sample_complexity[1]):
                    continue
            try:
                assistant.append(smiles2selfies(smi))
            except selfies.exceptions.EncoderError:
                continue
            sampled.append({"id": last_id + 1 + idx, "smile": smi, "selfies": smi})

        return _render(sampled, prompt, assistant)

    # ------ molecular description ------
    elif task == "molecular_description_generation":
        prompt = [
            "You are a chemical assistant that understands molecular structures, properties, and applications. "
            "Analyze the provided molecule graph to describe this molecule concisely, including its key structural "
            "features, physical/chemical traits, uses, and safety considerations. <image> " + i
            for i in MDG_prompts
        ]
        with open(os.path.join(train_source, "train_molecular_description_generation.json"), "r", encoding="utf-8") as f:
            dataset = json.load(f)
        random.shuffle(dataset)

        sampled, assistant, idx = [], [], 0
        for line in dataset:
            if len(sampled) >= num_lines:
                break
            try:
                smi = selfies2smiles(line["input"])
            except Exception:
                continue
            if sample_complexity is not None:
                try:
                    score = bertz(smi)
                except TypeError:
                    continue
                if not (sample_complexity[0] <= score < sample_complexity[1]):
                    continue
            sampled.append({"id": last_id + 1 + idx, "smile": smi, "selfies": line["input"]})
            assistant.append(line["output"])
            idx += 1
        return _render(sampled, prompt, assistant)

    # ------forward reaction prediction ------
    elif task == "forward_reaction_prediction":
        prompt = [
            "You are a chemical assistant that outputs SELFIES notation for molecular graphs. "
            "When shown a molecular graph image, respond ONLY with the correct SELFIES formula string - no explanations "
            "or additional text. <image> " + i
            for i in FRP_prompts
        ]
        with open(os.path.join(train_source, "train_forward_reaction_prediction.json"), "r", encoding="utf-8") as f:
            dataset = json.load(f)
        random.shuffle(dataset)

        sampled, assistant, idx = [], [], 0
        for line in dataset:
            if len(sampled) >= num_lines:
                break
            # Validate and filter
            for sub in line["input"].split("."):
                try:
                    smi_part = selfies2smiles(sub)
                except Exception:
                    break
                if sample_complexity is not None:
                    try:
                        score = bertz(smi_part)
                    except TypeError:
                        continue
                    if not (sample_complexity[0] <= score < sample_complexity[1]):
                        break
            else:  # executes if *for* wasn't broken → keep sample
                smile_full = ".".join(selfies2smiles(p) for p in line["input"].split("."))
                sampled.append({"id": last_id + 1 + idx, "smile": smile_full, "selfies": line["input"]})
                assistant.append(line["output"])
                idx += 1
        return _render(sampled, prompt, assistant)

    # ------ retrosynthesis ------
    elif task == "retrosynthesis":
        prompt = [
            "You are a chemical assistant that understands synthesis pathways. Predict reagents for the reaction shown in "
            "the image. Output in SELFIES format: concatenate reactant SELFIES with '.' and separate from product SELFIES "
            "with '>>'. <image> " + i
            for i in RT_prompts
        ]
        with open(os.path.join(train_source, "train_retrosynthesis.json"), "r", encoding="utf-8") as f:
            dataset = json.load(f)
        random.shuffle(dataset)

        sampled, assistant, idx = [], [], 0
        for line in dataset:
            if len(sampled) >= num_lines:
                break
            for sub in line["input"].split("."):
                try:
                    smi_part = selfies2smiles(sub)
                except Exception:
                    break
                if sample_complexity is not None:
                    try:
                        score = bertz(smi_part)
                    except TypeError:
                        continue
                    if not (sample_complexity[0] <= score < sample_complexity[1]):
                        break
            else:
                smile_full = ".".join(selfies2smiles(p) for p in line["input"].split("."))
                sampled.append({"id": last_id + 1 + idx, "smile": smile_full, "selfies": line["input"]})
                assistant.append(line["output"])
                idx += 1
        return _render(sampled, prompt, assistant)

    # ------ reagent prediction ------
    elif task == "reagent_prediction":
        prompt = [
            "You are a chemical assistant that understands synthesis pathways. Analyze the input image to suggest reactants "
            "for this product, reply with '.' to separate SELFIES molecules that could form this product. <image> " + i
            for i in RP_prompts
        ]
        with open(os.path.join(train_source, "train_reagent_prediction.json"), "r", encoding="utf-8") as f:
            dataset = json.load(f)
        random.shuffle(dataset)

        sampled, assistant, idx = [], [], 0
        for line in dataset:
            if len(sampled) >= num_lines:
                break
            parts = line["input"].split(">>")
            smile_cache: List[str] = []
            for segment in parts:
                for sub in segment.split("."):
                    try:
                        smi_part = selfies2smiles(sub)
                    except Exception:
                        break
                    if sample_complexity is not None:
                        try:
                            score = bertz(smi_part)
                        except TypeError:
                            continue
                        if not (sample_complexity[0] <= score < sample_complexity[1]):
                            break
                else:
                    smile_cache.append(".".join(selfies2smiles(s) for s in segment.split(".")))
            if len(smile_cache) != len(parts):
                continue
            sampled.append({"id": last_id + 1 + idx, "smile": ">>".join(smile_cache), "selfies": line["input"]})
            assistant.append(line["output"])
            idx += 1
        return _render(sampled, prompt, assistant)

    # ------ property prediction ------
    elif task == "property_prediction":
        prompt = [
            "You are a chemical assistant that analyzes molecular structures and provides precise calculations for "
            "HOMO-LUMO gap energy. <image> " + i
            for i in PP_prompts
        ]
        with open(os.path.join(train_source, "train_property_prediction.json"), "r", encoding="utf-8") as f:
            dataset = json.load(f)
        random.shuffle(dataset)

        sampled, assistant, idx = [], [], 0
        for line in dataset:
            if len(sampled) >= num_lines:
                break
            try:
                smi = selfies2smiles(line["input"])
            except Exception:
                continue
            if sample_complexity is not None:
                try:
                    score = bertz(smi)
                except TypeError:
                    continue
                if not (sample_complexity[0] <= score < sample_complexity[1]):
                    continue
            sampled.append({"id": last_id + 1 + idx, "smile": smi, "selfies": line["input"]})
            assistant.append(line["output"])
            idx += 1
        return _render(sampled, prompt, assistant)

    elif task in {"HWMR", "CDU"}:
        print(f"Skipping unsupported task: {task}")
        return []

    else:
        raise ValueError(f"Task '{task}' not recognised.")


# ---------------------------------------------------------------------------
# High-level orchestration
# ---------------------------------------------------------------------------

def build_dataset(
    *,
    image_path: str,
    train_dir: str,
    task_name: str,
    tasks: List[str],
    num_lines_overrides: Dict[str, int],
    bond_line_width: float,
    mol_size: Tuple[int, int],
    padding: float,
    additional_info: bool,
    seq_info: bool,
):
    """Create training JSON + images for the selected *tasks*."""

    json_data_train: List[dict] = []
    for task in tasks:
        if task in {"HWMR", "CDU"}:
            print(f"Skipping ignored task: {task}")
            continue
        print(f"Processing task: {task}")
        lines = num_lines_overrides.get(task, num_lines_overrides.get("__all__", 10_000))
        generated = image_gen(
            task,
            img_path=image_path,
            num_lines=lines,
            additional_info=additional_info,
            bond_line_width=bond_line_width,
            mol_size=mol_size,
            padding=padding,
            seq_info=seq_info,
        )
        json_data_train.extend(generated)

    os.makedirs(train_dir, exist_ok=True)
    out_path = os.path.join(train_dir, f"{task_name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(json_data_train, f, indent=2)
    print(f"Saved combined dataset → {out_path}  (total {len(json_data_train)} samples)")


# ---------------------------------------------------------------------------
# Default prefix helper (timestamp applied later)
# ---------------------------------------------------------------------------

# default prefix previously used in examples (no timestamp)
_DEFAULT_PREFIX = "OCSR10_MDG10_FRP10_RT10_RP10_PP10"


def _timestamp() -> str:
    """Return current timestamp in the same format used earlier."""
    return _dt.datetime.now().strftime("%Y%m%d%H%M%S")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Cleaned/parameterised dataset builder (refactor of utils/build_dataset.py). "
            "All original functionality is preserved while exposing key knobs via the CLI."
        )
    )

    parser.add_argument("--mol_size", type=int, default=640, help="Size (pixels) of the molecule image, square output → mol_size x mol_size")
    parser.add_argument("--bond_line_width", type=float, default=3.0, help="Line width for bonds in rendered molecule images")
    parser.add_argument("--padding", type=float, default=0.05, help="Relative padding around molecules in the image")

    parser.add_argument("--additional_info", type=_str2bool, default=True, help="Whether to embed additional info metadata into the prompts")
    parser.add_argument("--seq_info", type=_str2bool, default=True, help="Whether to include sequential rendering info in *img_gen*")

    # --task_name is now treated as a *prefix*; timestamp will be appended automatically.
    parser.add_argument(
        "--task_name",
        type=str,
        default=_DEFAULT_PREFIX,
        help="Prefix for the resulting dataset name; a timestamp is automatically appended.",
    )
    parser.add_argument("--image_path", type=str, default="./datasets/trainingset/images", help="Base output directory for rendered images")
    parser.add_argument("--train_dir", type=str, default="./datasets/trainingset/trainingset", help="Base directory to store generated JSON prompts")

    parser.add_argument(
        "--tasks",
        type=lambda s: s.split(","),
        default=[
            "OCSR",
            "molecular_description_generation",
            "forward_reaction_prediction",
            "retrosynthesis",
            "reagent_prediction",
            "property_prediction",
        ],
        help="Comma-separated list of tasks to include",
    )

    parser.add_argument(
        "--num_lines",
        type=str,
        default="10000",
        help=(
            "Either a single integer applied to all tasks or per-task overrides "
            "in the form OCSR=5000,PP=200 etc."
        ),
    )

    args = parser.parse_args()

    # Final task name with timestamp
    timestamp = _timestamp()
    task_name_full = f"{args.task_name}_{timestamp}"

    # Resolve & derive paths (each under the task-specific directory) and ensure POSIX separators so downstream code
    # (which splits on '/') behaves consistently across OSes.
    full_image_path = os.path.join(args.image_path, task_name_full)
    full_train_dir = os.path.join(args.train_dir, task_name_full)

    # Normalise to forward-slash paths (img_gen uses `split('/')`)
    full_image_path = full_image_path.replace('\\', '/')
    full_train_dir = full_train_dir.replace('\\', '/')

    # Parsed overrides
    num_lines_map = _parse_num_lines(args.num_lines, default=10_000)

    # Build dataset
    # Note: propagate the *full* task name (prefix + timestamp)
    build_dataset(
        image_path=full_image_path,
        train_dir=full_train_dir,
        task_name=task_name_full,
        tasks=args.tasks,
        num_lines_overrides=num_lines_map,
        bond_line_width=args.bond_line_width,
        mol_size=(args.mol_size, args.mol_size),
        padding=args.padding,
        additional_info=args.additional_info,
        seq_info=args.seq_info,
    )


if __name__ == "__main__":
    main()