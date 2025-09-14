import os
import random
import json
import anthropic
import base64
from typing import List, Dict, Any
import time
from collections import deque
import threading
import pprint
from loguru import logger
import datetime
import sys
from PIL import Image
import io
import calendar


class ClaudeAPI:
    def __init__(self, api_key: str, rpm_limit: int = 50):
        """
        Initialize Claude client for token calculation
        """
        self.client = anthropic.Anthropic(api_key=api_key)
        self.rpm_limit = rpm_limit
        self.request_times = deque()
        self.rpm_lock = threading.Lock()
    
    def _wait_for_rpm_slot(self):
        """Wait until a request slot is available based on RPM limit."""
        while True:
            with self.rpm_lock:
                current_time = time.time()
                while self.request_times and current_time - self.request_times[0] > 60:
                    self.request_times.popleft()
                
                if len(self.request_times) < self.rpm_limit:
                    self.request_times.append(current_time)
                    break
            time.sleep(0.1) 

    def _resize_image_if_needed(self, image_path: str, max_dimension: int = 8000) -> bytes:
        """
        Resize image if any dimension exceeds max_dimension while maintaining aspect ratio
        Returns the image data as bytes
        """
        with Image.open(image_path) as img:
            width, height = img.size
            
            # Check if resizing is needed
            if width <= max_dimension and height <= max_dimension:
                # No resizing needed, return original image as bytes
                with open(image_path, "rb") as f:
                    return f.read()
            
            # Calculate scaling factor to fit within max_dimension
            scale_factor = min(max_dimension / width, max_dimension / height)
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            
            # Resize image while maintaining aspect ratio
            resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Convert to bytes
            img_byte_arr = io.BytesIO()
            # Preserve original format if possible, otherwise use PNG
            format_to_save = img.format if img.format in ['PNG', 'JPEG', 'WEBP'] else 'PNG'
            resized_img.save(img_byte_arr, format=format_to_save, optimize=True)
            
            return img_byte_arr.getvalue()

    def prepare_messages(self, images: List[str], text: str, image_media_type: str = "image/png") -> List[Dict[str, Any]]:
        """
        Prepare messages in Claude's format
        """
        content = []
        
        # Add images
        for image_path in images:
            # Resize image if needed and get bytes
            image_bytes = self._resize_image_if_needed(image_path)
            image_data = base64.standard_b64encode(image_bytes).decode("utf-8")
            
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": image_media_type,
                    "data": image_data,
                },
            })
        
        # Add text
        content.append({
            "type": "text",
            "text": text
        })
        
        return [{"role": "user", "content": content}]
    
    def calculate_tokens(self, images: List[str], text: str, model: str = "claude-3-sonnet-20240229") -> Dict[str, int]:
        """
        Clean token calculation using Claude's native API
        Returns: {"input_tokens": count}
        """
        self._wait_for_rpm_slot()
        messages = self.prepare_messages(images, text)
        
        token_count = self.client.messages.count_tokens(
            model=model,
            messages=messages
        )
        
        return {
            "input_tokens": token_count.input_tokens
        }
    
    def get_token_count(self, images: List[str], text: str, model: str = "claude-3-sonnet-20240229") -> int:
        """
        One-liner to get just the token count number
        """
        return self.calculate_tokens(images, text, model)["input_tokens"]
    
    def count_output_token(self, prediction):
        """
        Just for test how many token will got output when we do few-shot, test the rule follow ability.
        """
        messages = [{'role': 'assistant', "content": f"{prediction}"}]
        response = self.client.messages.count_tokens(
                model=model,
                messages=messages
        )
        return response.input_tokens
    
    # INFERENCE METHOD (COMMENTED OUT TO SAVE CREDITS)
    def inference(self, images: List[str], text: str, model: str = "claude-3-sonnet-20240229", max_tokens: int = 1024, examples: dict = None, count_tokens: bool = False) -> str:
        """
        Make inference call to Claude API
        """
        self._wait_for_rpm_slot()

        messages = examples.copy()
        messages.extend(self.prepare_messages(images, text))
        
        if count_tokens:
            response = self.client.messages.count_tokens(
                model=model,
                messages=messages
            )
            logger.info(f"Counted Token: {response.input_tokens}")
            return response.input_tokens
        else:
            try:
                response = self.client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    messages=messages
                )
                logger.info(f"Usage: Input={response.usage.input_tokens}; Output={response.usage.output_tokens}")
                return response.content[0].text
            except anthropic.BadRequestError as e:
                print(str(e))
                if "Output blocked by content filtering policy" in str(e):
                    logger.error(f"Output blocked by content filtering policy. ERROR: {str(e)}")
                    return None
                else:
                    # logger.info(f"Prediction: {response.content[0].text}")
                    raise e

    def save_checkpoint(self, checkpoint_path: str, task_index: int, item_index: int, 
                       partial_results: Dict, examples: List, current_task: str):
        """Save checkpoint with current progress"""
        checkpoint_data = {
            'task_index': task_index,
            'item_index': item_index,
            'partial_results': partial_results,
            'examples': examples,
            'current_task': current_task,
            'timestamp': datetime.datetime.now().isoformat()
        }
        
        with open(checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2)
        logger.info(f"Checkpoint saved at task {task_index}, item {item_index}")

    def load_checkpoint(self, checkpoint_path: str) -> Dict:
        """Load checkpoint if exists"""
        if os.path.exists(checkpoint_path):
            with open(checkpoint_path, 'r', encoding='utf-8') as f:
                checkpoint = json.load(f)
            logger.info(f"Resuming from checkpoint: task {checkpoint['task_index']}, item {checkpoint['item_index']}")
            return checkpoint
        return None

    def cleanup_checkpoint(self, checkpoint_path: str):
        """Remove checkpoint file when processing is complete"""
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            logger.info("Checkpoint file cleaned up")

# Clean usage example
if __name__ == "__main__":
    # Define RPM limit - adjust this value based on Claude's API limits for your account/model
    RPM_LIMIT = 100 

    # Initialize calculator
    app = ClaudeAPI(
        api_key="",
        rpm_limit=RPM_LIMIT
    )

    # Total Token: 2200165(No few-shot)  4586097(1-shot) 7649459(2-shot)
    tasks = [
        'test_OCSR.json', 
        # 'test_molecular_description_generation.json',
        # 'test_forward_reaction_prediction.json',
        # 'test_retrosynthesis.json',
        # 'test_reagent_prediction.json',
        # 'test_property_prediction.json'
    ]
    model = "claude-3-haiku-20240307"    # claude-3-haiku-20240307 claude-3-7-sonnet-20250219

    # Log Setting
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_log_dir = f"./datasets/predictions/{model}"
    os.makedirs(base_log_dir, exist_ok=True)
    log_file_path = os.path.join(base_log_dir, f"{timestamp}.log")
    checkpoint_path = os.path.join(base_log_dir, "checkpoint.json")
    
    original_stdout = sys.stdout
    log_file = open(log_file_path, 'w', encoding='utf-8')
    sys.stdout = log_file

    print(f"Logging to: {log_file_path}")
    print(f"Checkpoint path: {checkpoint_path}")

    # Load checkpoint if exists
    checkpoint = app.load_checkpoint(checkpoint_path)
    start_task_index = 0
    start_item_index = 0
    partial_results = {}
    cached_examples = {}

    if checkpoint:
        start_task_index = checkpoint['task_index']
        start_item_index = checkpoint['item_index']
        partial_results = checkpoint.get('partial_results', {})
        cached_examples = checkpoint.get('examples', {})
        logger.info(f"Resuming from task index {start_task_index}, item index {start_item_index}")

    # Few shot Inferencing
    shot_num = 2

    try:
        for task_idx, task in enumerate(tasks[start_task_index:], start_task_index):
            logger.debug(f"Processing task: {task}")
            # task_path = f"./datasets/testset/testset/{task}"
            task_path = f"./datasets/trainingset/trainingset/FRP_USPTO50K_AddInfo/{task}"
            example_path = f"./datasets/trainingset/trainingset/FRP_USPTO50K_AddInfo/{task}"
            # prediction_path = f"./datasets/predictions/{model}"

            prediction_path = f"./datasets/predictions/{model}/Debug/{timestamp}_AddInfo"

            if not os.path.exists(prediction_path):
                os.makedirs(prediction_path)
            
            with open(task_path, 'r', encoding='utf-8') as f:
                testset = json.loads(f.read())
            
            with open(example_path, 'r', encoding='utf-8') as f:
                example_set = json.loads(f.read())
            
            # Load partial results if resuming this task
            if task in partial_results:
                current_results = partial_results[task]
                logger.info(f"Resuming task {task} with {len(current_results)} existing results")
            else:
                current_results = []
            
            # Use cached examples if available, otherwise generate new ones
            if task in cached_examples:
                examples = cached_examples[task]
                logger.info(f"Using cached examples for task {task}")
            else:
                example_set = random.sample(example_set, shot_num)
                
                # Build few-shot
                examples = []
                for example in example_set:
                    images = [f"./datasets/trainingset/images/{i}" for i in example['images']]
                    prompt = example['messages'][0]['content']
                    target_output = example['messages'][1]['content']
                    examples.extend(app.prepare_messages(images, prompt))
                    examples.append({"role": "assistant", "content": target_output})
                
                cached_examples[task] = examples
            
            # Determine starting item index
            current_start_item = start_item_index if task_idx == start_task_index else 0
            
            # Process items starting from checkpoint
            for item_idx, line in enumerate(testset[current_start_item:], current_start_item):
                print(f"Processing item {item_idx + 1}/{len(testset)} in task {task}")
                print(f"Target Output: {line['messages'][1]['content']}")
                
                images = [f"./datasets/trainingset/images/{i}" for i in line['images']]
                prompt = line['messages'][0]['content']
                prediction = app.inference(images, prompt, model, examples=examples)
                
                if prediction is None:
                    logger.error(f"Blocked Prediction: {line}")
                    continue
                
                line['prediction'] = prediction
                current_results.append(line)
                
                # Save checkpoint after each successful prediction
                partial_results[task] = current_results
                app.save_checkpoint(
                    checkpoint_path, 
                    task_idx, 
                    item_idx + 1,  # Next item to process
                    partial_results,
                    cached_examples,
                    task
                )
            
            # Save final results for this task
            prediction_list = [line for line in current_results if 'prediction' in line]
            logger.debug(f"{len(testset) - len(prediction_list)} lines were blocked by content filtering policy...")

            with open(f"{prediction_path}/{task}", 'w', encoding='utf-8') as f:
                f.write(json.dumps(prediction_list, indent=2))
            
            # Reset start_item_index for next task
            start_item_index = 0
            
            logger.debug(f"Task {task} completed")

        # All tasks completed successfully
        app.cleanup_checkpoint(checkpoint_path)
        logger.debug("All tasks finished successfully")

    except Exception as e:
        logger.error(f"Error occurred: {str(e)}")
        logger.error("Progress saved in checkpoint. Restart the script to resume.")
        raise
    finally:
        # Close log file
        sys.stdout = original_stdout
        log_file.close()