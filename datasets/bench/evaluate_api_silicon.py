from PIL import Image
import io
import os
import base64
import json  
from openai import OpenAI
import time
from collections import deque
from tqdm import tqdm
import multiprocessing as mp
from multiprocessing import Manager, Lock, Queue
import threading
from transformers import AutoProcessor
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback

class Siliconflow:
    def __init__(self, api_key="sk-ehynenrkhjnvrswgsikuoaudssyqgoyjohitsevcorngqjrz"):
        self.client = OpenAI(
            api_key = api_key,
            base_url="https://api.siliconflow.cn/v1"
        )
    
    def convert_image_to_webp_base64(self, input_image_path):
        try:
            with Image.open(input_image_path) as img:
                byte_arr = io.BytesIO()
                img.save(byte_arr, format='webp')
                byte_arr = byte_arr.getvalue()
                base64_str = base64.b64encode(byte_arr).decode('utf-8')
            return base64_str
        except IOError:
            print(f"Error: Unable to open or convert the image {input_image_path}")
            return None

    def single_resopnse(self, img_path, prompt, model="Qwen/Qwen2-VL-72B-Instruct"):
        content = []
        for img in img_path:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{self.convert_image_to_webp_base64(img)}"
                    }
                }
            )

        content.append(
            {
                "type": "text",
                "text": prompt
            }
        )

        response = self.client.chat.completions.create(
            model=model,
            messages=[{
                "role": "user",
                "content": content}],
            stream=False,
            max_tokens=1024
        )
        return response.choices[0].message.content

class TokenCalculator:
    def __init__(self, model_name="Qwen/QVQ-72B-Preview"):
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        self.min_pixels = 3136
        self.max_pixels = 12845056
        self.grid_size = 28
    
    def calculate_image_tokens(self, image_path):
        """Calculate tokens for an image based on Qwen's scaling rules"""
        try:
            with Image.open(image_path) as img:
                width, height = img.size
                
                # Round up to nearest multiple of 28
                width_rounded = math.ceil(width / self.grid_size) * self.grid_size
                height_rounded = math.ceil(height / self.grid_size) * self.grid_size
                
                # Check if within pixel range
                total_pixels = width_rounded * height_rounded
                
                if total_pixels <= self.max_pixels:
                    # Within range, use rounded dimensions
                    tokens = (width_rounded // self.grid_size) * (height_rounded // self.grid_size)
                else:
                    # Need to scale down proportionally
                    scale_factor = math.sqrt(self.max_pixels / total_pixels)
                    new_width = int(width * scale_factor)
                    new_height = int(height * scale_factor)
                    
                    # Round to nearest multiple of 28
                    new_width = (new_width // self.grid_size) * self.grid_size
                    new_height = (new_height // self.grid_size) * self.grid_size
                    
                    tokens = (new_width // self.grid_size) * (new_height // self.grid_size)
                
                return tokens
        except Exception as e:
            print(f"Error calculating tokens for image {image_path}: {e}")
            return 0
    
    def calculate_text_tokens(self, text):
        """Calculate tokens for text using the processor"""
        try:
            tokens = self.processor.tokenizer(text, return_tensors="pt")
            return len(tokens['input_ids'][0])
        except Exception as e:
            print(f"Error calculating text tokens: {e}")
            # Fallback estimation
            return len(text) // 4

class CombinedRateLimiter:
    def __init__(self, max_rpm, max_tpm):
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm
        self.request_times = deque()
        self.token_times = deque()  # (timestamp, token_count)
        self.lock = threading.Lock()
    
    def can_make_request(self, estimated_tokens):
        """Check if we can make a request without hitting limits"""
        with self.lock:
            current_time = time.time()
            
            # Clean old entries
            while self.request_times and current_time - self.request_times[0] > 60:
                self.request_times.popleft()
            
            while self.token_times and current_time - self.token_times[0][0] > 60:
                self.token_times.popleft()
            
            # Check RPM
            if len(self.request_times) >= self.max_rpm:
                return False
            
            # Check TPM
            current_tokens = sum(tokens for _, tokens in self.token_times)
            if current_tokens + estimated_tokens > self.max_tpm:
                return False
            
            return True
    
    def wait_if_needed(self, estimated_tokens):
        """Wait until we can make a request"""
        while True:
            if self.can_make_request(estimated_tokens):
                with self.lock:
                    current_time = time.time()
                    self.request_times.append(current_time)
                    self.token_times.append((current_time, estimated_tokens))
                break
            time.sleep(0.1)  # Check every 100ms

def process_single_item(args):
    """Process a single item - to be run in parallel"""
    idx, line, model, token_calculator, rate_limiter, dp_client = args
    
    try:
        # Calculate tokens for this request
        total_tokens = 0
        
        # Calculate image tokens
        for img in line['images']:
            img_path = f"./datasets/testset/{img}"
            total_tokens += token_calculator.calculate_image_tokens(img_path)
        
        # Calculate text tokens
        prompt = line['messages'][0]['content']
        total_tokens += token_calculator.calculate_text_tokens(prompt)
        
        # Add some buffer for response tokens
        total_tokens += 1024  # max_tokens we set
        
        # Wait for rate limit clearance
        rate_limiter.wait_if_needed(total_tokens)
        
        # Make the API call
        prediction = dp_client.single_resopnse(
            [f"./datasets/testset/{img}" for img in line['images']], 
            prompt, 
            model=model
        )
        
        return idx, prediction, None
    
    except Exception as e:
        error_msg = f"Error processing item {idx}: {str(e)}\n{traceback.format_exc()}"
        return idx, None, error_msg

def main():
    tasks = [
        'test_OCSR.json',
        'test_molecular_description_generation.json',
        'test_forward_reaction_prediction.json',
        'test_retrosynthesis.json',
        'test_reagent_prediction.json',
        'test_property_prediction.json'
    ]
    
    model = "Pro/Qwen/Qwen2.5-VL-7B-Instruct"
    
    # Rate limits - set conservatively to avoid hitting limits
    RPM_LIMIT = 1200  # Leave some buffer from 1000
    TPM_LIMIT = 30000  # Assuming 1M TPM, leave buffer
    
    # Number of worker threads
    MAX_WORKERS = 10  # Adjust based on your needs
    
    # Initialize components
    dp_client = Siliconflow()
    token_calculator = TokenCalculator(model)
    rate_limiter = CombinedRateLimiter(RPM_LIMIT, TPM_LIMIT)
    
    prediction_path = f"./datasets/predictions/{model}"
    if not os.path.exists(prediction_path):
        os.makedirs(prediction_path)
    
    for task in tasks:
        print(f"\nProcessing task: {task}")
        task_path = f"./datasets/testset/testset/{task}"
        
        with open(task_path, 'r', encoding='utf-8') as f:
            testset = json.loads(f.read())
        
        # Prepare arguments for parallel processing
        process_args = [
            (idx, line, model, token_calculator, rate_limiter, dp_client) 
            for idx, line in enumerate(testset)
        ]
        
        # Process items in parallel with progress bar
        results = [None] * len(testset)
        errors = []
        
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit all tasks
            future_to_idx = {
                executor.submit(process_single_item, args): args[0] 
                for args in process_args
            }
            
            # Process completed tasks with progress bar
            with tqdm(total=len(testset), desc=f"Processing {task}") as pbar:
                for future in as_completed(future_to_idx):
                    idx, prediction, error = future.result()
                    
                    if error:
                        errors.append(error)
                        print(f"\n{error}")
                    else:
                        testset[idx]['prediction'] = prediction
                    
                    pbar.update(1)
        
        # Save results
        output_file = f"{prediction_path}/{task}"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(json.dumps(testset, indent=2))
        
        print(f"Saved predictions to: {output_file}")
        if errors:
            print(f"Encountered {len(errors)} errors during processing")

if __name__ == "__main__":
    main()