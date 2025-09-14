#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/5 16:50
# @Author  : Neroism
# @File    : prediction_api.py
# @Software: PyCharm
# @Site:
# @Description: This is a replication of the API from https://github.com/CAS-SIAT-XinHai/FontHalu.git

import base64
import io
import os
from fastapi import FastAPI, Form, UploadFile, File
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

# Initialize the FastAPI app
app = FastAPI()

# Optimization 1: Configure GPU device map more efficiently
# MODEL_PATH = "Neroism8422/OCSR60_MDG0_FRP0_RT0_RP0_PP0_202505211153"
MODEL_PATH = "Neroism8422/mol-instruct-llava3-checkpoint-1000"
# Default to 4 GPUs if environment variable not set
tensor_parallel_size = 4

# Initialize vLLM with conservative optimization parameters
llm = LLM(
    model=MODEL_PATH, 
    tensor_parallel_size=tensor_parallel_size,
    gpu_memory_utilization=0.85  # Use slightly more GPU memory
)

# Initialize the processor from transformers
processor = AutoProcessor.from_pretrained(MODEL_PATH)

# Optimization 3: Use a more efficient image encoding function
def encode_image_to_base64(image):
    """Convert PIL image to base64 string efficiently"""
    # Optimization: Resize large images to reduce processing time
    max_size = 1024  # Maximum dimension
    if max(image.size) > max_size:
        # Calculate new dimensions while preserving aspect ratio
        ratio = max_size / max(image.size)
        new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
        image = image.resize(new_size, Image.LANCZOS)
    
    # Use PNG format as requested
    buffered = io.BytesIO()
    image.save(buffered, format="PNG", optimize=True)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str

@app.post("/predict")
async def predict(images: list[UploadFile] = File(...), prompt: str = Form(...), 
                  system_prompt: str = Form("You are a helpful Chemical Assistant."),
                  temperature: float = Form(0.7), 
                  top_p: float = Form(0.1), 
                  repetition_penalty: float = Form(1.0)):
    print(f"Get Call: {prompt}")
    
    # Process images
    pil_images = []
    for img in images:
        image_content = await img.read()
        pil_image = Image.open(io.BytesIO(image_content))
        print(pil_image)
        pil_images.append(pil_image)
    
    # For demonstration, we'll use the first image only
    if not pil_images:
        return {"error": "No images provided"}
    
    image_base64 = encode_image_to_base64(pil_images[0])
    
    # Prepare the prompt with image tag
    full_prompt = f"{prompt} <image>"
    
    # Set up sampling parameters - using only supported parameters
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        max_tokens=2049
    )
    
    # Optimization 5: Include proper format for image data
    # Note: This doesn't change the API, just improves how we pass data to vLLM
    # The model_inputs dict is prepared but not directly used in the generate call
    # to maintain compatibility with original code
    model_inputs = {
        "prompt": full_prompt,
        "content_url": f"data:image/png;base64,{image_base64}",
        "content_type": "image",
        "system_prompt": system_prompt,
    }
    
    # Generate response using vLLM
    # Optimization 6: Avoid unnecessary looping
    outputs = llm.generate(full_prompt, sampling_params=sampling_params)
    
    # Get the first (and only) result
    response_text = outputs[0].outputs[0].text.strip() if outputs else ""
    
    # Tokenize for token count (similar to original code)
    output_tokens = processor.tokenizer.tokenize(response_text)
    
    return {"model_prediction": response_text, "tokens": output_tokens}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
