#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/5 16:50
# @Author  : Neroism
# @File    : prediction_api.py
# @Software: PyCharm
# @Site:
# @Description: This is a replication of the API from https://github.com/CAS-SIAT-XinHai/FontHalu.git

# TODO: The reason why we are building this is because my model "CAS-SIAT-XinHai/mllmChem10K" has some problem, and 
#   we upload our file from our request side, instead of reading from server local. And I want a cleaner code.

import torch
# from transformers import LlavaForConditionalGeneration, AutoTokenizer, AutoProcessor
# from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
from PIL import Image
from fastapi import FastAPI, Form, UploadFile, File
from pydantic import BaseModel
import io

# min_pixels=224*28*28
# max_pixels=224*28*28
min_pixels=224*224
max_pixels=224*224

import os

# Method 3: Get GPU IDs from environment or use default
#GPU_IDS = os.environ.get("GPU_IDS", "4,5,6,7")  # Default to GPUs 4-7
#os.environ["CUDA_VISIBLE_DEVICES"] = GPU_IDS

#print(f"Using GPUs: {GPU_IDS}")
#print(f"Available CUDA devices: {torch.cuda.device_count()}")

# Build our fastapi
app = FastAPI()

# Load our model
# model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
#     "Neroism8422/mol-instruct-qwen2.5-vl-7b-checkpoint-33000",
#     device_map="auto")
model = LlavaNextForConditionalGeneration.from_pretrained(
    "Neroism8422/mol-instruct-llava3-checkpoint-4000",
    device_map="auto")
# processor = AutoProcessor.from_pretrained(
#     "Qwen/Qwen2-VL-7B-Instruct"
# )
processor = LlavaNextProcessor.from_pretrained(
    "Neroism8422/mol-instruct-llava3-checkpoint-4000"
)

class TextRequest(BaseModel):
    prompt: str

def resize_image_preserve_aspect_ratio(pil_image, max_width=1024, max_height=1024):
    """Resizes a PIL image to fit within max_width and max_height, preserving aspect ratio."""
    img_width, img_height = pil_image.size
    if img_width > max_width or img_height > max_height:
        ratio = min(max_width / img_width, max_height / img_height)
        new_width = int(img_width * ratio)
        new_height = int(img_height * ratio)
        # Use LANCZOS for high-quality downsampling
        pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return pil_image

@app.post("/predict")
async def predict(images: list[UploadFile] = File(...), prompt: str = Form(...)):
    """Vision + Text inference endpoint"""
    # Convert all uploaded images to PIL Images
    pil_images = []
    for img in images:
        image_content = await img.read()
        pil_image = Image.open(io.BytesIO(image_content))

        # Need to resize to prevent out of VRAM
        pil_image = resize_image_preserve_aspect_ratio(pil_image, max_width=1024, max_height=1024)

        pil_images.append(pil_image)
    
    # Construct content list for conversation
    content = []
    for img in pil_images:
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": prompt})
    
    conversation = [
        {
            "role": "user",
            "content": content
        }
    ]
    print(conversation)
    
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    # print(inputs)

    # Remove unexpected kwargs for the specific model
    # if "image_grid_thw" in inputs:
    #     del inputs["image_grid_thw"]

    output_ids = model.generate(**inputs, max_new_tokens=2049)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    output_tokens = processor.tokenizer.tokenize(output_text[0])
    print(output_tokens)

    return {"model_prediction": output_text[0], "tokens": output_tokens}


@app.post("/predict_text")
async def predict_text(request: TextRequest):
    """Text-only inference endpoint"""
    # Construct conversation with text only
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": request.prompt}
            ]
        }
    ]
    print(f"Text-only conversation: {conversation}")
    
    # Process the conversation
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)
    
    # Generate response
    output_ids = model.generate(**inputs, max_new_tokens=2049)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    
    # Tokenize output for debugging
    output_tokens = processor.tokenizer.tokenize(output_text[0])
    print(f"Output tokens: {output_tokens}")
    
    return {"model_prediction": output_text[0], "tokens": output_tokens}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
