#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/5 16:50
# @Author  : Neroism
# @File    : prediction_api.py
# @Software: PyCharm
# @Site:
# @Description: This is a replication of the API from https://github.com/CAS-SIAT-XinHai/FontHalu.git

# TODO: This is a script for single image inference.

import torch
# from transformers import LlavaForConditionalGeneration, AutoTokenizer, AutoProcessor
#from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
from fastapi import FastAPI, Form, UploadFile, File
import io
import matplotlib.pyplot as plt
import numpy as np

# min_pixels=224*28*28
# max_pixels=224*28*28
min_pixels=224*224
max_pixels=224*224

# Build our fastapi
app = FastAPI()

# Load our model
# model = LlavaNextForConditionalGeneration.from_pretrained(
#    "Neroism8422/0CSR0_MDG10_FRP10_RT10_RP10_PP10_202505041336",  # Qwen/Qwen2-VL-7B-Instruct Neroism8422/mllmChem60K Neroism8422/mmChem_OCSR_60K Neroism8422/mmChem-30K-AfterOCSR-mixvNeroism8422/mmChem_OCSR30KFRP30K
#    device_map="auto")

# model = AutoModelForImageTextToText.from_pretrained("Neroism8422/0CSR0_MDG10_FRP10_RT10_RP10_PP10_202505041336", torch_dtype=torch.float16, device_map="auto")
# processor = AutoProcessor.from_pretrained("Neroism8422/0CSR0_MDG10_FRP10_RT10_RP10_PP10_202505041336")

# processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)
# processor = LlavaNextProcessor.from_pretrained("Neroism8422/0CSR0_MDG10_FRP10_RT10_RP10_PP10_202505041336", min_pixels=min_pixels, max_pixels=max_pixels)
#processor = LlavaNextProcessor.from_pretrained("Neroism8422/0CSR0_MDG10_FRP10_RT10_RP10_PP10_202505041336")

model = Qwen2VLForConditionalGeneration.from_pretrained(
            # "Neroism8422/Full_0CSR10_MDG10_FRP10_RT10_RP10_PP10_202505091134",
            "Neroism8422/OCSR0_MDG0_FRP0_RT0_RP0_PP60_202505212032",
            device_map="auto",
            torch_dtype=torch.float16            
        )
print(model.device)
processor = AutoProcessor.from_pretrained(
#             "Neroism8422/Full_0CSR10_MDG10_FRP10_RT10_RP10_PP10_202505091134",
            "Qwen/Qwen2-VL-7B-Instruct"
            # "Neroism8422/OCSR0_MDG0_FRP0_RT0_RP0_PP60_202505212032"
        )

# def resize_image_preserve_aspect_ratio(pil_image, max_width=1024, max_height=1024):
#     """Resizes a PIL image to fit within max_width and max_height, preserving aspect ratio."""
#     img_width, img_height = pil_image.size
#     if img_width > max_width or img_height > max_height:
#         ratio = min(max_width / img_width, max_height / img_height)
#         new_width = int(img_width * ratio)
#         new_height = int(img_height * ratio)
#         # Use LANCZOS for high-quality downsampling
#         pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
#     return pil_image

@app.post("/predict")
async def predict(images: list[UploadFile] = File(...), prompt: str = Form(...)):
    print(f"Get Call: {prompt}")
    # Convert all uploaded images to PIL Images
    pil_images = []
    for img in images:
        image_content = await img.read()
        pil_image = Image.open(io.BytesIO(image_content))
        print(pil_image)
        
        # # Need to resize to prevent out of VRAM
        # pil_image = resize_image_preserve_aspect_ratio(pil_image, max_width=1024, max_height=1024)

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

    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)
    
    print(inputs)

    # Remove unexpected kwargs for the specific model
    # if "image_grid_thw" in inputs:
    #     del inputs["image_grid_thw"]

    output_ids = model.generate(**inputs, max_new_tokens=2049)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)]
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    output_tokens = processor.tokenizer.tokenize(output_text[0])
    print(output_tokens)

    return {"model_prediction": output_text[0], "tokens": output_tokens}
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
