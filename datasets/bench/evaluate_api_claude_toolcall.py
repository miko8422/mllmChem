from typing import List, Dict, Any
import threading
from loguru import logger
import datetime
import os
import io
import base64
from collections import deque
from PIL import Image
import anthropic
import time
import json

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

    def call_api(self, messages, model: str = "claude-3-sonnet-20240229", max_tokens: int = 1024, tool_call:bool = True) -> str:

        if tool_call:
            response = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=messages,
                tools=[{
                    "name": "analyze_image",
                    "description": "Analyze a molecule image to extract its SMILES formula using specialized chemical recognition model",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "analysis_request": {
                                "type": "string",
                                "description": "Request to analyze the molecule image for SMILES formula"
                            }
                        },
                        "required": ["analysis_request"]
                    }
                }],
                tool_choice={"type": "tool", "name": "analyze_image"}
            )
            logger.info(f"Usage: Input={response.usage.input_tokens}; Output={response.usage.output_tokens}")
            return response
        else:
            response = self.client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    messages=messages
                )
            logger.info(f"Usage: Input={response.usage.input_tokens}; Output={response.usage.output_tokens}")
            return response


    def inference(self, images, text, model: str = "claude-3-sonnet-20240229", max_tokens: int = 1024, examples: dict = None, count_tokens: bool = False) -> str:
        """
        Make inference call to Claude API
        """
        self._wait_for_rpm_slot()

        messages = examples.copy() if examples else []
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
                response = self.call_api(messages, model=model, max_tokens=max_tokens, tool_call=False)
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
                
if __name__ == "__main__":
    RPM_LIMIT = 100
    app = ClaudeAPI(
            api_key="",
            rpm_limit=RPM_LIMIT
        )
    model = "claude-3-haiku-20240307"

    images = ["./datasets/testset/Few-Shot-Examples-Additional-Info/1.png"]
    prompt = "Analyze this molecular structure image and provide the SMILES notation."
    messages = app.prepare_messages(images, prompt)

    # First API call - force tool use
    print("=== First API Call (Tool Use) ===")
    response = app.call_api(messages, model=model, tool_call=True)
    print(f"Tool use response: {response}")
    
    # Check if response contains tool use
    if not response.content or response.content[0].type != "tool_use":
        print("Error: Expected tool use in response")
        exit(1)

    # Add assistant's response to conversation
    messages.append({
        "role": "assistant",
        "content": response.content
    })

    # Provide tool result
    tool_return = {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": response.content[0].id,
                "content": "The SMILES format of the image is: C[NH2+]C(c1ccccc1F)c1c(C)cc(C)cc1OC"
            }
        ]
    }
    messages.append(tool_return)

    # Add a follow-up message to give Claude something to respond to
    messages.append({
        "role": "user", 
        "content": [
            {
                "type": "text",
                "text": f"what is the SMILE formual of the given image? Give me SMILE formula in <smile>SMILES</smile>."
            }
        ]
    })

    # Second API call - get final response
    print("\n=== Second API Call (Final Response) ===")
    final_response = app.call_api(messages, model=model, tool_call=False)
    print(f"Final response: {final_response}")
    print(f"Final response content: {final_response.content[0].text if final_response.content else 'No content'}")
    print(f"\nActual Target: C[NH2+]C(c1ccccc1F)c1c(C)cc(C)cc1OC")

    # # Optional: Print the full conversation for debugging
    # print("\n=== Full Conversation Debug ===")
    # print(json.dumps([
    #     {k: v for k, v in msg.items() if k != 'content' or not any(
    #         isinstance(item, dict) and item.get('type') == 'image' 
    #         for item in (v if isinstance(v, list) else [])
    #     )} if msg.get('role') == 'user' else msg
    #     for msg in messages
    # ], indent=2, default=str))