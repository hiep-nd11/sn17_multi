import torch
import threading
from datetime import datetime
import re
import random
import time
import base64
import asyncio
import gc
import argparse
from fastapi import FastAPI, HTTPException, File, UploadFile, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from io import BytesIO
from PIL import Image
from typing import Optional

from diffusers import (
    DiffusionPipeline,
    FlowMatchEulerDiscreteScheduler,
    QwenImageEditPipeline,
    QwenImageEditPlusPipeline,
)
from diffusers.models import QwenImageTransformer2DModel
import math
import os
import re
from pathlib import Path
from PIL import Image

# --------- Argument Parser ---------
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="Qwen/Qwen-Image-Edit-2509")
parser.add_argument("--lora_path", type=str, default=None)
parser.add_argument("--lora_weight_name", type=str, default=None)
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--save_images", type=int, default=1)
args = parser.parse_args()

# --------- Global Variables ---------
pipe: Optional[QwenImageEditPlusPipeline] = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16
# Scheduler configuration for Lightning
scheduler_config = {
    "base_image_seq_len": 256,
    "base_shift": math.log(3),
    "invert_sigmas": False,
    "max_image_seq_len": 8192,
    "max_shift": math.log(3),
    "num_train_timesteps": 1000,
    "shift": 1.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}
scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler_config)
transformer = QwenImageTransformer2DModel.from_pretrained(
    args.model, subfolder="transformer", torch_dtype=dtype
)
pipe = QwenImageEditPlusPipeline.from_pretrained(args.model, 
                                                 scheduler=scheduler,
                                                 torch_dtype=dtype,
                                                 transformer=transformer).to(device)
pipe.load_lora_weights( args.lora_path, weight_name=args.lora_weight_name)
pipe.fuse_lora()


# --------- FastAPI Setup ---------
app = FastAPI(title="Qwen Image Edit API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PromptRequest(BaseModel):
    prompt_image: str
    edit_flows: list[str] = []
    return_all: int = 0


class ImageResponse(BaseModel):
    base64_images: list[str]


def extract_steps_from_lora() -> int | None:
    match = re.search(r"(\d+)steps", args.lora_weight_name)
    if match:
        return int(match.group(1))
    return None


def sanitize_filename(text: str) -> str:
    text = text.strip().lower()[:200]
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^a-zA-Z0-9_\-]", "", text)
    text = re.sub(r"_", " ", text)
    return text

def edit_image(prompt_image: Image.Image, edit_flow: str, size: int = 512) -> Image.Image:
    with torch.inference_mode():
        kwargs = dict(
            image=[prompt_image],
            prompt=edit_flow,
            width=size,
            height=size,
            generator=torch.Generator(device=device).manual_seed(0),
            true_cfg_scale=1.0,
            negative_prompt=" ",
            num_inference_steps=extract_steps_from_lora(),
            num_images_per_prompt=1,
        )
        image = pipe(**kwargs).images[0]
        return image

def edit_image_by_flows(req: PromptRequest, size: int = 512, return_base64: bool = True):
    print("="*100)
    print(f"[EDITED PROMPT] {req.edit_flows}")
    t0 = time.time()
    pil_image = Image.open(BytesIO(base64.b64decode(req.prompt_image)))
    pil_image = pil_image.convert("RGB")
    images = [pil_image]
    for edit_flow in req.edit_flows:
        new_image = edit_image(images[-1], edit_flow, size)
        images.append(new_image)

    base64_images = []
    for image in images:
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        base64_images.append(img_base64)

    process_time = time.time() - t0
    print(f"Request handled in {process_time:.2f} seconds")

    if return_base64:
        if req.return_all:
            return ImageResponse(base64_images=base64_images)
        else:
            return ImageResponse(base64_images=[base64_images[-1]])
    else:
        return images

lock = threading.Lock()
@app.post("/edit", response_model=ImageResponse)
async def edit_image_endpoint(req: PromptRequest, size: int = 512):
    with lock:
        if pipe is None:
            raise RuntimeError("Model not initialized. Please restart the server.")
        try:
            return edit_image_by_flows(req, size)
        except Exception as e:
            print(f"Error: {e}")
            return HTTPException(status_code=500, detail=str(e))

@app.post("/test_edit")
async def test_edit(prompt_image: UploadFile = File(...), edit_flows: list[str] = Query(...), size: int = 512):
    with lock:
        if pipe is None:
            raise RuntimeError("Model not initialized. Please restart the server.")
        try:
            # convert prompt image to base64
            prompt_image_base64 = base64.b64encode(await prompt_image.read()).decode("utf-8")
            req = PromptRequest(prompt_image=prompt_image_base64, edit_flows=edit_flows)
            images = edit_image_by_flows(req, size, return_base64=False)

            merged_image = Image.new("RGB", (512 * len(images), 512))
            for i, image in enumerate(images):
                image.save(f"/root/save_t2i/test/image_{i}.png")
                merged_image.paste(image.convert("RGB").resize((512, 512)), (i * 512, 0))

            buffered = BytesIO()
            merged_image.save(buffered, format="PNG")
            buffered.seek(0)
            return StreamingResponse(buffered, media_type="image/png")

        except Exception as e:
            print(f"Error: {e}")
            return HTTPException(status_code=500, detail=str(e))

@app.get("/", response_model=str)
async def root() -> str:
    return "Qwen Image Edit Server is running on port " + str(args.port)


if __name__ == "__main__":
    import uvicorn
    print(f"Starting server at {args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
