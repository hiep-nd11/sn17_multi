#!/usr/bin/env python3
"""
Multi-View Image-to-3D Generation Service
Uses Qwen Edit to generate multiple views, then feeds into Trellis pipeline
"""

import gc
import argparse
import asyncio
import os
import logging
import time
from io import BytesIO
from typing import Optional, List, AsyncGenerator
from PIL import Image

import torch
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form
from fastapi.responses import StreamingResponse
import numpy as np
from scipy.spatial.transform import Rotation

from rmbg_birefnet import BackgroundRemover
from utils.gaussian_processor import GaussianProcessor
from trellis.representations.gaussian import Gaussian

from qwen_edit_loader import QwenEditLoader
from multiview_generator import MultiViewGenerator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# Set attention backend for optimal performance
os.environ['ATTN_BACKEND'] = 'flash-attn'

# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Multi-View Image-to-3D Generator API",
    version="1.0.0",
    description="Generates 3D models from single image using Qwen Edit + Trellis"
)

# ============================================================================
# Application State
# ============================================================================

class AppState:
    """Application state container"""
    def __init__(self):
        self.gaussian_processor: Optional[GaussianProcessor] = None
        self.rembg_model: Optional[BackgroundRemover] = None
        self.multiview_generator: Optional[MultiViewGenerator] = None
        self.is_busy: bool = False
        self.busy_flag_lock: asyncio.Lock = None
        self.config_args: Optional[argparse.Namespace] = None

# ============================================================================
# Helper Functions
# ============================================================================

def clean_vram() -> None:
    """Clean GPU VRAM"""
    gc.collect()
    torch.cuda.empty_cache()

def gaussian_to_ply_buffer(gaussian: Gaussian) -> BytesIO:
    """Convert Gaussian object to PLY format buffer with correct orientation"""
    # Create a copy to avoid modifying the original
    gaussian_copy = gaussian.copy()
    
    # Apply flip rotation to fix up/down orientation
    # Rotate 180 degrees around X-axis to flip top/bottom
    T_flip = np.array([0, 0, 0], dtype=np.float32)
    R_flip_obj = Rotation.from_euler('xyz', [180.0, 0.0, 0.0], degrees=True)
    R_flip = R_flip_obj.as_matrix().astype(np.float32)
    
    logger.info("Applying final orientation correction (flip top/bottom)...")
    gaussian_copy.transform_data(T_flip, R_flip)
    
    buffer = BytesIO()
    gaussian_copy.save_ply(buffer)
    buffer.seek(0)
    return buffer

async def process_multiview_to_3d(
    original_image: Image.Image,
    gaussian_processor: GaussianProcessor,
    rembg_model: BackgroundRemover,
    multiview_generator: MultiViewGenerator,
    cancel_check,
    seed: int = 0,
    num_views: int = 4
) -> BytesIO:
    """
    Process single image to 3D model using multi-view synthesis
    
    Args:
        original_image: Input PIL Image
        gaussian_processor: GaussianProcessor instance
        rembg_model: BackgroundRemover instance
        multiview_generator: MultiViewGenerator instance
        cancel_check: Async function to check cancellation
        seed: Random seed for generation
        
    Returns:
        BytesIO buffer containing PLY file
    """
    t_start = time.time()
    loop = asyncio.get_running_loop()
    
    # Step 1: Generate multiple views
    logger.info(f"Step 1: Generating {num_views} view(s)...")
    images = await loop.run_in_executor(
        None,
        multiview_generator.generate_views,
        original_image,
        True,  # generate_back_view (deprecated, kept for compatibility)
        512,  # image_size
        num_views  # number of views to generate
    )
    
    if await cancel_check():
        raise RuntimeError("Cancelled after multi-view generation")
    
    logger.info(f"Generated {len(images)} view(s)")
    
    # Step 2: Remove background from all images
    logger.info(f"Step 2: Removing background from {len(images)} image(s)...")
    rgba_images = []
    for idx, img in enumerate(images):
        if img.mode != "RGBA":
            img_rgba = await loop.run_in_executor(None, rembg_model, img)
            rgba_images.append(img_rgba)
            logger.info(f"  Background removed from image {idx + 1}/{len(images)}")
        else:
            rgba_images.append(img)
    
    if await cancel_check():
        raise RuntimeError("Cancelled after background removal")
    
    # Step 3: Generate 3D model
    logger.info(f"Step 3: Generating 3D from {len(rgba_images)} view(s)...")
    
    if len(rgba_images) == 1:
        # Single view pipeline
        logger.info("Using single-view pipeline")
        gaussians = await loop.run_in_executor(
            None,
            gaussian_processor.get_model_object,
            rgba_images,
            seed,
            True,  # preprocess_image
            {"steps": 30, "cfg_strength": 7.5},
            {"steps": 25, "cfg_strength": 3.0},
            [(0, 20, 0), (0, 70, 0), (15, 0, 0), (0, 0, 15)],
            True,   # rotate
            "",     # prompt
            "image" # task_type
        )
    else:
        # Multi-view pipeline
        logger.info("Using multi-view pipeline")
        gaussians = await loop.run_in_executor(
            None,
            gaussian_processor.get_model_object_from_mv,
            rgba_images,
            seed,
            True,  # preprocess_image
            {"steps": 30, "cfg_strength": 7.5},
            {"steps": 25, "cfg_strength": 3.0},
            [(0, 20, 0), (0, 45, 0), (0, 90, 0)],
            True   # rotate
        )
    
    if await cancel_check():
        clean_vram()
        raise RuntimeError("Cancelled after 3D generation")
    
    if not gaussians or len(gaussians) == 0:
        raise RuntimeError("No Gaussian objects generated")
    
    # Take the first gaussian
    best_gaussian = gaussians[0]
    logger.info(f"Generated Gaussian with {best_gaussian._xyz.shape[0]} points")
    
    # Convert to PLY
    buffer = gaussian_to_ply_buffer(best_gaussian)
    
    t_end = time.time()
    logger.info(f"Total processing time: {(t_end - t_start):.2f}s")
    
    clean_vram()
    return buffer

# ============================================================================
# API Endpoints
# ============================================================================

@app.post("/generate")
async def generate_model(
    request: Request,
    prompt_image_file: UploadFile = File(...),
    seed: int = Form(-1)
) -> StreamingResponse:
    """
    Generate 3D model from uploaded image using multi-view synthesis
    
    Args:
        prompt_image_file: Uploaded image file
        seed: Fixed generation seed number (for reproducibility)
        
    Returns:
        PLY file as StreamingResponse
    """
    endpoint_start_time = time.time()
    logger.info("="*80)
    logger.info(f"[START] /generate (Multi-View) - File: {prompt_image_file.filename}, Seed: {seed}")
    
    app_state: AppState = request.app.state.app_state
    busy_flag_lock = app_state.busy_flag_lock
    
    # Check if busy
    async with busy_flag_lock:
        if app_state.is_busy:
            logger.warning("Worker is busy. Rejecting request.")
            raise HTTPException(status_code=503, detail="Service is busy")
        app_state.is_busy = True
        logger.info("Request accepted. Worker marked as BUSY.")
    
    # Cancellation check
    async def check_cancelled() -> bool:
        return await request.is_disconnected()
    
    try:
        # Read image
        logger.info(f"Reading image file: {prompt_image_file.filename}")
        contents = await prompt_image_file.read()
        
        if await check_cancelled():
            raise HTTPException(status_code=499, detail="Client disconnected")
        
        try:
            prompt_image = Image.open(BytesIO(contents))
            logger.info(f"Image loaded: {prompt_image.size}, mode: {prompt_image.mode}")
        except Exception as e:
            logger.error(f"Failed to load image: {e}")
            raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")
        
        # Get components
        gaussian_processor = app_state.gaussian_processor
        rembg_model = app_state.rembg_model
        multiview_generator = app_state.multiview_generator
        
        if not gaussian_processor or not rembg_model or not multiview_generator:
            raise HTTPException(status_code=503, detail="Models not ready")
        
        # Process to 3D (using default num_views=4 internally)
        buffer = await process_multiview_to_3d(
            original_image=prompt_image,
            gaussian_processor=gaussian_processor,
            rembg_model=rembg_model,
            multiview_generator=multiview_generator,
            cancel_check=check_cancelled,
            seed=seed,
            num_views=4  # Fixed to 4 views for competition
        )
        
        if await check_cancelled():
            raise HTTPException(status_code=499, detail="Client disconnected")
        
        # Prepare streaming response with chunks for better timing
        buffer_size = len(buffer.getvalue())
        buffer.seek(0)
        
        async def generate_chunks() -> AsyncGenerator[bytes, None]:
            """Stream buffer in 1MB chunks"""
            chunk_size = 1024 * 1024  # 1 MB
            while chunk := buffer.read(chunk_size):
                yield chunk
        
        # Return result
        duration = time.time() - endpoint_start_time
        logger.info(f"[SUCCESS] Request completed in {duration:.2f}s")
        logger.info(f"Streaming {buffer_size} bytes in chunks")
        
        return StreamingResponse(
            generate_chunks(),
            media_type="application/octet-stream",
            headers={
                "Content-Length": str(buffer_size),
                "Content-Disposition": f"attachment; filename=model_mv_{int(time.time())}.ply",
                "X-Processing-Time": f"{duration:.2f}s"
            }
        )
    
    except HTTPException:
        raise
    
    except RuntimeError as e:
        error_msg = str(e)
        if "cancelled" in error_msg.lower():
            logger.warning(f"Request cancelled: {error_msg}")
            raise HTTPException(status_code=499, detail="Request cancelled")
        else:
            logger.error(f"Generation failed: {error_msg}")
            raise HTTPException(status_code=500, detail=error_msg)
    
    except Exception as e:
        logger.exception("Unexpected error occurred")
        is_disconnected = await check_cancelled()
        if is_disconnected:
            raise HTTPException(status_code=499, detail="Client disconnected")
        else:
            raise HTTPException(status_code=500, detail=f"Internal error: {type(e).__name__}")
    
    finally:
        # Release busy flag
        async with busy_flag_lock:
            if app_state.is_busy:
                app_state.is_busy = False
                logger.info("Worker marked as NOT BUSY.")
        
        clean_vram()
        logger.info("="*80)

@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint"""
    return {"status": "healthy"}

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Multi-View Image-to-3D Generator",
        "version": "1.0.0",
        "status": "running",
        "description": "Generates 3D models using Qwen Edit + Trellis"
    }

# ============================================================================
# Lifecycle Events
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    logger.info("="*80)
    logger.info("Starting Multi-View Image-to-3D Service...")
    
    args = get_args()
    
    # Initialize app state
    app_state = AppState()
    app_state.config_args = args
    app_state.busy_flag_lock = asyncio.Lock()
    app.state.app_state = app_state
    
    logger.info(f"Configuration: {vars(args)}")
    
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {device}")
        
        # Load Gaussian Processor
        logger.info("Loading Gaussian Processor...")
        app_state.gaussian_processor = GaussianProcessor()
        app_state.gaussian_processor.preload_model(args.model)
        logger.info("✓ Gaussian Processor loaded")
        
        # Load Background Remover
        logger.info("Loading Background Remover...")
        app_state.rembg_model = BackgroundRemover(device=str(device))
        logger.info("✓ Background Remover loaded")
        
        # Load Qwen Edit (optional)
        qwen_loader = None
        qwen_model_name_raw = getattr(args, 'qwen_edit_model', None)
        logger.info(f"Qwen Edit model argument: {repr(qwen_model_name_raw)}")
        qwen_model_name = qwen_model_name_raw.strip() if qwen_model_name_raw else None
        if qwen_model_name and qwen_model_name.lower() not in ('none', 'null', ''):
            try:
                logger.info(f"Loading Qwen Edit model: {qwen_model_name}")
                qwen_loader = QwenEditLoader(
                    model_name=qwen_model_name,
                    lora_path=args.qwen_lora_path,
                    lora_weight_name=args.qwen_lora_weight,
                    device=str(device)
                )
                qwen_loader.load_model()
                logger.info("✓ Qwen Edit loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load Qwen Edit model: {e}", exc_info=True)
                logger.warning("Multi-view generation will be disabled (single-view only)")
                qwen_loader = None
        else:
            logger.warning("Qwen Edit not configured, multi-view disabled")
        
        # Initialize MultiView Generator
        app_state.multiview_generator = MultiViewGenerator(qwen_loader)
        
        logger.info("✓ All models loaded successfully")
        logger.info(f"✓ Server ready on http://{args.host}:{args.port}")
        logger.info(f"✓ Multi-view: {'enabled' if qwen_loader else 'disabled (single-view only)'}")
        logger.info("="*80)
        
    except Exception as e:
        logger.exception("Failed to load models")
        raise RuntimeError("Startup failed") from e

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("="*80)
    logger.info("Shutting down service...")
    
    app_state: AppState = app.state.app_state
    
    if app_state.gaussian_processor:
        app_state.gaussian_processor.unload_model()
    
    if app_state.rembg_model:
        del app_state.rembg_model
    
    if app_state.multiview_generator and app_state.multiview_generator.qwen_loader:
        app_state.multiview_generator.qwen_loader.unload_model()
    
    clean_vram()
    logger.info("✓ Cleanup completed")
    logger.info("="*80)

# ============================================================================
# Command Line Arguments
# ============================================================================

def get_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Multi-View Image-to-3D Generation Server"
    )
    
    parser.add_argument("--port", type=int, default=10006, help="Server port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--model", type=str, default="Stable-X/trellis-vggt-v0-2", 
                        help="Trellis model ID")
    parser.add_argument("--qwen-edit-model", type=str, default="Qwen/Qwen-Image-Edit-2509",
                        help="Qwen Edit model (e.g., Qwen/Qwen-Image-Edit-2509)")
    parser.add_argument("--qwen-lora-path", type=str, default="lightx2v/Qwen-Image-Lightning",
                        help="Qwen LoRA path (e.g., lightx2v/Qwen-Image-Lightning)")
    parser.add_argument("--qwen-lora-weight", type=str, default=None,
                        help="Qwen LoRA weight filename")
    parser.add_argument("--num-views", type=int, default=4,
                        help="Number of views to generate (1-4, default: 4)")
    
    return parser.parse_args()

# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    args = get_args()
    
    logger.info(f"Starting server on http://{args.host}:{args.port}")
    logger.info(f"Trellis: {args.model}")
    logger.info(f"Qwen Edit: {args.qwen_edit_model or '(disabled)'}")
    
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_keep_alive=300,
        log_level="info"
    )

