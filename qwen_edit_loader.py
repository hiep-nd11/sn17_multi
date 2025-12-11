#!/usr/bin/env python3
"""
Qwen Edit Model Loader
Loads and manages Qwen Image Edit pipeline for multi-view generation
Adapted from workers/sana_ft_higen3d_dual/t2i_qwen_edit.py
"""

import math
import logging
import os
import time
from typing import Optional

import torch
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
from diffusers.models import QwenImageTransformer2DModel

logger = logging.getLogger(__name__)

# Enable HF transfer for faster downloads
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HUB_DISABLE_EXPERIMENTAL_WARNING", "1")


class QwenEditLoader:
    """Manages loading and inference of Qwen Edit model"""
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen-Image-Edit-2509",
        lora_path: Optional[str] = None,
        lora_weight_name: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Initialize Qwen Edit Loader
        
        Args:
            model_name: Hugging Face model ID for Qwen Edit
            lora_path: Path to LoRA weights (optional)
            lora_weight_name: LoRA weight filename (optional)
            device: Device to load model on ('cuda' or 'cpu')
        """
        self.model_name = model_name
        self.lora_path = lora_path
        self.lora_weight_name = lora_weight_name
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16
        self.pipe: Optional[QwenImageEditPlusPipeline] = None
        
    def _load_with_retry(self, load_func, *args, max_retries=3, retry_delay=5, **kwargs):
        """
        Load model with retry logic for network errors
        
        Args:
            load_func: Function to call for loading
            *args: Positional arguments for load_func
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds
            **kwargs: Keyword arguments for load_func
            
        Returns:
            Result from load_func
        """
        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                return load_func(*args, **kwargs)
            except (RuntimeError, ConnectionError, TimeoutError) as e:
                last_error = e
                error_msg = str(e).lower()
                # Check if it's a network/download error
                if any(keyword in error_msg for keyword in ['cas service', 'decoding response', 'connection', 'timeout', 'network']):
                    if attempt < max_retries:
                        wait_time = retry_delay * (2 ** (attempt - 1))  # Exponential backoff
                        logger.warning(f"  Download failed (attempt {attempt}/{max_retries}): {e}")
                        logger.info(f"  Retrying in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        logger.error(f"  Failed after {max_retries} attempts")
                else:
                    # Not a network error, re-raise immediately
                    raise
            except Exception as e:
                # Other errors, don't retry
                logger.error(f"  Non-retryable error: {e}")
                raise
        
        # If we get here, all retries failed
        raise RuntimeError(f"Failed to load after {max_retries} attempts: {last_error}") from last_error
    
    def load_model(self) -> QwenImageEditPlusPipeline:
        """
        Load Qwen Edit pipeline with Lightning scheduler
        
        Returns:
            Loaded QwenImageEditPlusPipeline
        """
        logger.info(f"Loading Qwen Edit model: {self.model_name}")
        
        # Scheduler configuration for Lightning (from t2i_qwen_edit.py)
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
        
        # Load transformer model with retry
        logger.info("  Loading transformer...")
        transformer = self._load_with_retry(
            QwenImageTransformer2DModel.from_pretrained,
            self.model_name,
            subfolder="transformer",
            torch_dtype=self.dtype,
            max_retries=3,
            retry_delay=5
        )
        
        # Load pipeline with retry
        logger.info("  Loading pipeline...")
        self.pipe = self._load_with_retry(
            QwenImageEditPlusPipeline.from_pretrained,
            self.model_name,
            scheduler=scheduler,
            torch_dtype=self.dtype,
            transformer=transformer,
            max_retries=3,
            retry_delay=5
        )
        self.pipe = self.pipe.to(self.device)
        
        # Load LoRA weights if specified
        if self.lora_path and self.lora_weight_name:
            logger.info(f"  Loading LoRA weights: {self.lora_weight_name}")
            try:
                self.pipe.load_lora_weights(
                    self.lora_path,
                    weight_name=self.lora_weight_name
                )
                self.pipe.fuse_lora()
                logger.info("  LoRA weights fused")
            except Exception as e:
                logger.warning(f"  Failed to load LoRA weights: {e}")
                logger.warning("  Continuing without LoRA weights")
        
        logger.info("✓ Qwen Edit model loaded successfully")
        return self.pipe
    
    def edit_image(
        self,
        prompt_image: Image.Image,
        edit_prompt: str,
        width: int = 512,
        height: int = 512,
        num_inference_steps: int = 4,
        seed: int = 0
    ) -> Image.Image:
        """
        Edit an image using Qwen Edit pipeline (from t2i_qwen_edit.py)
        
        Args:
            prompt_image: Input PIL Image
            edit_prompt: Edit instruction
            width: Output width
            height: Output height
            num_inference_steps: Number of inference steps
            seed: Random seed
            
        Returns:
            Edited PIL Image
        """
        if self.pipe is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Convert to RGB if needed
        if prompt_image.mode != "RGB":
            prompt_image = prompt_image.convert("RGB")
        
        with torch.inference_mode():
            kwargs = dict(
                image=[prompt_image],
                prompt=edit_prompt,
                width=width,
                height=height,
                generator=torch.Generator(device=self.device).manual_seed(seed),
                true_cfg_scale=1.0,
                negative_prompt=" ",
                num_inference_steps=num_inference_steps,
                num_images_per_prompt=1,
            )
            image = self.pipe(**kwargs).images[0]
            return image
    
    def unload_model(self):
        """Unload model and free memory"""
        if self.pipe:
            del self.pipe
            self.pipe = None
            torch.cuda.empty_cache()
            logger.info("Qwen Edit model unloaded")

