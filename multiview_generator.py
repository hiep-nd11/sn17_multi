#!/usr/bin/env python3
"""
Multi-View Image Generator
Generates multiple views from a single image for 3D reconstruction
"""

import logging
import time
from typing import List, Optional
from PIL import Image

from qwen_edit_loader import QwenEditLoader

logger = logging.getLogger(__name__)


class MultiViewGenerator:
    """Generates multiple views from a single input image"""
    
    def __init__(self, qwen_loader: Optional[QwenEditLoader] = None):
        """
        Initialize Multi-View Generator
        
        Args:
            qwen_loader: QwenEditLoader instance (None to disable multi-view)
        """
        self.qwen_loader = qwen_loader
    
    def generate_views(
        self,
        original_image: Image.Image,
        generate_back_view: bool = True,
        image_size: int = 512,
        num_views: int = 2
    ) -> List[Image.Image]:
        """
        Generate multiple views from a single image
        
        Args:
            original_image: Input PIL Image
            generate_back_view: Whether to generate back-view (deprecated, use num_views instead)
            image_size: Size for generated images
            num_views: Number of views to generate (1 = original only, 2 = front + back, 
                      4 = front + back + left + right, etc.)
            
        Returns:
            List of PIL Images [original, back_view, left_view, right_view, ...]
        """
        images = [original_image]
        
        if not self.qwen_loader:
            logger.info("Multi-view generation disabled, using single view only")
            return images
        
        if num_views <= 1:
            logger.info("num_views <= 1, returning original image only")
            return images
        
        # Define view prompts
        view_prompts = {
            "back": (
                "Generate the back view of the subject(s) in the original image. "
                "Ensure realistic lighting and consistent perspective with the original image. "
                "Keep original ratio objects"
            ),
            "left": (
                "Generate the left side view of the subject(s) in the original image. "
                "Ensure realistic lighting and consistent perspective with the original image. "
                "Keep original ratio objects"
            ),
            "right": (
                "Generate the right side view of the subject(s) in the original image. "
                "Ensure realistic lighting and consistent perspective with the original image. "
                "Keep original ratio objects"
            ),
        }
        
        # Generate views based on num_views
        views_to_generate = []
        if num_views >= 2:
            views_to_generate.append(("back", view_prompts["back"]))
        if num_views >= 3:
            views_to_generate.append(("left", view_prompts["left"]))
        if num_views >= 4:
            views_to_generate.append(("right", view_prompts["right"]))
        
        for view_name, view_prompt in views_to_generate:
            try:
                logger.info(f"Generating {view_name}-view using Qwen Edit...")
                t0 = time.time()
                
                # Generate view
                generated_view = self.qwen_loader.edit_image(
                    prompt_image=original_image,
                    edit_prompt=view_prompt,
                    width=image_size,
                    height=image_size,
                    num_inference_steps=4,  # Lightning LoRA uses 4 steps
                    seed=0
                )
                
                t1 = time.time()
                logger.info(f"{view_name.capitalize()}-view generated in {t1 - t0:.2f}s")
                
                # Convert RGBA to RGB with white background if needed
                if generated_view.mode == "RGBA":
                    white_bg = Image.new("RGBA", generated_view.size, (255, 255, 255, 255))
                    generated_view = Image.alpha_composite(white_bg, generated_view.convert("RGBA"))
                    generated_view = generated_view.convert("RGB")
                
                images.append(generated_view)
                
            except Exception as e:
                logger.error(f"Error generating {view_name}-view: {e}", exc_info=True)
                logger.warning(f"Skipping {view_name}-view, continuing with available views")
        
        logger.info(f"Total views generated: {len(images)}")
        return images

