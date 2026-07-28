"""
Video Generator module for Hunyuan Video Studio.

Handles the actual video generation process with progress tracking.
"""

import os
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable, Dict, Any, List, Tuple
import torch
import numpy as np
from PIL import Image
import imageio

from config import PATH_CONFIG, GENERATION_CONFIG
from logger import get_logger
from gpu_monitor import get_gpu_monitor
from model_loader import get_pipeline_loader


class VideoGenerator:
    """Generate videos from text prompts using HunyuanVideo model."""
    
    def __init__(self):
        """Initialize the video generator."""
        self.logger = get_logger(PATH_CONFIG.LOG_FILE)
        self.gpu_monitor = get_gpu_monitor()
        self.pipeline_loader = get_pipeline_loader()
        self._is_generating = False
        self._generation_cancelled = False
    
    def is_generating(self) -> bool:
        """Check if currently generating."""
        return self._is_generating
    
    def cancel_generation(self) -> None:
        """Request cancellation of current generation."""
        self._generation_cancelled = True
    
    def generate_video(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        resolution: Tuple[int, int] = (1280, 720),
        duration: int = 5,
        fps: int = 24,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None,
        scheduler: str = "DPMSolverMultistepScheduler",
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> Dict[str, Any]:
        """
        Generate a video from a text prompt.
        
        Args:
            prompt: Text description of the video to generate.
            negative_prompt: Text describing what to avoid.
            resolution: Tuple of (width, height).
            duration: Duration in seconds.
            fps: Frames per second.
            num_inference_steps: Number of denoising steps.
            guidance_scale: CFG scale for classifier-free guidance.
            seed: Random seed for reproducibility.
            scheduler: Scheduler to use for inference.
            progress_callback: Callback function(status, progress) for updates.
        
        Returns:
            Dictionary containing generation results and metadata.
        """
        result = {
            "success": False,
            "video_path": None,
            "error": None,
            "metadata": {},
        }
        
        self._is_generating = True
        self._generation_cancelled = False
        
        try:
            # Check if pipeline is loaded
            if not self.pipeline_loader.is_loaded():
                error_msg = "Pipeline not loaded. Please load the model first."
                self.logger.error(error_msg)
                result["error"] = error_msg
                return result
            
            pipeline = self.pipeline_loader.get_pipeline()
            
            if progress_callback:
                progress_callback("Preparing generation parameters...", 0.02)
            
            # Calculate number of frames
            num_frames = duration * fps
            
            # Set random seed
            if seed is None:
                seed = int(torch.randint(0, 2**32 - 1, (1,)).item())
            
            # Set up generator
            generator = torch.Generator(device=self.pipeline_loader.device)
            if seed is not None:
                generator.manual_seed(seed)
            
            if progress_callback:
                progress_callback(f"Starting generation (seed: {seed})...", 0.05)
            
            start_time = time.time()
            
            # Configure scheduler if needed
            if scheduler != "DPMSolverMultistepScheduler":
                try:
                    self._set_scheduler(pipeline, scheduler)
                except Exception as e:
                    self.logger.warning(f"Could not set scheduler: {e}")
            
            # Generate video frames
            if progress_callback:
                progress_callback("Sampling frames...", 0.1)
            
            output = pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt or "",
                height=resolution[1],
                width=resolution[0],
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                callback_on_step_end=self._create_callback(
                    num_inference_steps, progress_callback
                ),
            )
            
            # Check for cancellation
            if self._generation_cancelled:
                result["error"] = "Generation cancelled by user"
                return result
            
            if progress_callback:
                progress_callback("Processing frames...", 0.85)
            
            # Get video frames
            video_frames = output.frames[0]  # HunyuanVideo returns list of frame arrays
            
            if progress_callback:
                progress_callback("Encoding video...", 0.90)
            
            # Save video
            video_path = self._save_video(
                video_frames,
                fps=fps,
                output_dir=PATH_CONFIG.VIDEOS_DIR,
            )
            
            generation_time = time.time() - start_time
            
            if progress_callback:
                progress_callback("Finalizing...", 0.98)
            
            # Get GPU memory usage
            vram_used = self.gpu_monitor.get_vram_usage_gb()
            
            # Log generation
            self.logger.generation_log(
                prompt=prompt,
                negative_prompt=negative_prompt or "",
                resolution=resolution,
                duration=duration,
                fps=fps,
                steps=num_inference_steps,
                cfg_scale=guidance_scale,
                seed=seed,
                scheduler=scheduler,
                generation_time=generation_time,
                output_path=str(video_path),
                gpu_memory_used=vram_used,
            )
            
            result["success"] = True
            result["video_path"] = str(video_path)
            result["metadata"] = {
                "prompt": prompt,
                "negative_prompt": negative_prompt or "",
                "resolution": resolution,
                "duration": duration,
                "fps": fps,
                "num_frames": num_frames,
                "steps": num_inference_steps,
                "cfg_scale": guidance_scale,
                "seed": seed,
                "scheduler": scheduler,
                "generation_time": generation_time,
                "output_path": str(video_path),
            }
            
            if progress_callback:
                progress_callback(f"Generation complete! ({generation_time:.1f}s)", 1.0)
            
            self.logger.info(f"Video generated successfully: {video_path}")
            
        except torch.cuda.OutOfMemoryError as e:
            error_msg = "GPU out of memory. Try reducing resolution or duration."
            self.logger.error(error_msg)
            result["error"] = error_msg
            self.gpu_monitor.clear_cache()
            
        except Exception as e:
            error_msg = f"Generation failed: {str(e)}"
            self.logger.error(error_msg)
            result["error"] = error_msg
        
        finally:
            self._is_generating = False
        
        return result
    
    def _set_scheduler(self, pipeline, scheduler_name: str) -> None:
        """Set the scheduler for the pipeline."""
        from diffusers import (
            DPMSolverMultistepScheduler,
            EulerDiscreteScheduler,
            EulerAncestralDiscreteScheduler,
            DDIMScheduler,
            PNDMScheduler,
        )
        
        scheduler_classes = {
            "DPMSolverMultistepScheduler": DPMSolverMultistepScheduler,
            "EulerDiscreteScheduler": EulerDiscreteScheduler,
            "EulerAncestralDiscreteScheduler": EulerAncestralDiscreteScheduler,
            "DDIMScheduler": DDIMScheduler,
            "PNDMScheduler": PNDMScheduler,
        }
        
        if scheduler_name in scheduler_classes:
            scheduler_class = scheduler_classes[scheduler_name]
            pipeline.scheduler = scheduler_class.from_config(pipeline.scheduler.config)
    
    def _create_callback(
        self,
        total_steps: int,
        progress_callback: Optional[Callable[[str, float], None]],
    ):
        """Create a callback function for step progress."""
        def callback(step: int, timesteps: torch.Tensor, latents: torch.Tensor):
            if self._generation_cancelled:
                raise KeyboardInterrupt("Generation cancelled")
            
            if progress_callback:
                progress = 0.1 + (step / total_steps) * 0.75  # Map to 0.1-0.85 range
                status = f"Frame {step} / {total_steps}"
                progress_callback(status, progress)
        
        return callback
    
    def _save_video(
        self,
        frames: List[np.ndarray],
        fps: int,
        output_dir: Path,
    ) -> Path:
        """
        Save video frames to MP4 file.
        
        Args:
            frames: List of frame arrays (HWC format).
            fps: Frames per second.
            output_dir: Directory to save the video.
        
        Returns:
            Path to saved video file.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"video_{timestamp}.mp4"
        output_path = output_dir / filename
        
        # Ensure output directory exists
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert frames to proper format and save
        writer = imageio.get_writer(
            str(output_path),
            fps=fps,
            codec='libx264',
            quality=8,
        )
        
        for frame in frames:
            # Ensure frame is in proper format (HWC, uint8)
            if isinstance(frame, torch.Tensor):
                frame = frame.cpu().numpy()
            
            if frame.dtype == np.float32 or frame.dtype == np.float64:
                frame = (frame * 255).astype(np.uint8)
            
            # Handle different frame shapes
            if len(frame.shape) == 2:  # Grayscale
                frame = np.stack([frame] * 3, axis=-1)
            elif len(frame.shape) == 3 and frame.shape[0] == 3:  # CHW format
                frame = np.transpose(frame, (1, 2, 0))
            
            writer.append_data(frame)
        
        writer.close()
        
        return output_path
    
    def get_available_resolutions(self) -> Dict[str, Tuple[int, int]]:
        """Get available resolution options."""
        return GENERATION_CONFIG.RESOLUTIONS
    
    def get_default_settings(self) -> Dict[str, Any]:
        """Get default generation settings."""
        return {
            "resolution": GENERATION_CONFIG.DEFAULT_RESOLUTION,
            "duration": GENERATION_CONFIG.DEFAULT_DURATION,
            "fps": GENERATION_CONFIG.DEFAULT_FPS,
            "steps": GENERATION_CONFIG.DEFAULT_STEPS,
            "cfg_scale": GENERATION_CONFIG.DEFAULT_CFG,
            "scheduler": GENERATION_CONFIG.DEFAULT_SCHEDULER,
        }


# Global generator instance
_generator: Optional[VideoGenerator] = None


def get_video_generator() -> VideoGenerator:
    """Get or create the global video generator instance."""
    global _generator
    if _generator is None:
        _generator = VideoGenerator()
    return _generator
