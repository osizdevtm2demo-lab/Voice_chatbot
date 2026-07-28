"""
Configuration module for Hunyuan Video Studio.

This module contains all configuration constants and settings for the application.
"""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field


@dataclass
class PathConfig:
    """Path configuration for the application."""
    
    # Base directory
    BASE_DIR: Path = Path(__file__).parent
    
    # Model directories
    MODELS_DIR: Path = BASE_DIR / "models"
    MODEL_NAME: str = "HunyuanVideo-1.5"
    MODEL_PATH: Path = field(init=False)
    
    # Output directories
    OUTPUTS_DIR: Path = BASE_DIR / "outputs"
    VIDEOS_DIR: Path = field(init=False)
    IMAGES_DIR: Path = field(init=False)
    
    # Other directories
    LOGS_DIR: Path = BASE_DIR / "logs"
    CACHE_DIR: Path = BASE_DIR / "cache"
    
    # Log file
    LOG_FILE: Path = field(init=False)
    
    def __post_init__(self):
        self.MODEL_PATH = self.MODELS_DIR / self.MODEL_NAME
        self.VIDEOS_DIR = self.OUTPUTS_DIR / "videos"
        self.IMAGES_DIR = self.OUTPUTS_DIR / "images"
        self.LOG_FILE = self.LOGS_DIR / "application.log"
        
        # Create directories if they don't exist
        for directory in [
            self.MODELS_DIR,
            self.OUTPUTS_DIR,
            self.VIDEOS_DIR,
            self.IMAGES_DIR,
            self.LOGS_DIR,
            self.CACHE_DIR,
        ]:
            directory.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:
    """Model configuration."""
    
    # Hugging Face model ID
    MODEL_ID: str = "tencent/HunyuanVideo-1.5"
    
    # Model revision (use latest stable)
    REVISION: Optional[str] = None
    
    # Data types for optimization
    DTYPE: str = "float16"  # Options: float16, bfloat16, float32
    
    # Device configuration
    DEVICE: str = "cuda"  # Will be auto-detected
    
    # Memory optimization settings
    ENABLE_VAE_TILING: bool = True
    ENABLE_VAE_SLICING: bool = True
    ENABLE_ATTENTION_SLICING: bool = True
    ENABLE_XFORMERS: bool = True
    ENABLE_CPU_OFFLOAD: bool = False  # Enable if VRAM is limited
    ENABLE_SEQUENTIAL_CPU_OFFLOAD: bool = False  # More aggressive offloading


@dataclass
class GenerationConfig:
    """Default generation configuration."""
    
    # Resolution options (width x height)
    RESOLUTIONS: dict = field(default_factory=lambda: {
        "512×512": (512, 512),
        "720p": (1280, 720),
        "768×768": (768, 768),
        "1024×576": (1024, 576),
    })
    DEFAULT_RESOLUTION: str = "720p"
    
    # Duration settings (in seconds)
    MIN_DURATION: int = 2
    MAX_DURATION: int = 20
    DEFAULT_DURATION: int = 5
    
    # FPS settings
    MIN_FPS: int = 8
    MAX_FPS: int = 30
    DEFAULT_FPS: int = 24
    
    # Inference steps
    MIN_STEPS: int = 10
    MAX_STEPS: int = 100
    DEFAULT_STEPS: int = 50
    
    # CFG Scale
    MIN_CFG: float = 1.0
    MAX_CFG: float = 15.0
    DEFAULT_CFG: float = 7.5
    
    # Seed
    DEFAULT_SEED: Optional[int] = None  # None = random
    
    # Scheduler options
    SCHEDULERS: list = field(default_factory=lambda: [
        "DPMSolverMultistepScheduler",
        "EulerDiscreteScheduler",
        "EulerAncestralDiscreteScheduler",
        "DDIMScheduler",
        "PNDMScheduler",
    ])
    DEFAULT_SCHEDULER: str = "DPMSolverMultistepScheduler"


@dataclass
class AdvancedConfig:
    """Advanced generation settings."""
    
    # Motion strength (if supported by model)
    MOTION_STRENGTH: float = 1.0
    
    # Batch size (keep low for video generation)
    BATCH_SIZE: int = 1
    
    # Noise strength
    NOISE_STRENGTH: float = 1.0
    
    # Frame interpolation (post-processing)
    ENABLE_FRAME_INTERPOLATION: bool = False
    
    # Upscaling (post-processing)
    ENABLE_UPSCALING: bool = False
    UPSCALE_FACTOR: int = 2
    
    # Temporal consistency
    TEMPORAL_CONSISTENCY: bool = True


@dataclass
class PromptConfig:
    """Prompt enhancement configuration."""
    
    # Default positive prompt additions
    POSITIVE_PROMPT_ADDITIONS: list = field(default_factory=lambda: [
        "masterpiece",
        "best quality",
        "highly detailed",
        "cinematic lighting",
        "8K",
        "HDR",
    ])
    
    # Default negative prompt
    NEGATIVE_PROMPT: str = """blurry, low quality, low resolution, extra limbs, deformed, 
watermark, logo, cropped, text, artifacts, duplicate objects, 
poor lighting, distorted face, bad anatomy, ugly, disfigured, 
mutated hands, missing fingers, extra digits, fewer digits, 
worst quality, low res, jpeg artifacts, signature, watermark, 
username, out of frame, cut off, poorly drawn hands, 
poorly drawn face, mutation, deformed, extra limbs, extra legs, 
extra arms, disconnected limbs, fused fingers, too many fingers, 
long neck, cartoon, anime, sketch, 3d, cgi, rendering, game, 
painting, drawing, illustration"""


# Global configuration instance
PATH_CONFIG = PathConfig()
MODEL_CONFIG = ModelConfig()
GENERATION_CONFIG = GenerationConfig()
ADVANCED_CONFIG = AdvancedConfig()
PROMPT_CONFIG = PromptConfig()


def get_hf_token() -> Optional[str]:
    """Get Hugging Face token from environment variable."""
    return os.environ.get("HF_TOKEN")


def get_cuda_version() -> Optional[str]:
    """Get CUDA version if available."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.version.cuda
    except ImportError:
        pass
    return None


def get_torch_version() -> str:
    """Get PyTorch version."""
    try:
        import torch
        return torch.__version__
    except ImportError:
        return "unknown"


def get_gpu_name() -> Optional[str]:
    """Get GPU name if available."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return None


def get_vram_total() -> Optional[float]:
    """Get total VRAM in GB."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except ImportError:
        pass
    return None
