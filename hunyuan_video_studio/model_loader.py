"""
Model Loader module for Hunyuan Video Studio.

Handles automatic model downloading and loading from Hugging Face.
"""

import os
from pathlib import Path
from typing import Optional, Callable, Dict, Any
from huggingface_hub import hf_hub_download, snapshot_download, login
from huggingface_hub.utils import RepositoryNotFoundError, RevisionNotFoundError
import torch

from config import PATH_CONFIG, MODEL_CONFIG, get_hf_token
from logger import get_logger


class ModelLoader:
    """Handle model downloading and loading from Hugging Face."""
    
    def __init__(self, model_path: Optional[Path] = None):
        """
        Initialize the model loader.
        
        Args:
            model_path: Custom path for model storage. Uses default if None.
        """
        self.model_path = model_path or PATH_CONFIG.MODEL_PATH
        self.model_id = MODEL_CONFIG.MODEL_ID
        self.logger = get_logger(PATH_CONFIG.LOG_FILE)
        self.hf_token = get_hf_token()
    
    def check_model_exists(self) -> bool:
        """
        Check if the model exists locally.
        
        Returns:
            True if model files exist, False otherwise.
        """
        if not self.model_path.exists():
            return False
        
        # Check for essential model files
        essential_files = [
            "model_index.json",
            "scheduler/scheduler_config.json",
        ]
        
        for file_pattern in essential_files:
            full_path = self.model_path / file_pattern
            if not full_path.exists():
                # Also check without subdirectory
                simple_name = Path(file_pattern).name
                if not (self.model_path / simple_name).exists():
                    return False
        
        return True
    
    def download_model(
        self,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> bool:
        """
        Download the model from Hugging Face.
        
        Args:
            progress_callback: Optional callback function(status, progress) for updates.
        
        Returns:
            True if download successful, False otherwise.
        """
        try:
            self.logger.info(f"Starting model download: {self.model_id}")
            
            if progress_callback:
                progress_callback("Authenticating with Hugging Face...", 0.0)
            
            # Login with token if available
            if self.hf_token:
                login(token=self.hf_token)
            
            if progress_callback:
                progress_callback("Downloading model files...", 0.1)
            
            # Create model directory
            self.model_path.mkdir(parents=True, exist_ok=True)
            
            # Download the entire repository
            # Using snapshot_download for complete model
            downloaded_path = snapshot_download(
                repo_id=self.model_id,
                local_dir=str(self.model_path),
                local_dir_use_symlinks=False,
                resume_download=True,
                token=self.hf_token,
                revision=MODEL_CONFIG.REVISION,
            )
            
            self.logger.info(f"Model downloaded successfully to: {downloaded_path}")
            
            if progress_callback:
                progress_callback("Model download complete!", 1.0)
            
            return True
            
        except RepositoryNotFoundError:
            error_msg = f"Model repository not found: {self.model_id}"
            self.logger.error(error_msg)
            if progress_callback:
                progress_callback(f"Error: {error_msg}", 0.0)
            return False
            
        except RevisionNotFoundError:
            error_msg = f"Model revision not found: {MODEL_CONFIG.REVISION}"
            self.logger.error(error_msg)
            if progress_callback:
                progress_callback(f"Error: {error_msg}", 0.0)
            return False
            
        except Exception as e:
            error_msg = f"Download failed: {str(e)}"
            self.logger.error(error_msg)
            if progress_callback:
                progress_callback(f"Error: {error_msg}", 0.0)
            return False
    
    def ensure_model_available(
        self,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> bool:
        """
        Ensure model is available, download if necessary.
        
        Args:
            progress_callback: Optional callback for progress updates.
        
        Returns:
            True if model is available, False otherwise.
        """
        if self.check_model_exists():
            self.logger.info("Model already exists locally")
            if progress_callback:
                progress_callback("Model loaded from cache", 1.0)
            return True
        
        self.logger.info("Model not found locally, initiating download...")
        return self.download_model(progress_callback)
    
    def get_model_path(self) -> Path:
        """Get the model path."""
        return self.model_path


class PipelineLoader:
    """Load and configure the diffusion pipeline."""
    
    def __init__(self, model_loader: Optional[ModelLoader] = None):
        """
        Initialize pipeline loader.
        
        Args:
            model_loader: Optional ModelLoader instance.
        """
        self.model_loader = model_loader or ModelLoader()
        self.logger = get_logger(PATH_CONFIG.LOG_FILE)
        self.pipeline = None
        self.device = "cpu"
        self.dtype = torch.float32
    
    def detect_device(self) -> str:
        """
        Detect the best available device.
        
        Returns:
            Device string ('cuda', 'mps', or 'cpu').
        """
        if torch.cuda.is_available():
            self.device = "cuda"
            self.logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = "mps"
            self.logger.info("MPS (Apple Silicon) available")
        else:
            self.device = "cpu"
            self.logger.info("Using CPU (GPU not available)")
        
        return self.device
    
    def get_optimal_dtype(self) -> torch.dtype:
        """Get optimal dtype based on device capabilities."""
        if self.device == "cuda":
            major, _ = torch.cuda.get_device_capability(0)
            if major >= 8:
                self.dtype = torch.bfloat16
                self.logger.info("Using bfloat16 precision (Ampere+ GPU)")
            else:
                self.dtype = torch.float16
                self.logger.info("Using float16 precision")
        else:
            self.dtype = torch.float32
            self.logger.info("Using float32 precision")
        
        return self.dtype
    
    def load_pipeline(
        self,
        enable_vae_tiling: bool = True,
        enable_vae_slicing: bool = True,
        enable_attention_slicing: bool = True,
        enable_xformers: bool = True,
        enable_cpu_offload: bool = False,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> bool:
        """
        Load the HunyuanVideo pipeline with optimizations.
        
        Args:
            enable_vae_tiling: Enable VAE tiling for memory efficiency.
            enable_vae_slicing: Enable VAE slicing for memory efficiency.
            enable_attention_slicing: Enable attention slicing.
            enable_xformers: Enable xFormers memory-efficient attention.
            enable_cpu_offload: Enable CPU offloading for low VRAM.
            progress_callback: Optional callback for status updates.
        
        Returns:
            True if pipeline loaded successfully.
        """
        try:
            from diffusers import HunyuanVideoPipeline, HunyuanVideoTransformer3DModel, AutoencoderKL
            
            if progress_callback:
                progress_callback("Loading model components...")
            
            self.detect_device()
            self.get_optimal_dtype()
            
            model_path = str(self.model_loader.get_model_path())
            
            # Load transformer model
            if progress_callback:
                progress_callback("Loading transformer model...")
            
            transformer = HunyuanVideoTransformer3DModel.from_pretrained(
                model_path,
                subfolder="transformer",
                torch_dtype=self.dtype,
            )
            
            # Load VAE
            if progress_callback:
                progress_callback("Loading VAE...")
            
            vae = AutoencoderKL.from_pretrained(
                model_path,
                subfolder="vae",
                torch_dtype=self.dtype,
            )
            
            # Load pipeline
            if progress_callback:
                progress_callback("Initializing pipeline...")
            
            self.pipeline = HunyuanVideoPipeline.from_pretrained(
                model_path,
                transformer=transformer,
                vae=vae,
                torch_dtype=self.dtype,
            )
            
            # Apply optimizations
            self._apply_optimizations(
                enable_vae_tiling=enable_vae_tiling,
                enable_vae_slicing=enable_vae_slicing,
                enable_attention_slicing=enable_attention_slicing,
                enable_xformers=enable_xformers,
                enable_cpu_offload=enable_cpu_offload,
            )
            
            # Move to device
            if progress_callback:
                progress_callback(f"Moving pipeline to {self.device}...")
            
            if enable_cpu_offload:
                self.pipeline.enable_sequential_cpu_offload(gpu_id=0)
            else:
                self.pipeline = self.pipeline.to(self.device)
            
            self.logger.info("Pipeline loaded successfully")
            
            if progress_callback:
                progress_callback("Pipeline ready!")
            
            return True
            
        except ImportError as e:
            error_msg = f"Failed to import required libraries: {str(e)}"
            self.logger.error(error_msg)
            if progress_callback:
                progress_callback(f"Error: {error_msg}")
            return False
            
        except Exception as e:
            error_msg = f"Failed to load pipeline: {str(e)}"
            self.logger.error(error_msg)
            if progress_callback:
                progress_callback(f"Error: {error_msg}")
            return False
    
    def _apply_optimizations(
        self,
        enable_vae_tiling: bool,
        enable_vae_slicing: bool,
        enable_attention_slicing: bool,
        enable_xformers: bool,
        enable_cpu_offload: bool,
    ) -> None:
        """Apply memory and performance optimizations."""
        if self.pipeline is None:
            return
        
        # VAE optimizations
        if enable_vae_tiling:
            try:
                self.pipeline.vae.enable_tiling()
                self.logger.info("VAE tiling enabled")
            except Exception as e:
                self.logger.warning(f"Could not enable VAE tiling: {e}")
        
        if enable_vae_slicing:
            try:
                self.pipeline.vae.enable_slicing()
                self.logger.info("VAE slicing enabled")
            except Exception as e:
                self.logger.warning(f"Could not enable VAE slicing: {e}")
        
        # Attention optimizations
        if enable_attention_slicing:
            try:
                self.pipeline.enable_attention_slicing()
                self.logger.info("Attention slicing enabled")
            except Exception as e:
                self.logger.warning(f"Could not enable attention slicing: {e}")
        
        # xFormers
        if enable_xformers and self.device == "cuda":
            try:
                self.pipeline.enable_xformers_memory_efficient_attention()
                self.logger.info("xFormers memory-efficient attention enabled")
            except Exception as e:
                self.logger.warning(f"Could not enable xFormers: {e}")
        
        # CPU offload (if not using sequential offload)
        if enable_cpu_offload:
            self.logger.info("Sequential CPU offload will be applied")
    
    def get_pipeline(self):
        """Get the loaded pipeline."""
        return self.pipeline
    
    def is_loaded(self) -> bool:
        """Check if pipeline is loaded."""
        return self.pipeline is not None


# Global instances
_model_loader: Optional[ModelLoader] = None
_pipeline_loader: Optional[PipelineLoader] = None


def get_model_loader() -> ModelLoader:
    """Get or create the global model loader instance."""
    global _model_loader
    if _model_loader is None:
        _model_loader = ModelLoader()
    return _model_loader


def get_pipeline_loader() -> PipelineLoader:
    """Get or create the global pipeline loader instance."""
    global _pipeline_loader
    if _pipeline_loader is None:
        _pipeline_loader = PipelineLoader()
    return _pipeline_loader
