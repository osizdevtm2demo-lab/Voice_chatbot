"""
Utils module for Hunyuan Video Studio.

Provides utility functions used across the application.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Tuple, List
import torch
import numpy as np
from PIL import Image


def check_dependencies() -> Tuple[bool, List[str]]:
    """
    Check if all required dependencies are installed.
    
    Returns:
        Tuple of (all_installed, missing_packages).
    """
    required_packages = [
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "gradio",
        "imageio",
        "numpy",
        "pillow",
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    return len(missing) == 0, missing


def get_system_info() -> dict:
    """Get system information."""
    info = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
    }
    
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    
    return info


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def estimate_video_size(
    width: int,
    height: int,
    fps: int,
    duration: int,
) -> int:
    """
    Estimate video file size in bytes.
    
    Args:
        width: Video width in pixels.
        height: Video height in pixels.
        fps: Frames per second.
        duration: Duration in seconds.
    
    Returns:
        Estimated file size in bytes.
    """
    # Rough estimation based on H.264 compression
    # Bitrate ≈ resolution * fps * compression_factor
    compression_factor = 0.1  # bits per pixel (H.264)
    bitrate = width * height * fps * compression_factor
    total_bits = bitrate * duration
    return int(total_bits / 8)  # Convert to bytes


def calculate_eta(
    elapsed_time: float,
    current_step: int,
    total_steps: int,
) -> Tuple[int, int]:
    """
    Calculate estimated time remaining.
    
    Args:
        elapsed_time: Time elapsed so far in seconds.
        current_step: Current step number.
        total_steps: Total number of steps.
    
    Returns:
        Tuple of (minutes, seconds) remaining.
    """
    if current_step == 0 or elapsed_time == 0:
        return 0, 0
    
    time_per_step = elapsed_time / current_step
    remaining_steps = total_steps - current_step
    eta_seconds = time_per_step * remaining_steps
    
    return int(eta_seconds // 60), int(eta_seconds % 60)


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename by removing invalid characters.
    
    Args:
        filename: Original filename.
    
    Returns:
        Sanitized filename.
    """
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    return filename


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.
    
    Args:
        text: Text to truncate.
        max_length: Maximum length.
        suffix: Suffix to add if truncated.
    
    Returns:
        Truncated text.
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def get_disk_usage(path: Path) -> dict:
    """
    Get disk usage information for a path.
    
    Args:
        path: Path to check.
    
    Returns:
        Dictionary with total, used, free space in GB.
    """
    try:
        stat = os.statvfs(str(path))
        total = stat.f_blocks * stat.f_frsize
        free = stat.f_bavail * stat.f_frsize
        used = total - free
        
        return {
            "total_gb": total / (1024 ** 3),
            "used_gb": used / (1024 ** 3),
            "free_gb": free / (1024 ** 3),
        }
    except Exception:
        return {"total_gb": 0, "used_gb": 0, "free_gb": 0}


def check_disk_space(path: Path, required_gb: float = 10.0) -> bool:
    """
    Check if there's enough disk space.
    
    Args:
        path: Path to check.
        required_gb: Required space in GB.
    
    Returns:
        True if enough space available.
    """
    usage = get_disk_usage(path)
    return usage["free_gb"] >= required_gb


def create_thumbnail(video_path: str, output_path: Optional[str] = None) -> Optional[str]:
    """
    Create a thumbnail from a video file.
    
    Args:
        video_path: Path to video file.
        output_path: Optional output path for thumbnail.
    
    Returns:
        Path to created thumbnail, or None if failed.
    """
    try:
        import imageio
        
        # Read first frame from video
        reader = imageio.get_reader(video_path)
        first_frame = reader.get_data(0)
        reader.close()
        
        # Convert to PIL Image
        img = Image.fromarray(first_frame)
        
        # Resize if too large
        max_size = (512, 512)
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        # Save thumbnail
        if output_path is None:
            output_path = str(Path(video_path).with_suffix('.jpg'))
        
        img.save(output_path, 'JPEG', quality=85)
        
        return output_path
        
    except Exception as e:
        print(f"Failed to create thumbnail: {e}")
        return None


def open_folder(folder_path: str) -> bool:
    """
    Open folder in file explorer.
    
    Args:
        folder_path: Path to folder.
    
    Returns:
        True if successful.
    """
    try:
        path = Path(folder_path)
        if not path.exists():
            return False
        
        if sys.platform == 'win32':
            os.startfile(str(path))
        elif sys.platform == 'darwin':
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}"')
        
        return True
        
    except Exception:
        return False


def format_duration(seconds: float) -> str:
    """
    Format duration in human-readable format.
    
    Args:
        seconds: Duration in seconds.
    
    Returns:
        Formatted string.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def get_optimal_batch_size(vram_gb: float) -> int:
    """
    Determine optimal batch size based on available VRAM.
    
    Args:
        vram_gb: Available VRAM in GB.
    
    Returns:
        Recommended batch size.
    """
    if vram_gb >= 24:
        return 4
    elif vram_gb >= 16:
        return 2
    else:
        return 1


def clear_gpu_cache() -> None:
    """Clear GPU cache if CUDA is available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
