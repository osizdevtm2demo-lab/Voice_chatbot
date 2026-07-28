"""
GPU Monitor module for Hunyuan Video Studio.

Provides GPU information and monitoring capabilities.
"""

import torch
from typing import Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class GPUInfo:
    """GPU information data class."""
    available: bool
    name: Optional[str] = None
    vram_total_gb: Optional[float] = None
    vram_used_gb: Optional[float] = None
    vram_free_gb: Optional[float] = None
    cuda_version: Optional[str] = None
    device_count: int = 0
    temperature: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "available": self.available,
            "name": self.name or "N/A",
            "vram_total_gb": f"{self.vram_total_gb:.1f}" if self.vram_total_gb else "N/A",
            "vram_used_gb": f"{self.vram_used_gb:.1f}" if self.vram_used_gb else "N/A",
            "vram_free_gb": f"{self.vram_free_gb:.1f}" if self.vram_free_gb else "N/A",
            "cuda_version": self.cuda_version or "N/A",
            "device_count": self.device_count,
            "temperature": f"{self.temperature}°C" if self.temperature else "N/A",
        }


class GPUMonitor:
    """Monitor GPU status and provide information."""
    
    def __init__(self):
        """Initialize GPU monitor."""
        self._nvml_available = False
        self._pynvml = None
        
        # Try to import pynvml for detailed GPU info
        try:
            import pynvml
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._nvml_available = True
        except (ImportError, Exception):
            pass
    
    def get_gpu_info(self) -> GPUInfo:
        """Get current GPU information."""
        if not torch.cuda.is_available():
            return GPUInfo(available=False)
        
        try:
            device_id = 0
            gpu_name = torch.cuda.get_device_name(device_id)
            cuda_version = torch.version.cuda
            
            # Get VRAM info
            vram_total = torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 3)
            vram_allocated = torch.cuda.memory_allocated(device_id) / (1024 ** 3)
            vram_reserved = torch.cuda.memory_reserved(device_id) / (1024 ** 3)
            
            # Get temperature if pynvml is available
            temperature = None
            if self._nvml_available and self._pynvml:
                try:
                    handle = self._pynvml.nvmlDeviceGetHandleByIndex(device_id)
                    temp_info = self._pynvml.nvmlDeviceGetTemperature(handle, 0)  # NVML_TEMPERATURE_GPU
                    temperature = temp_info
                except Exception:
                    pass
            
            return GPUInfo(
                available=True,
                name=gpu_name,
                vram_total_gb=vram_total,
                vram_used_gb=vram_reserved,
                vram_free_gb=vram_total - vram_reserved,
                cuda_version=cuda_version,
                device_count=torch.cuda.device_count(),
                temperature=temperature,
            )
        except Exception as e:
            print(f"Error getting GPU info: {e}")
            return GPUInfo(available=False)
    
    def get_vram_usage_gb(self) -> float:
        """Get current VRAM usage in GB."""
        if not torch.cuda.is_available():
            return 0.0
        
        try:
            return torch.cuda.memory_reserved(0) / (1024 ** 3)
        except Exception:
            return 0.0
    
    def get_vram_allocated_gb(self) -> float:
        """Get current allocated VRAM in GB."""
        if not torch.cuda.is_available():
            return 0.0
        
        try:
            return torch.cuda.memory_allocated(0) / (1024 ** 3)
        except Exception:
            return 0.0
    
    def clear_cache(self) -> None:
        """Clear CUDA cache."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def reset_peak_stats(self) -> None:
        """Reset peak memory stats."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    
    def get_device_type(self) -> str:
        """Get the type of device available."""
        if torch.cuda.is_available():
            return "CUDA"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "MPS"  # Apple Silicon
        elif hasattr(torch.backends, 'xpu') and torch.xpu.is_available():
            return "XPU"  # Intel XPU
        else:
            return "CPU"
    
    def is_cuda_available(self) -> bool:
        """Check if CUDA is available."""
        return torch.cuda.is_available()
    
    def is_mps_available(self) -> bool:
        """Check if MPS (Apple Silicon) is available."""
        return hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    
    def get_optimal_dtype(self) -> torch.dtype:
        """Get optimal dtype based on GPU capabilities."""
        if not torch.cuda.is_available():
            return torch.float32
        
        # Check for BF16 support (Ampere and newer)
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:
            return torch.bfloat16
        else:
            return torch.float16


# Global monitor instance
_gpu_monitor: Optional[GPUMonitor] = None


def get_gpu_monitor() -> GPUMonitor:
    """Get or create the global GPU monitor instance."""
    global _gpu_monitor
    if _gpu_monitor is None:
        _gpu_monitor = GPUMonitor()
    return _gpu_monitor


def get_gpu_status_display() -> str:
    """Get a formatted string displaying GPU status."""
    monitor = get_gpu_monitor()
    info = monitor.get_gpu_info()
    
    if not info.available:
        return "GPU: Not Available (Using CPU)"
    
    return f"""GPU: {info.name}
VRAM: {info.vram_used_gb:.1f} GB / {info.vram_total_gb:.1f} GB
CUDA: {info.cuda_version or 'N/A'}
Temp: {info.temperature if info.temperature else 'N/A'}"""
