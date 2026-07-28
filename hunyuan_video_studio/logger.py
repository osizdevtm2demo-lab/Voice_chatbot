"""
Logger module for Hunyuan Video Studio.

Provides centralized logging functionality for the application.
"""

import logging
from pathlib import Path
from datetime import datetime
from typing import Optional


class VideoStudioLogger:
    """Custom logger for the video studio application."""
    
    def __init__(self, log_file: Optional[Path] = None, name: str = "HunyuanVideoStudio"):
        """
        Initialize the logger.
        
        Args:
            log_file: Path to the log file. If None, logs only to console.
            name: Logger name.
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.DEBUG)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler (INFO level and above)
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler (if log_file provided)
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self.logger.debug(message)
    
    def info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str) -> None:
        """Log error message."""
        self.logger.error(message)
    
    def critical(self, message: str) -> None:
        """Log critical message."""
        self.logger.critical(message)
    
    def generation_log(
        self,
        prompt: str,
        negative_prompt: str,
        resolution: tuple,
        duration: int,
        fps: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        scheduler: str,
        generation_time: float,
        output_path: str,
        gpu_memory_used: Optional[float] = None,
    ) -> None:
        """Log a complete generation session."""
        gpu_mem_str = f"{gpu_memory_used:.2f} GB" if gpu_memory_used else "N/A"
        log_entry = f"""
=== GENERATION SESSION ===
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Prompt: {prompt[:200]}{'...' if len(prompt) > 200 else ''}
Negative Prompt: {negative_prompt[:100]}{'...' if len(negative_prompt) > 100 else ''}
Resolution: {resolution[0]}x{resolution[1]}
Duration: {duration}s @ {fps} FPS
Steps: {steps}
CFG Scale: {cfg_scale}
Seed: {seed}
Scheduler: {scheduler}
Generation Time: {generation_time:.2f}s
GPU Memory Used: {gpu_mem_str}
Output Path: {output_path}
========================
"""
        self.info(log_entry)


# Global logger instance
_logger: Optional[VideoStudioLogger] = None


def get_logger(log_file: Optional[Path] = None) -> VideoStudioLogger:
    """Get or create the global logger instance."""
    global _logger
    if _logger is None:
        _logger = VideoStudioLogger(log_file)
    return _logger


def log_generation(**kwargs) -> None:
    """Convenience function to log a generation session."""
    logger = get_logger()
    logger.generation_log(**kwargs)
