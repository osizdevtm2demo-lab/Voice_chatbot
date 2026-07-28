"""
Hunyuan Video Studio - Main Application

A professional AI video generation application using Tencent HunyuanVideo-1.5.

Usage:
    python app.py  # Launch the Gradio GUI
    
Or import modules individually:
    from model_loader import get_model_loader, get_pipeline_loader
    from video_generator import get_video_generator
"""

import sys
from pathlib import Path

# Add project directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import PATH_CONFIG, get_system_info
from logger import get_logger
from utils import check_dependencies


def main():
    """Main entry point for the application."""
    print("=" * 60)
    print("🎬 Hunyuan Video Studio")
    print("=" * 60)
    
    # Initialize logger
    logger = get_logger(PATH_CONFIG.LOG_FILE)
    logger.info("Starting Hunyuan Video Studio")
    
    # Check dependencies
    print("\n📦 Checking dependencies...")
    all_installed, missing = check_dependencies()
    
    if not all_installed:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("\nInstall with:")
        print("   pip install -r requirements.txt")
        sys.exit(1)
    
    print("✅ All dependencies installed")
    
    # Display system info
    print("\n💻 System Information:")
    info = get_system_info()
    print(f"   Python: {info['python_version']}")
    print(f"   Platform: {info['platform']}")
    print(f"   PyTorch: {info['torch_version']}")
    print(f"   CUDA Available: {info['cuda_available']}")
    
    if info.get('gpu_name'):
        print(f"   GPU: {info['gpu_name']}")
        print(f"   CUDA Version: {info.get('cuda_version', 'N/A')}")
    
    print("\n" + "=" * 60)
    print("Launching GUI...")
    print("=" * 60)
    
    # Launch the GUI
    from gui import launch_app
    
    try:
        launch_app(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            inbrowser=True,
        )
    except KeyboardInterrupt:
        print("\n\nShutting down...")
        logger.info("Application shutdown by user")
    except Exception as e:
        logger.error(f"Application error: {e}")
        raise


if __name__ == "__main__":
    main()
