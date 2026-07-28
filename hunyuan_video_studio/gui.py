"""
Gradio GUI for Hunyuan Video Studio.

Provides a modern, professional interface for AI video generation.
"""

import gradio as gr
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import time
import threading

from config import (
    PATH_CONFIG,
    MODEL_CONFIG,
    GENERATION_CONFIG,
    PROMPT_CONFIG,
    get_hf_token,
)
from logger import get_logger
from gpu_monitor import get_gpu_monitor, get_gpu_status_display
from model_loader import get_model_loader, get_pipeline_loader
from video_generator import get_video_generator
from prompt_enhancer import get_prompt_enhancer, auto_enhance
from history import get_history_manager
from utils import format_duration, open_folder


class VideoStudioGUI:
    """Main Gradio GUI application."""
    
    def __init__(self):
        """Initialize the GUI."""
        self.logger = get_logger(PATH_CONFIG.LOG_FILE)
        self.model_loader = get_model_loader()
        self.pipeline_loader = get_pipeline_loader()
        self.video_generator = get_video_generator()
        self.prompt_enhancer = get_prompt_enhancer()
        self.history_manager = get_history_manager()
        self.gpu_monitor = get_gpu_monitor()
        
        self._generation_in_progress = False
        self._current_generation_thread: Optional[threading.Thread] = None
    
    def _update_gpu_status(self):
        """Get current GPU status."""
        return get_gpu_status_display()
    
    def _check_model_status(self):
        """Check and display model status."""
        if self.model_loader.check_model_exists():
            return "✅ Model Ready", gr.Button(interactive=True)
        else:
            return "⚠️ Model Not Downloaded", gr.Button(interactive=False)
    
    def _download_model(self, progress=gr.Progress()):
        """Download the model with progress tracking."""
        def progress_callback(status: str, progress_value: float):
            progress(progress_value, desc=status)
        
        yield f"🔄 Checking model...", gr.HTML()
        
        if self.model_loader.check_model_exists():
            yield "✅ Model already downloaded", gr.HTML(
                value="<div style='padding: 20px; background: #1a1a2e; border-radius: 10px;'>"
                "<h3 style='color: #4ade80;'>Model Ready</h3>"
                "<p>The HunyuanVideo-1.5 model is already available locally.</p>"
                "</div>"
            )
            return
        
        yield f"🔄 Starting download...", gr.HTML()
        
        success = self.model_loader.download_model(progress_callback)
        
        if success:
            yield "✅ Download Complete!", gr.HTML(
                value="<div style='padding: 20px; background: #1a1a2e; border-radius: 10px;'>"
                "<h3 style='color: #4ade80;'>Download Successful</h3>"
                "<p>Model downloaded and ready to use.</p>"
                "</div>"
            )
        else:
            yield "❌ Download Failed", gr.HTML(
                value="<div style='padding: 20px; background: #1a1a2e; border-radius: 10px;'>"
                "<h3 style='color: #ef4444;'>Download Failed</h3>"
                "<p>Please check your internet connection and Hugging Face token.</p>"
                "</div>"
            )
    
    def _load_pipeline(self, progress=gr.Progress()):
        """Load the model pipeline."""
        yield "🔄 Loading pipeline...", ""
        
        def status_callback(status: str):
            yield f"🔄 {status}", ""
        
        # Ensure model is available
        if not self.model_loader.ensure_model_available():
            yield "❌ Model not available", ""
            return
        
        # Load pipeline with optimizations
        success = self.pipeline_loader.load_pipeline(
            enable_vae_tiling=MODEL_CONFIG.ENABLE_VAE_TILING,
            enable_vae_slicing=MODEL_CONFIG.ENABLE_VAE_SLICING,
            enable_attention_slicing=MODEL_CONFIG.ENABLE_ATTENTION_SLICING,
            enable_xformers=MODEL_CONFIG.ENABLE_XFORMERS,
            enable_cpu_offload=MODEL_CONFIG.ENABLE_CPU_OFFLOAD,
            progress_callback=lambda s: None,  # Progress handled internally
        )
        
        if success:
            gpu_info = self.gpu_monitor.get_gpu_info()
            device_type = self.pipeline_loader.device.upper()
            dtype_str = str(self.pipeline_loader.dtype).replace('torch.', '')
            
            yield "✅ Pipeline Ready", gr.HTML(
                value=f"""<div style='padding: 20px; background: #1a1a2e; border-radius: 10px; border-left: 4px solid #4ade80;'>
                    <h3 style='color: #4ade80; margin-bottom: 10px;'>✓ Pipeline Loaded Successfully</h3>
                    <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 14px;'>
                        <div><span style='color: #9ca3af;'>Device:</span> <span style='color: #fff;'>{device_type}</span></div>
                        <div><span style='color: #9ca3af;'>Precision:</span> <span style='color: #fff;'>{dtype_str}</span></div>
                        <div><span style='color: #9ca3af;'>GPU:</span> <span style='color: #fff;'>{gpu_info.name or 'N/A'}</span></div>
                        <div><span style='color: #9ca3af;'>VRAM:</span> <span style='color: #fff;'>{gpu_info.vram_total_gb:.1f} GB</span></div>
                    </div>
                </div>"""
            )
        else:
            yield "❌ Failed to Load Pipeline", gr.HTML(
                value="<div style='padding: 20px; background: #1a1a2e; border-radius: 10px; border-left: 4px solid #ef4444;'>"
                "<h3 style='color: #ef4444;'>Pipeline Load Failed</h3>"
                "<p>Please check the logs for details.</p>"
                "</div>"
            )
    
    def _enhance_prompt(self, prompt: str) -> Tuple[str, str]:
        """Enhance the prompt automatically."""
        if not prompt.strip():
            return "", PROMPT_CONFIG.NEGATIVE_PROMPT
        
        enhanced, negative = auto_enhance(prompt)
        return enhanced, negative
    
    def _generate_video(
        self,
        prompt: str,
        negative_prompt: str,
        resolution: str,
        duration: int,
        fps: int,
        steps: int,
        cfg_scale: float,
        seed: int,
        use_random_seed: bool,
        scheduler: str,
        progress=gr.Progress(),
    ):
        """Generate video from prompt."""
        if self._generation_in_progress:
            yield None, "Generation already in progress", "", gr.Button(interactive=False)
            return
        
        if not prompt.strip():
            yield None, "Please enter a prompt", "", gr.Button(interactive=True)
            return
        
        if not self.pipeline_loader.is_loaded():
            yield None, "Please load the model first", "", gr.Button(interactive=True)
            return
        
        self._generation_in_progress = True
        
        try:
            # Get resolution tuple
            resolutions = GENERATION_CONFIG.RESOLUTIONS
            width, height = resolutions.get(resolution, (1280, 720))
            
            # Handle seed
            actual_seed = None if use_random_seed else seed
            
            # Progress callback
            def progress_callback(status: str, progress_value: float):
                progress(progress_value, desc=status)
            
            # Generate video
            result = self.video_generator.generate_video(
                prompt=prompt,
                negative_prompt=negative_prompt,
                resolution=(width, height),
                duration=duration,
                fps=fps,
                num_inference_steps=steps,
                guidance_scale=cfg_scale,
                seed=actual_seed,
                scheduler=scheduler,
                progress_callback=progress_callback,
            )
            
            if result["success"]:
                # Add to history
                self.history_manager.add_record(result["metadata"])
                
                # Get GPU info for display
                gpu_info = self.gpu_monitor.get_gpu_info()
                
                metadata_text = f"""
### Generation Complete ✓

**Prompt:** {result['metadata']['prompt'][:200]}{'...' if len(result['metadata']['prompt']) > 200 else ''}

**Settings:**
- Resolution: {width}x{height}
- Duration: {duration}s @ {fps} FPS ({duration * fps} frames)
- Steps: {steps} | CFG: {cfg_scale}
- Seed: {result['metadata']['seed']}
- Scheduler: {scheduler}
- Generation Time: {format_duration(result['metadata']['generation_time'])}
- VRAM Used: {gpu_info.vram_used_gb:.1f} GB
                """.strip()
                
                yield (
                    result["video_path"],
                    "✅ Generation Complete!",
                    metadata_text,
                    gr.Button(interactive=True)
                )
            else:
                error_msg = result.get("error", "Unknown error")
                yield None, f"❌ Error: {error_msg}", "", gr.Button(interactive=True)
        
        except Exception as e:
            yield None, f"❌ Error: {str(e)}", "", gr.Button(interactive=True)
        
        finally:
            self._generation_in_progress = False
    
    def _cancel_generation(self):
        """Cancel current generation."""
        self.video_generator.cancel_generation()
        return "Cancelling...", gr.Button(interactive=False)
    
    def _get_history_items(self, limit: int = 6):
        """Get recent history items for gallery."""
        records = self.history_manager.get_recent_records(limit)
        
        items = []
        for record in records:
            if Path(record.video_path).exists():
                items.append({
                    "name": Path(record.video_path).name,
                    "path": record.video_path,
                    "prompt": record.prompt[:100] + "..." if len(record.prompt) > 100 else record.prompt,
                    "date": record.timestamp[:16].replace('T', ' '),
                    "resolution": f"{record.resolution_width}x{record.resolution_height}",
                })
        
        return items
    
    def _delete_history_item(self, record_id: str):
        """Delete a history item."""
        if self.history_manager.delete_record(record_id, delete_video=True):
            return f"✅ Deleted", self._get_history_items()
        return "❌ Failed to delete", self._get_history_items()
    
    def _open_outputs_folder(self):
        """Open outputs folder."""
        open_folder(str(PATH_CONFIG.VIDEOS_DIR))
        return "Folder opened"
    
    def create_app(self) -> gr.Blocks:
        """Create the Gradio application."""
        
        with gr.Blocks(
            title="Hunyuan Video Studio",
            theme=gr.themes.Base(
                primary_hue="blue",
                secondary_hue="slate",
                neutral_hue="slate",
            ),
            css="""
            .gradio-container {
                max-width: 1400px !important;
                margin: auto !important;
            }
            
            /* Dark theme enhancements */
            .dark {
                --body-background-fill: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 100%);
            }
            
            /* Glassmorphism cards */
            .glass-card {
                background: rgba(26, 26, 46, 0.8);
                backdrop-filter: blur(10px);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 16px;
                padding: 20px;
            }
            
            /* Button styles */
            .primary-btn {
                background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
                border: none !important;
                box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4) !important;
            }
            
            .primary-btn:hover {
                background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
            }
            
            /* Input styling */
            textarea, input[type="text"] {
                background: rgba(15, 15, 26, 0.6) !important;
                border: 1px solid rgba(255, 255, 255, 0.1) !important;
            }
            
            /* Status badges */
            .status-ready { color: #4ade80; }
            .status-loading { color: #fbbf24; }
            .status-error { color: #ef4444; }
            
            /* Progress bar customization */
            .progress-bar {
                border-radius: 10px !important;
            }
            """,
            head="""
            <style>
                @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
                body { font-family: 'Inter', sans-serif; }
            </style>
            """,
        ) as app:
            
            gr.Markdown("""
            # 🎬 Hunyuan Video Studio
            ### Professional AI Video Generation powered by Tencent HunyuanVideo-1.5
            
            Create stunning, high-quality videos from text prompts with advanced AI technology.
            """)
            
            with gr.Row():
                # Left panel - Controls
                with gr.Column(scale=1, variant="panel"):
                    gr.Markdown("### 📝 Prompt")
                    
                    prompt_input = gr.Textbox(
                        label="Text Prompt",
                        placeholder="Describe the video you want to generate...\n\nExample: A majestic dragon flying above snowy mountains during sunset with cinematic lighting",
                        lines=4,
                        elem_classes=["glass-card"],
                    )
                    
                    enhance_btn = gr.Button(
                        "✨ Auto-Enhance Prompt",
                        variant="secondary",
                        size="sm",
                    )
                    
                    negative_prompt_input = gr.Textbox(
                        label="Negative Prompt",
                        placeholder="What to avoid in the generation...",
                        lines=3,
                        value=PROMPT_CONFIG.NEGATIVE_PROMPT,
                    )
                    
                    gr.Markdown("### ⚙️ Video Settings")
                    
                    with gr.Group():
                        resolution_radio = gr.Radio(
                            choices=list(GENERATION_CONFIG.RESOLUTIONS.keys()),
                            value=GENERATION_CONFIG.DEFAULT_RESOLUTION,
                            label="Resolution",
                        )
                        
                        duration_slider = gr.Slider(
                            minimum=GENERATION_CONFIG.MIN_DURATION,
                            maximum=GENERATION_CONFIG.MAX_DURATION,
                            value=GENERATION_CONFIG.DEFAULT_DURATION,
                            step=1,
                            label=f"Duration (seconds)",
                        )
                        
                        fps_slider = gr.Slider(
                            minimum=GENERATION_CONFIG.MIN_FPS,
                            maximum=GENERATION_CONFIG.MAX_FPS,
                            value=GENERATION_CONFIG.DEFAULT_FPS,
                            step=1,
                            label="FPS",
                        )
                    
                    with gr.Accordion("Advanced Settings", open=False):
                        steps_slider = gr.Slider(
                            minimum=GENERATION_CONFIG.MIN_STEPS,
                            maximum=GENERATION_CONFIG.MAX_STEPS,
                            value=GENERATION_CONFIG.DEFAULT_STEPS,
                            step=1,
                            label="Inference Steps",
                        )
                        
                        cfg_slider = gr.Slider(
                            minimum=GENERATION_CONFIG.MIN_CFG,
                            maximum=GENERATION_CONFIG.MAX_CFG,
                            value=GENERATION_CONFIG.DEFAULT_CFG,
                            step=0.5,
                            label="CFG Scale",
                        )
                        
                        with gr.Row():
                            seed_input = gr.Number(
                                label="Seed",
                                value=0,
                                precision=0,
                            )
                            random_seed_cb = gr.Checkbox(
                                label="Random Seed",
                                value=True,
                            )
                        
                        scheduler_dropdown = gr.Dropdown(
                            choices=GENERATION_CONFIG.SCHEDULERS,
                            value=GENERATION_CONFIG.DEFAULT_SCHEDULER,
                            label="Scheduler",
                        )
                    
                    # Model status
                    gr.Markdown("### 🔧 Model Management")
                    
                    model_status = gr.Textbox(
                        label="Model Status",
                        value="Checking...",
                        interactive=False,
                    )
                    
                    with gr.Row():
                        download_btn = gr.Button(
                            "📥 Download Model",
                            variant="primary",
                            size="sm",
                        )
                        load_btn = gr.Button(
                            "🚀 Load Pipeline",
                            variant="primary",
                            size="sm",
                        )
                    
                    pipeline_status = gr.HTML()
                    
                    # GPU Info
                    gr.Markdown("### 📊 System Info")
                    
                    gpu_status = gr.Textbox(
                        label="GPU Status",
                        value=get_gpu_status_display(),
                        interactive=False,
                        lines=3,
                    )
                    
                    refresh_gpu_btn = gr.Button("🔄 Refresh", size="sm")
                
                # Right panel - Output
                with gr.Column(scale=1, variant="panel"):
                    gr.Markdown("### 🎬 Generated Video")
                    
                    output_video = gr.Video(
                        label="Preview",
                        autoplay=True,
                    )
                    
                    status_text = gr.Textbox(
                        label="Status",
                        interactive=False,
                    )
                    
                    metadata_display = gr.Markdown()
                    
                    with gr.Row():
                        generate_btn = gr.Button(
                            "🎬 Generate Video",
                            variant="primary",
                            size="lg",
                            elem_classes=["primary-btn"],
                        )
                        cancel_btn = gr.Button(
                            "⏹ Cancel",
                            variant="stop",
                            size="lg",
                        )
                    
                    with gr.Row():
                        open_folder_btn = gr.Button(
                            "📁 Open Outputs Folder",
                            size="sm",
                        )
                        generate_another_btn = gr.Button(
                            "🔄 Generate Another",
                            size="sm",
                        )
                    
                    # History section
                    gr.Markdown("### 📜 Recent Generations")
                    
                    history_gallery = gr.Gallery(
                        label="History",
                        columns=3,
                        height="auto",
                        object_fit="cover",
                    )
                    
                    refresh_history_btn = gr.Button("🔄 Refresh History", size="sm")
            
            # Event handlers
            enhance_btn.click(
                fn=self._enhance_prompt,
                inputs=[prompt_input],
                outputs=[prompt_input, negative_prompt_input],
            )
            
            download_btn.click(
                fn=self._download_model,
                outputs=[model_status, pipeline_status],
            )
            
            load_btn.click(
                fn=self._load_pipeline,
                outputs=[model_status, pipeline_status],
            )
            
            generate_btn.click(
                fn=self._generate_video,
                inputs=[
                    prompt_input,
                    negative_prompt_input,
                    resolution_radio,
                    duration_slider,
                    fps_slider,
                    steps_slider,
                    cfg_slider,
                    seed_input,
                    random_seed_cb,
                    scheduler_dropdown,
                ],
                outputs=[output_video, status_text, metadata_display, cancel_btn],
            )
            
            cancel_btn.click(
                fn=self._cancel_generation,
                outputs=[status_text, cancel_btn],
            )
            
            open_folder_btn.click(
                fn=self._open_outputs_folder,
                outputs=[status_text],
            )
            
            generate_another_btn.click(
                fn=lambda: ("", "Ready for new prompt"),
                outputs=[prompt_input, status_text],
            )
            
            refresh_gpu_btn.click(
                fn=get_gpu_status_display,
                outputs=[gpu_status],
            )
            
            refresh_history_btn.click(
                fn=self._get_history_items,
                outputs=[history_gallery],
            )
            
            # Load initial state
            app.load(
                fn=self._check_model_status,
                outputs=[model_status, generate_btn],
            )
            
            app.load(
                fn=self._get_history_items,
                outputs=[history_gallery],
            )
            
            gr.Markdown("""
            ---
            **Tips:** 
            - Use descriptive prompts for better results
            - Higher inference steps = better quality but slower
            - Adjust CFG scale for creativity vs adherence to prompt
            - Check the outputs/videos folder for all generated videos
            
            Powered by [Tencent HunyuanVideo-1.5](https://huggingface.co/tencent/HunyuanVideo-1.5)
            """)
        
        return app


def launch_app(
    server_name: str = "0.0.0.0",
    server_port: int = 7860,
    share: bool = False,
    inbrowser: bool = True,
):
    """Launch the Gradio application."""
    gui = VideoStudioGUI()
    app = gui.create_app()
    
    app.queue(max_size=10)
    app.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        inbrowser=inbrowser,
        show_error=True,
    )


if __name__ == "__main__":
    launch_app()
