"""
Prompt Enhancer module for Hunyuan Video Studio.

Provides automatic prompt enhancement for better video generation results.
"""

from typing import Optional, List
import re


class PromptEnhancer:
    """Enhance text prompts for better video generation."""
    
    # Quality boosters to add to prompts
    QUALITY_BOOSTERS = [
        "masterpiece",
        "best quality",
        "highly detailed",
        "8K resolution",
        "HDR",
        "cinematic lighting",
        "professional color grading",
        "ultra sharp",
        "photorealistic",
    ]
    
    # Style modifiers
    STYLE_MODIFIERS = {
        "cinematic": [
            "cinematic composition",
            "dramatic lighting",
            "depth of field",
            "film grain",
            "anamorphic lens",
        ],
        "realistic": [
            "photorealistic",
            "natural lighting",
            "realistic textures",
            "true to life",
        ],
        "artistic": [
            "artistic composition",
            "creative lighting",
            "stylized",
            "aesthetic",
        ],
        "fantasy": [
            "magical atmosphere",
            "ethereal lighting",
            "fantasy art",
            "mystical",
        ],
    }
    
    # Lighting descriptors
    LIGHTING_DESCRIPTORS = [
        "golden hour",
        "soft natural lighting",
        "dramatic shadows",
        "volumetric lighting",
        "rim lighting",
        "ambient occlusion",
        "global illumination",
        "ray traced lighting",
    ]
    
    # Camera angles and movements
    CAMERA_TERMS = [
        "wide angle shot",
        "close-up",
        "medium shot",
        "overhead view",
        "low angle",
        "high angle",
        "dutch angle",
        "tracking shot",
        "panning camera",
        "slow motion",
        "smooth camera movement",
    ]
    
    def __init__(self):
        """Initialize the prompt enhancer."""
        self.default_negative_prompt = """blurry, low quality, low resolution, extra limbs, deformed, 
watermark, logo, cropped, text, artifacts, duplicate objects, 
poor lighting, distorted face, bad anatomy, ugly, disfigured, 
mutated hands, missing fingers, extra digits, fewer digits, 
worst quality, low res, jpeg artifacts, signature, watermark, 
username, out of frame, cut off, poorly drawn hands, 
poorly drawn face, mutation, deformed, extra limbs, extra legs, 
extra arms, disconnected limbs, fused fingers, too many fingers, 
long neck, cartoon, anime, sketch, 3d, cgi, rendering, game, 
painting, drawing, illustration"""
    
    def enhance_prompt(
        self,
        prompt: str,
        style: Optional[str] = None,
        add_quality_boosters: bool = True,
        add_lighting: bool = True,
        add_camera_terms: bool = False,
        max_length: int = 500,
    ) -> str:
        """
        Enhance a text prompt for better video generation.
        
        Args:
            prompt: The original user prompt.
            style: Optional style hint (cinematic, realistic, artistic, fantasy).
            add_quality_boosters: Whether to add quality enhancement terms.
            add_lighting: Whether to add lighting descriptors.
            add_camera_terms: Whether to add camera-related terms.
            max_length: Maximum length of the enhanced prompt.
        
        Returns:
            Enhanced prompt string.
        """
        if not prompt or not prompt.strip():
            return ""
        
        enhanced_parts: List[str] = []
        
        # Start with the original prompt
        enhanced_parts.append(prompt.strip())
        
        # Add style-specific modifiers
        if style and style.lower() in self.STYLE_MODIFIERS:
            enhanced_parts.extend(self.STYLE_MODIFIERS[style.lower()])
        
        # Add quality boosters
        if add_quality_boosters:
            enhanced_parts.extend(self.QUALITY_BOOSTERS)
        
        # Add lighting descriptors
        if add_lighting:
            # Choose lighting based on prompt content
            prompt_lower = prompt.lower()
            if any(word in prompt_lower for word in ["sunset", "sunrise", "dawn", "dusk"]):
                enhanced_parts.append("warm golden hour lighting")
            elif any(word in prompt_lower for word in ["night", "dark", "evening"]):
                enhanced_parts.append("moody atmospheric lighting, moonlight")
            elif any(word in prompt_lower for word in ["indoor", "room", "interior"]):
                enhanced_parts.append("soft indoor lighting, ambient light")
            else:
                enhanced_parts.append("soft natural lighting")
        
        # Add camera terms
        if add_camera_terms:
            enhanced_parts.append("smooth camera movement")
            enhanced_parts.append("cinematic composition")
        
        # Join all parts
        enhanced_prompt = ", ".join(enhanced_parts)
        
        # Truncate if too long
        if len(enhanced_prompt) > max_length:
            enhanced_prompt = enhanced_prompt[:max_length - 3] + "..."
        
        return enhanced_prompt
    
    def get_default_negative_prompt(self) -> str:
        """Get the default negative prompt."""
        return self.default_negative_prompt
    
    def clean_prompt(self, prompt: str) -> str:
        """
        Clean and normalize a prompt.
        
        Args:
            prompt: Raw prompt text.
        
        Returns:
            Cleaned prompt text.
        """
        if not prompt:
            return ""
        
        # Remove extra whitespace
        prompt = re.sub(r'\s+', ' ', prompt).strip()
        
        # Remove common unwanted phrases
        unwanted_phrases = [
            "I want",
            "Please generate",
            "Can you make",
            "Create a video of",
            "Make a video showing",
        ]
        
        for phrase in unwanted_phrases:
            prompt = re.sub(rf'(?i){phrase}[, ]*', '', prompt)
        
        return prompt.strip()
    
    def detect_style(self, prompt: str) -> Optional[str]:
        """
        Detect the style from a prompt.
        
        Args:
            prompt: User prompt.
        
        Returns:
            Detected style or None.
        """
        prompt_lower = prompt.lower()
        
        if any(word in prompt_lower for word in ["movie", "film", "cinematic", "dramatic"]):
            return "cinematic"
        elif any(word in prompt_lower for word in ["photo", "real", "realistic", "natural"]):
            return "realistic"
        elif any(word in prompt_lower for word in ["art", "painting", "artistic", "creative"]):
            return "artistic"
        elif any(word in prompt_lower for word in ["magic", "fantasy", "dragon", "fairy", "mystical"]):
            return "fantasy"
        
        return None
    
    def auto_enhance(self, prompt: str) -> tuple:
        """
        Automatically enhance a prompt with style detection.
        
        Args:
            prompt: Original prompt.
        
        Returns:
            Tuple of (enhanced_prompt, negative_prompt).
        """
        # Clean the prompt first
        cleaned_prompt = self.clean_prompt(prompt)
        
        # Detect style
        style = self.detect_style(cleaned_prompt)
        
        # Enhance with detected style
        enhanced = self.enhance_prompt(
            cleaned_prompt,
            style=style,
            add_quality_boosters=True,
            add_lighting=True,
            add_camera_terms=True,
        )
        
        return enhanced, self.default_negative_prompt


# Global enhancer instance
_enhancer: Optional[PromptEnhancer] = None


def get_prompt_enhancer() -> PromptEnhancer:
    """Get or create the global prompt enhancer instance."""
    global _enhancer
    if _enhancer is None:
        _enhancer = PromptEnhancer()
    return _enhancer


def enhance_prompt(prompt: str, **kwargs) -> str:
    """Convenience function to enhance a prompt."""
    enhancer = get_prompt_enhancer()
    return enhancer.enhance_prompt(prompt, **kwargs)


def auto_enhance(prompt: str) -> tuple:
    """Convenience function to auto-enhance a prompt."""
    enhancer = get_prompt_enhancer()
    return enhancer.auto_enhance(prompt)
