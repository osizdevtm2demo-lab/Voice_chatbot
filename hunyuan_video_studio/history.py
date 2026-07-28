"""
History Manager module for Hunyuan Video Studio.

Manages generation history with metadata and thumbnails.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict
import shutil

from config import PATH_CONFIG
from logger import get_logger


@dataclass
class GenerationRecord:
    """Data class for a generation record."""
    id: str
    timestamp: str
    prompt: str
    negative_prompt: str
    resolution_width: int
    resolution_height: int
    duration: int
    fps: int
    steps: int
    cfg_scale: float
    seed: int
    scheduler: str
    generation_time: float
    video_path: str
    thumbnail_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerationRecord":
        """Create from dictionary."""
        return cls(**data)


class HistoryManager:
    """Manage generation history."""
    
    def __init__(self, history_file: Optional[Path] = None):
        """
        Initialize history manager.
        
        Args:
            history_file: Path to history JSON file.
        """
        self.history_file = history_file or (PATH_CONFIG.OUTPUTS_DIR / "history.json")
        self.logger = get_logger(PATH_CONFIG.LOG_FILE)
        self.records: List[GenerationRecord] = []
        self._load_history()
    
    def _load_history(self) -> None:
        """Load history from file."""
        if self.history_file.exists():
            try:
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.records = [GenerationRecord.from_dict(r) for r in data]
                self.logger.info(f"Loaded {len(self.records)} history records")
            except Exception as e:
                self.logger.error(f"Failed to load history: {e}")
                self.records = []
        else:
            self.records = []
    
    def _save_history(self) -> None:
        """Save history to file."""
        try:
            self.history_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump([r.to_dict() for r in self.records], f, indent=2)
        except Exception as e:
            self.logger.error(f"Failed to save history: {e}")
    
    def add_record(self, metadata: Dict[str, Any]) -> GenerationRecord:
        """
        Add a new generation record.
        
        Args:
            metadata: Generation metadata dictionary.
        
        Returns:
            The created GenerationRecord.
        """
        timestamp = datetime.now()
        record_id = timestamp.strftime("%Y%m%d_%H%M%S_%f")
        
        resolution = metadata.get("resolution", (1280, 720))
        if isinstance(resolution, (list, tuple)):
            res_width, res_height = resolution[0], resolution[1]
        else:
            res_width, res_height = 1280, 720
        
        record = GenerationRecord(
            id=record_id,
            timestamp=timestamp.isoformat(),
            prompt=metadata.get("prompt", ""),
            negative_prompt=metadata.get("negative_prompt", ""),
            resolution_width=res_width,
            resolution_height=res_height,
            duration=metadata.get("duration", 5),
            fps=metadata.get("fps", 24),
            steps=metadata.get("steps", 50),
            cfg_scale=metadata.get("cfg_scale", 7.5),
            seed=metadata.get("seed", 0),
            scheduler=metadata.get("scheduler", "DPMSolverMultistepScheduler"),
            generation_time=metadata.get("generation_time", 0.0),
            video_path=metadata.get("output_path", ""),
        )
        
        self.records.insert(0, record)  # Add to beginning (newest first)
        self._save_history()
        
        self.logger.info(f"Added history record: {record_id}")
        return record
    
    def get_all_records(self) -> List[GenerationRecord]:
        """Get all history records."""
        return self.records
    
    def get_recent_records(self, limit: int = 10) -> List[GenerationRecord]:
        """Get most recent records."""
        return self.records[:limit]
    
    def get_record_by_id(self, record_id: str) -> Optional[GenerationRecord]:
        """Get a specific record by ID."""
        for record in self.records:
            if record.id == record_id:
                return record
        return None
    
    def delete_record(self, record_id: str, delete_video: bool = False) -> bool:
        """
        Delete a record from history.
        
        Args:
            record_id: ID of record to delete.
            delete_video: Whether to also delete the video file.
        
        Returns:
            True if deleted successfully.
        """
        for i, record in enumerate(self.records):
            if record.id == record_id:
                # Delete video file if requested
                if delete_video and record.video_path:
                    video_path = Path(record.video_path)
                    if video_path.exists():
                        video_path.unlink()
                
                # Delete thumbnail if exists
                if record.thumbnail_path:
                    thumb_path = Path(record.thumbnail_path)
                    if thumb_path.exists():
                        thumb_path.unlink()
                
                # Remove from records
                self.records.pop(i)
                self._save_history()
                
                self.logger.info(f"Deleted history record: {record_id}")
                return True
        
        return False
    
    def clear_history(self, delete_videos: bool = False) -> int:
        """
        Clear all history records.
        
        Args:
            delete_videos: Whether to also delete all video files.
        
        Returns:
            Number of records deleted.
        """
        count = len(self.records)
        
        if delete_videos:
            for record in self.records:
                if record.video_path:
                    video_path = Path(record.video_path)
                    if video_path.exists():
                        video_path.unlink()
                if record.thumbnail_path:
                    thumb_path = Path(record.thumbnail_path)
                    if thumb_path.exists():
                        thumb_path.unlink()
        
        self.records = []
        self._save_history()
        
        self.logger.info(f"Cleared {count} history records")
        return count
    
    def search_records(self, query: str) -> List[GenerationRecord]:
        """
        Search records by prompt text.
        
        Args:
            query: Search query string.
        
        Returns:
            List of matching records.
        """
        query_lower = query.lower()
        return [
            record for record in self.records
            if query_lower in record.prompt.lower()
        ]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get generation statistics."""
        if not self.records:
            return {
                "total_generations": 0,
                "total_time_hours": 0,
                "avg_generation_time": 0,
            }
        
        total_time = sum(r.generation_time for r in self.records)
        
        return {
            "total_generations": len(self.records),
            "total_time_hours": total_time / 3600,
            "avg_generation_time": total_time / len(self.records),
        }


# Global history manager instance
_history_manager: Optional[HistoryManager] = None


def get_history_manager() -> HistoryManager:
    """Get or create the global history manager instance."""
    global _history_manager
    if _history_manager is None:
        _history_manager = HistoryManager()
    return _history_manager
