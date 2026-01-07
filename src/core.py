"""
NeuroVoxel Core Agent
Integrates Florence-2 for medical phrase grounding and SAM 2 for precise segmentation
"""

import os
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForCausalLM
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import cv2
from typing import Tuple, List, Dict, Optional
import warnings

warnings.filterwarnings("ignore")


class NeuroVoxelAgent:
    """
    Autonomous Medical Imaging AI Agent

    Pipeline:
    1. Florence-2 (microsoft/Florence-2-base): Phrase Grounding on medical images
    2. Extract bounding boxes from detected anatomical structures
    3. SAM 2 (sam2_hiera_small): High-precision segmentation based on boxes
    4. Visual overlay generation with transparent masks
    """

    def __init__(
        self,
        florence_model: str = "microsoft/Florence-2-base",
        sam_checkpoint: str = "sam2_hiera_small.pt",
        sam_config: str = "sam2_hiera_s.yaml",
        device: Optional[str] = None,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize NeuroVoxel Agent

        Args:
            florence_model: HuggingFace model ID for Florence-2
            sam_checkpoint: SAM 2 checkpoint filename
            sam_config: SAM 2 configuration file
            device: Device to run inference on (auto-detected if None)
            cache_dir: Cache directory for models (uses HF_HOME env var if None)
        """
        # Device setup
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Cache directory (critical for AutoDL)
        if cache_dir is None:
            cache_dir = os.environ.get("HF_HOME", "/root/autodl-tmp/cache/huggingface")
        self.cache_dir = cache_dir

        print(f"🚀 Initializing NeuroVoxel Agent...")
        print(f"   Device: {self.device}")
        print(f"   Cache Directory: {self.cache_dir}")

        # Load Florence-2
        print(f"📦 Loading Florence-2 Model: {florence_model}")
        self.florence_processor = AutoProcessor.from_pretrained(
            florence_model,
            trust_remote_code=True,
            cache_dir=self.cache_dir
        )
        self.florence_model = AutoModelForCausalLM.from_pretrained(
            florence_model,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            cache_dir=self.cache_dir
        ).to(self.device)
        print(f"   ✅ Florence-2 loaded successfully")

        # Load SAM 2
        print(f"📦 Loading SAM 2 Model: {sam_checkpoint}")
        try:
            # SAM 2 checkpoint path (will be downloaded automatically if not present)
            sam2_checkpoint_path = self._get_sam2_checkpoint(sam_checkpoint)
            sam2_config_path = f"sam2_hiera_s"  # Config name without .yaml

            self.sam_model = build_sam2(
                sam2_config_path,
                sam2_checkpoint_path,
                device=self.device
            )
            self.sam_predictor = SAM2ImagePredictor(self.sam_model)
            print(f"   ✅ SAM 2 loaded successfully")
        except Exception as e:
            print(f"   ⚠️ SAM 2 loading failed: {e}")
            print(f"   Using fallback mode (Florence-2 only)")
            self.sam_model = None
            self.sam_predictor = None

        print(f"✨ NeuroVoxel Agent Ready!\n")

    def _get_sam2_checkpoint(self, checkpoint_name: str) -> str:
        """
        Get SAM 2 checkpoint path, download if necessary

        Args:
            checkpoint_name: Name of the checkpoint file

        Returns:
            Path to the checkpoint
        """
        # Check in cache directory
        cache_path = os.path.join(self.cache_dir, "sam2", checkpoint_name)
        if os.path.exists(cache_path):
            return cache_path

        # Check in current directory
        if os.path.exists(checkpoint_name):
            return checkpoint_name

        # Download from SAM 2 repository
        os.makedirs(os.path.join(self.cache_dir, "sam2"), exist_ok=True)

        # For now, use local path if SAM 2 is installed
        # Users should download checkpoints manually or via SAM 2 installation
        import sam2
        sam2_root = os.path.dirname(os.path.dirname(sam2.__file__))
        checkpoint_path = os.path.join(sam2_root, "checkpoints", checkpoint_name)

        if os.path.exists(checkpoint_path):
            return checkpoint_path

        # Fallback: return the name and let SAM 2 handle it
        return checkpoint_name

    def _resize_image(self, image: Image.Image, max_size: int = 1024) -> Tuple[Image.Image, float]:
        """
        Resize large images to save VRAM while maintaining aspect ratio

        Args:
            image: Input PIL Image
            max_size: Maximum dimension size

        Returns:
            Resized image and scale factor
        """
        width, height = image.size
        max_dim = max(width, height)

        if max_dim <= max_size:
            return image, 1.0

        scale = max_size / max_dim
        new_width = int(width * scale)
        new_height = int(height * scale)

        resized = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        return resized, scale

    def _run_florence_grounding(
        self,
        image: Image.Image,
        text_prompt: str
    ) -> Dict:
        """
        Run Florence-2 phrase grounding

        Args:
            image: Input image
            text_prompt: Text description of target anatomy

        Returns:
            Grounding results with bounding boxes
        """
        task = "<CAPTION_TO_PHRASE_GROUNDING>"
        prompt = f"{task} {text_prompt}"

        inputs = self.florence_processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        ).to(self.device, torch.bfloat16 if self.device == "cuda" else torch.float32)

        with torch.no_grad():
            generated_ids = self.florence_model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                num_beams=3
            )

        result = self.florence_processor.batch_decode(
            generated_ids,
            skip_special_tokens=False
        )[0]

        parsed = self.florence_processor.post_process_generation(
            result,
            task=task,
            image_size=(image.width, image.height)
        )

        return parsed.get(task, {})

    def _boxes_to_sam_input(self, boxes: List[List[float]]) -> torch.Tensor:
        """
        Convert bounding boxes to SAM 2 input format

        Args:
            boxes: List of [x1, y1, x2, y2] boxes

        Returns:
            Tensor of boxes in SAM format
        """
        if not boxes:
            return None

        return torch.tensor(boxes, dtype=torch.float32, device=self.device)

    def _create_mask_overlay(
        self,
        image: Image.Image,
        masks: np.ndarray,
        boxes: List[List[float]],
        labels: List[str],
        alpha: float = 0.5
    ) -> Image.Image:
        """
        Create visual overlay with transparent masks

        Args:
            image: Original image
            masks: Segmentation masks (N, H, W)
            boxes: Bounding boxes
            labels: Text labels for each detection
            alpha: Transparency of mask overlay

        Returns:
            Image with overlay
        """
        # Convert to RGB if needed
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Create overlay
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)

        # Color palette for different structures
        colors = [
            (255, 0, 0),      # Red
            (0, 255, 0),      # Green
            (0, 0, 255),      # Blue
            (255, 255, 0),    # Yellow
            (255, 0, 255),    # Magenta
            (0, 255, 255),    # Cyan
        ]

        # Draw masks and boxes
        for idx, (mask, box, label) in enumerate(zip(masks, boxes, labels)):
            color = colors[idx % len(colors)]

            # Create colored mask
            mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
            colored_mask = Image.new("RGB", image.size, color)
            overlay = Image.composite(colored_mask, overlay, mask_img)

            # Draw bounding box
            x1, y1, x2, y2 = box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

            # Draw label
            draw.text((x1, y1 - 20), label, fill=color)

        # Blend with original
        result = Image.blend(image, overlay, alpha)

        return result

    def inference(
        self,
        image: Image.Image,
        text_prompt: str,
        use_sam: bool = True,
        visualize: bool = True
    ) -> Tuple[Image.Image, Dict]:
        """
        Run complete inference pipeline

        Args:
            image: Input medical image
            text_prompt: Text description of target anatomy (e.g., "liver", "tumor")
            use_sam: Whether to use SAM 2 for segmentation
            visualize: Whether to create visual overlay

        Returns:
            Result image and metadata dictionary
        """
        # Resize image if too large
        processed_image, scale = self._resize_image(image)

        # Step 1: Florence-2 Phrase Grounding
        grounding_result = self._run_florence_grounding(processed_image, text_prompt)

        if not grounding_result or "bboxes" not in grounding_result:
            # No detections found
            return image, {
                "status": "no_detection",
                "message": f"No '{text_prompt}' detected in the image",
                "detections": 0
            }

        boxes = grounding_result["bboxes"]
        labels = grounding_result.get("labels", [f"{text_prompt}_{i}" for i in range(len(boxes))])

        metadata = {
            "status": "success",
            "detections": len(boxes),
            "labels": labels,
            "boxes": boxes,
            "image_scale": scale
        }

        # Step 2: SAM 2 Segmentation (if available and requested)
        if use_sam and self.sam_predictor is not None:
            # Convert image to numpy array for SAM
            image_np = np.array(processed_image)

            # Set image for SAM predictor
            self.sam_predictor.set_image(image_np)

            # Convert boxes to SAM format
            sam_boxes = self._boxes_to_sam_input(boxes)

            # Predict masks
            masks, scores, _ = self.sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=sam_boxes,
                multimask_output=False
            )

            # masks shape: (N, 1, H, W) -> (N, H, W)
            masks = masks[:, 0, :, :]

            metadata["segmentation_scores"] = scores.tolist()
            metadata["mask_count"] = len(masks)
        else:
            # Fallback: create simple box-based masks
            masks = []
            for box in boxes:
                mask = np.zeros((processed_image.height, processed_image.width), dtype=bool)
                x1, y1, x2, y2 = map(int, box)
                mask[y1:y2, x1:x2] = True
                masks.append(mask)
            masks = np.array(masks)
            metadata["segmentation_method"] = "box_fallback"

        # Step 3: Visualization
        if visualize:
            result_image = self._create_mask_overlay(
                processed_image,
                masks,
                boxes,
                labels,
                alpha=0.4
            )
        else:
            result_image = processed_image

        return result_image, metadata

    def __repr__(self) -> str:
        return f"NeuroVoxelAgent(device={self.device}, sam_enabled={self.sam_predictor is not None})"
