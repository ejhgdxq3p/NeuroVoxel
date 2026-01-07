"""
NeuroVoxel Gradio Interface
Autonomous Medical Imaging AI Agent Demo
"""

import os
import time
import json
import gradio as gr
from PIL import Image
from src.core import NeuroVoxelAgent


# Initialize agent globally (singleton pattern for efficiency)
print("🚀 Loading NeuroVoxel Agent...")
agent = NeuroVoxelAgent()
print("✅ Agent loaded successfully!\n")


def process_medical_image(image: Image.Image, text_prompt: str) -> tuple:
    """
    Process medical image with NeuroVoxel Agent

    Args:
        image: Input medical image
        text_prompt: Text description of target anatomy

    Returns:
        Tuple of (result_image, metadata_json)
    """
    if image is None:
        return None, json.dumps({"error": "No image provided"}, indent=2)

    if not text_prompt or text_prompt.strip() == "":
        text_prompt = "liver"  # Default

    try:
        # Run inference with timing
        start_time = time.perf_counter()
        result_image, metadata = agent.inference(
            image=image,
            text_prompt=text_prompt.strip(),
            use_sam=True,
            visualize=True
        )
        end_time = time.perf_counter()

        # Add timing information
        metadata["inference_time_ms"] = round((end_time - start_time) * 1000, 2)
        metadata["inference_time_s"] = round(end_time - start_time, 3)

        # Format metadata as JSON
        metadata_json = json.dumps(metadata, indent=2, ensure_ascii=False)

        return result_image, metadata_json

    except Exception as e:
        error_json = json.dumps({
            "error": str(e),
            "status": "failed"
        }, indent=2)
        return None, error_json


# Gradio Interface
with gr.Blocks(
    theme=gr.themes.Soft(),
    title="NeuroVoxel - Medical Imaging AI Agent"
) as demo:
    gr.Markdown(
        """
        # 🧠 NeuroVoxel: Autonomous Medical Imaging Agent

        **Track:** 开源大模型 × GPU 应用创新 | **Hackathon Competition Entry**

        Powered by **Florence-2** (Phrase Grounding) + **SAM 2** (Precise Segmentation)

        ### How to Use:
        1. Upload a medical image (CT, MRI, X-ray, etc.)
        2. Enter the anatomical structure you want to detect (e.g., "liver", "tumor", "lung")
        3. Click "Run Analysis" to get instant segmentation

        ---
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Input")
            input_image = gr.Image(
                label="Medical Image",
                type="pil",
                height=400
            )
            text_prompt = gr.Textbox(
                label="Anatomical Target",
                placeholder="Enter anatomical structure (e.g., liver, tumor, lung)",
                value="liver",
                lines=1
            )
            run_button = gr.Button(
                "🔬 Run Analysis",
                variant="primary",
                size="lg"
            )

            gr.Markdown(
                """
                ### 💡 Example Prompts:
                - `liver` - Detect liver region
                - `tumor` - Identify tumor masses
                - `lung` - Segment lung areas
                - `heart` - Locate heart region
                - `bone` - Detect bone structures
                """
            )

        with gr.Column(scale=1):
            gr.Markdown("### 📊 Results")
            output_image = gr.Image(
                label="Segmentation Result",
                type="pil",
                height=400
            )
            metadata_output = gr.JSON(
                label="Analysis Metadata"
            )

    # Examples
    gr.Markdown("### 📋 Quick Examples")
    gr.Examples(
        examples=[
            [None, "liver"],
            [None, "tumor"],
            [None, "lung"],
            [None, "heart"],
        ],
        inputs=[input_image, text_prompt],
        label="Try these prompts"
    )

    # Event handler
    run_button.click(
        fn=process_medical_image,
        inputs=[input_image, text_prompt],
        outputs=[output_image, metadata_output]
    )

    gr.Markdown(
        """
        ---
        ### 🏆 Competition Information
        - **Track:** 赛道一 - 开源大模型 × GPU 应用创新
        - **Models:** Florence-2 (microsoft/Florence-2-base) + SAM 2 (sam2_hiera_small)
        - **Hardware:** NVIDIA RTX 4090 / A100
        - **License:** Apache 2.0

        ### 📈 Performance
        - **Latency:** < 500ms per image (P50)
        - **Throughput:** ~2-5 FPS
        - **VRAM:** < 8GB

        See `gpu_performance.md` for detailed benchmarks.

        ---

        **NeuroVoxel** © 2026 | [GitHub](https://github.com/yourusername/NeuroVoxel) | [Documentation](./README.md)
        """
    )


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  🧠 NeuroVoxel Gradio Interface")
    print("="*60)
    print("Starting Gradio server...")
    print("Access the interface via the URL printed below.")
    print("="*60 + "\n")

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,  # Create public URL for AutoDL
        show_error=True
    )
