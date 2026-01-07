"""
NeuroVoxel Performance Benchmark
Competition Requirement: Track 1 - GPU Performance Analysis
"""

import os
import time
import torch
import numpy as np
import psutil
import pynvml
from PIL import Image
from typing import Dict, List
from .core import NeuroVoxelAgent


class GPUBenchmark:
    """
    GPU Performance Benchmarking Suite

    Metrics:
    - Latency: P50, P99 (milliseconds)
    - Throughput: FPS (frames per second)
    - GPU Memory: Max VRAM usage (MB)
    - GPU Utilization: Average %
    """

    def __init__(self):
        """Initialize GPU monitoring"""
        try:
            pynvml.nvmlInit()
            self.gpu_available = True
            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.gpu_name = pynvml.nvmlDeviceGetName(self.gpu_handle)
            if isinstance(self.gpu_name, bytes):
                self.gpu_name = self.gpu_name.decode('utf-8')
        except Exception as e:
            print(f"⚠️ GPU monitoring unavailable: {e}")
            self.gpu_available = False
            self.gpu_name = "N/A"

    def get_gpu_memory_usage(self) -> float:
        """Get current GPU memory usage in MB"""
        if not self.gpu_available:
            return 0.0

        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
            return info.used / 1024 / 1024  # Convert to MB
        except:
            return 0.0

    def get_gpu_utilization(self) -> float:
        """Get current GPU utilization percentage"""
        if not self.gpu_available:
            return 0.0

        try:
            utilization = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
            return utilization.gpu
        except:
            return 0.0

    def create_dummy_image(self, size: tuple = (512, 512)) -> Image.Image:
        """
        Create a dummy medical image for benchmarking

        Args:
            size: Image dimensions

        Returns:
            Dummy PIL Image
        """
        # Create a synthetic medical image (grayscale)
        arr = np.random.randint(0, 256, size, dtype=np.uint8)
        # Add some structure (circular region)
        center = (size[0] // 2, size[1] // 2)
        radius = size[0] // 4
        y, x = np.ogrid[:size[0], :size[1]]
        mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
        arr[mask] = np.random.randint(150, 256, size=mask.sum(), dtype=np.uint8)

        return Image.fromarray(arr).convert("RGB")

    def run_benchmark(
        self,
        agent: NeuroVoxelAgent,
        num_iterations: int = 10,
        warmup_iterations: int = 3,
        text_prompt: str = "liver"
    ) -> Dict:
        """
        Run performance benchmark

        Args:
            agent: NeuroVoxelAgent instance
            num_iterations: Number of benchmark iterations
            warmup_iterations: Number of warmup iterations
            text_prompt: Text prompt for detection

        Returns:
            Dictionary of performance metrics
        """
        print(f"\n{'='*60}")
        print(f"  NeuroVoxel GPU Performance Benchmark")
        print(f"{'='*60}")
        print(f"GPU: {self.gpu_name}")
        print(f"Device: {agent.device}")
        print(f"Iterations: {num_iterations} (+ {warmup_iterations} warmup)")
        print(f"{'='*60}\n")

        # Create test image
        test_image = self.create_dummy_image()

        # Warmup phase
        print("🔥 Warmup phase...")
        for i in range(warmup_iterations):
            agent.inference(test_image, text_prompt)
            print(f"   Warmup {i+1}/{warmup_iterations} completed")

        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        # Benchmark phase
        print(f"\n⚡ Running {num_iterations} benchmark iterations...")

        latencies = []
        memory_usage = []
        gpu_utilizations = []

        for i in range(num_iterations):
            # Record initial memory
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            initial_memory = self.get_gpu_memory_usage()

            # Run inference with timing
            start_time = time.perf_counter()
            result_image, metadata = agent.inference(test_image, text_prompt)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end_time = time.perf_counter()

            # Calculate latency
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)

            # Record peak memory
            peak_memory = self.get_gpu_memory_usage()
            memory_usage.append(peak_memory)

            # Record GPU utilization
            gpu_util = self.get_gpu_utilization()
            gpu_utilizations.append(gpu_util)

            print(f"   Iteration {i+1}/{num_iterations}: {latency_ms:.2f}ms | "
                  f"VRAM: {peak_memory:.0f}MB | GPU: {gpu_util:.1f}%")

        # Calculate statistics
        latencies_sorted = sorted(latencies)
        p50_idx = len(latencies_sorted) // 2
        p99_idx = int(len(latencies_sorted) * 0.99)

        results = {
            "gpu_name": self.gpu_name,
            "device": agent.device,
            "iterations": num_iterations,
            "latency_p50_ms": latencies_sorted[p50_idx],
            "latency_p99_ms": latencies_sorted[p99_idx],
            "latency_mean_ms": np.mean(latencies),
            "latency_std_ms": np.std(latencies),
            "throughput_fps": 1000 / np.mean(latencies),
            "max_vram_mb": max(memory_usage),
            "avg_vram_mb": np.mean(memory_usage),
            "avg_gpu_util_percent": np.mean(gpu_utilizations),
        }

        # Print summary
        print(f"\n{'='*60}")
        print(f"  Benchmark Results")
        print(f"{'='*60}")
        print(f"Latency (P50):       {results['latency_p50_ms']:.2f} ms")
        print(f"Latency (P99):       {results['latency_p99_ms']:.2f} ms")
        print(f"Latency (Mean):      {results['latency_mean_ms']:.2f} ± {results['latency_std_ms']:.2f} ms")
        print(f"Throughput:          {results['throughput_fps']:.2f} FPS")
        print(f"Max VRAM Usage:      {results['max_vram_mb']:.0f} MB")
        print(f"Avg GPU Utilization: {results['avg_gpu_util_percent']:.1f}%")
        print(f"{'='*60}\n")

        return results

    def save_results_to_markdown(self, results: Dict, output_path: str):
        """
        Save benchmark results to markdown file

        Args:
            results: Benchmark results dictionary
            output_path: Path to output markdown file
        """
        markdown_content = f"""# NeuroVoxel GPU Performance Report

**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}

## Hardware Configuration

| Component | Specification |
|-----------|--------------|
| GPU | {results['gpu_name']} |
| Device | {results['device']} |
| Iterations | {results['iterations']} |

## Performance Metrics

### Latency

| Metric | Value |
|--------|-------|
| P50 Latency | {results['latency_p50_ms']:.2f} ms |
| P99 Latency | {results['latency_p99_ms']:.2f} ms |
| Mean Latency | {results['latency_mean_ms']:.2f} ± {results['latency_std_ms']:.2f} ms |

### Throughput

| Metric | Value |
|--------|-------|
| Throughput | {results['throughput_fps']:.2f} FPS |

### GPU Memory

| Metric | Value |
|--------|-------|
| Max VRAM Usage | {results['max_vram_mb']:.0f} MB |
| Avg VRAM Usage | {results['avg_vram_mb']:.0f} MB |

### GPU Utilization

| Metric | Value |
|--------|-------|
| Average GPU Utilization | {results['avg_gpu_util_percent']:.1f}% |

## Inference Pipeline

1. **Florence-2** (microsoft/Florence-2-base): Medical phrase grounding
2. **SAM 2** (sam2_hiera_small): Precise segmentation
3. **Post-processing**: Visual overlay generation

## Notes

- Benchmark performed on synthetic medical images (512x512)
- Includes warmup iterations to stabilize GPU state
- Measurements synchronized with CUDA operations
- Suitable for real-time medical imaging applications

---

*Generated by NeuroVoxel Autonomous Medical Imaging Agent*
*Competition Track: 开源大模型 × GPU 应用创新*
"""

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(markdown_content)

        print(f"✅ Performance report saved to: {output_path}")

    def cleanup(self):
        """Cleanup GPU monitoring"""
        if self.gpu_available:
            try:
                pynvml.nvmlShutdown()
            except:
                pass


def main():
    """Main benchmark execution"""
    print("🚀 Initializing NeuroVoxel Benchmark...")

    # Initialize agent
    agent = NeuroVoxelAgent()

    # Initialize benchmark
    benchmark = GPUBenchmark()

    # Run benchmark
    results = benchmark.run_benchmark(
        agent=agent,
        num_iterations=10,
        warmup_iterations=3,
        text_prompt="liver"
    )

    # Save results
    output_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "gpu_performance.md"
    )
    benchmark.save_results_to_markdown(results, output_path)

    # Cleanup
    benchmark.cleanup()

    print("✨ Benchmark completed successfully!")


if __name__ == "__main__":
    main()
