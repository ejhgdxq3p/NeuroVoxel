#!/usr/bin/env python3
"""
NeuroVoxel Setup Verification Script
Checks all dependencies and system requirements
"""

import sys
import os


def check_python_version():
    """Check Python version"""
    print("🐍 Checking Python version...")
    version = sys.version_info
    if version.major == 3 and version.minor >= 10:
        print(f"   ✅ Python {version.major}.{version.minor}.{version.micro}")
        return True
    else:
        print(f"   ❌ Python {version.major}.{version.minor}.{version.micro} (requires 3.10+)")
        return False


def check_pytorch():
    """Check PyTorch installation and CUDA availability"""
    print("\n🔥 Checking PyTorch...")
    try:
        import torch
        print(f"   ✅ PyTorch {torch.__version__}")

        if torch.cuda.is_available():
            print(f"   ✅ CUDA Available: {torch.version.cuda}")
            print(f"   ✅ GPU Count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   ✅ GPU {i}: {torch.cuda.get_device_name(i)}")
            return True
        else:
            print("   ⚠️  CUDA not available (CPU mode)")
            return False
    except ImportError:
        print("   ❌ PyTorch not installed")
        return False


def check_transformers():
    """Check Transformers library"""
    print("\n🤗 Checking Transformers...")
    try:
        import transformers
        print(f"   ✅ Transformers {transformers.__version__}")
        return True
    except ImportError:
        print("   ❌ Transformers not installed")
        return False


def check_sam2():
    """Check SAM 2 installation"""
    print("\n🎯 Checking SAM 2...")
    try:
        import sam2
        print(f"   ✅ SAM 2 installed")
        return True
    except ImportError:
        print("   ❌ SAM 2 not installed")
        return False


def check_gradio():
    """Check Gradio installation"""
    print("\n🎨 Checking Gradio...")
    try:
        import gradio as gr
        print(f"   ✅ Gradio {gr.__version__}")
        return True
    except ImportError:
        print("   ❌ Gradio not installed")
        return False


def check_monitoring_tools():
    """Check system monitoring tools"""
    print("\n📊 Checking Monitoring Tools...")
    all_ok = True

    try:
        import psutil
        print(f"   ✅ psutil {psutil.__version__}")
    except ImportError:
        print("   ❌ psutil not installed")
        all_ok = False

    try:
        import pynvml
        print(f"   ✅ pynvml installed")
    except ImportError:
        print("   ❌ pynvml not installed")
        all_ok = False

    return all_ok


def check_environment_variables():
    """Check critical environment variables"""
    print("\n🌍 Checking Environment Variables...")
    all_ok = True

    vars_to_check = {
        "HF_HOME": "/root/autodl-tmp/cache/huggingface",
        "TORCH_HOME": "/root/autodl-tmp/cache/torch",
        "PIP_CACHE_DIR": "/root/autodl-tmp/cache/pip"
    }

    for var, expected_path in vars_to_check.items():
        actual = os.environ.get(var)
        if actual:
            if expected_path in actual or "/root/autodl-tmp" in actual:
                print(f"   ✅ {var}={actual}")
            else:
                print(f"   ⚠️  {var}={actual} (not on data disk)")
                all_ok = False
        else:
            print(f"   ❌ {var} not set")
            all_ok = False

    return all_ok


def check_neurovoxel_import():
    """Check if NeuroVoxel can be imported"""
    print("\n🧠 Checking NeuroVoxel Import...")
    try:
        sys.path.insert(0, os.path.dirname(__file__))
        from src import NeuroVoxelAgent
        print(f"   ✅ NeuroVoxelAgent imported successfully")
        return True
    except Exception as e:
        print(f"   ❌ Failed to import: {e}")
        return False


def main():
    """Run all checks"""
    print("="*60)
    print("  NeuroVoxel Setup Verification")
    print("="*60)

    checks = [
        ("Python Version", check_python_version),
        ("PyTorch & CUDA", check_pytorch),
        ("Transformers", check_transformers),
        ("SAM 2", check_sam2),
        ("Gradio", check_gradio),
        ("Monitoring Tools", check_monitoring_tools),
        ("Environment Variables", check_environment_variables),
        ("NeuroVoxel Import", check_neurovoxel_import),
    ]

    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"   ❌ Error during check: {e}")
            results.append((name, False))

    # Summary
    print("\n" + "="*60)
    print("  Summary")
    print("="*60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {name}")

    print("="*60)
    print(f"Passed: {passed}/{total}")

    if passed == total:
        print("\n🎉 All checks passed! You're ready to run NeuroVoxel.")
        print("\nNext steps:")
        print("  1. Run benchmark: python -m src.benchmark")
        print("  2. Launch Gradio: python app.py")
        return 0
    else:
        print("\n⚠️  Some checks failed. Please review the errors above.")
        print("\nTroubleshooting:")
        print("  1. Run: bash init_project.sh")
        print("  2. Activate: conda activate /root/autodl-tmp/conda_envs/neurovoxel")
        print("  3. Reinstall: pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())
