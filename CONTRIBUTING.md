# Contributing to NeuroVoxel

Thank you for your interest in contributing to NeuroVoxel! This document provides guidelines for contributing to the project.

## 🤝 How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- Clear description of the bug
- Steps to reproduce
- Expected vs actual behavior
- Environment details (GPU, CUDA version, Python version)
- Error messages or logs

### Suggesting Enhancements

We welcome feature suggestions! Please create an issue with:
- Clear description of the proposed feature
- Use case and benefits
- Possible implementation approach (optional)

### Pull Requests

1. **Fork the Repository**
   ```bash
   git clone https://github.com/yourusername/NeuroVoxel.git
   cd NeuroVoxel
   ```

2. **Create a Feature Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Your Changes**
   - Follow the existing code style
   - Add tests if applicable
   - Update documentation

4. **Test Your Changes**
   ```bash
   # Run benchmark to ensure no performance regression
   python -m src.benchmark

   # Test the Gradio interface
   python app.py
   ```

5. **Commit Your Changes**
   ```bash
   git add .
   git commit -m "Add: Clear description of your changes"
   ```

6. **Push and Create PR**
   ```bash
   git push origin feature/your-feature-name
   ```
   Then create a Pull Request on GitHub.

## 📝 Code Style

### Python Style Guide

- Follow [PEP 8](https://pep8.org/)
- Use type hints where appropriate
- Maximum line length: 100 characters
- Use meaningful variable names

### Documentation

- Add docstrings to all functions and classes
- Use Google-style docstrings
- Update README.md for significant changes

Example:
```python
def process_image(image: Image.Image, prompt: str) -> Tuple[Image.Image, Dict]:
    """
    Process medical image with AI agent.

    Args:
        image: Input PIL Image
        prompt: Text description of target anatomy

    Returns:
        Tuple of (result_image, metadata_dict)
    """
    pass
```

## 🧪 Testing

### Unit Tests

Add tests for new features:
```python
# tests/test_core.py
def test_neurovoxel_agent():
    agent = NeuroVoxelAgent()
    assert agent.device in ["cuda", "cpu"]
```

### Performance Tests

Ensure no performance regression:
```bash
python -m src.benchmark
```

Compare results with baseline in `gpu_performance.md`.

## 🏗️ Project Structure

When adding new features, follow this structure:
```
src/
├── core.py           # Core agent logic
├── benchmark.py      # Performance testing
├── models/           # Model-specific code (if needed)
├── utils/            # Utility functions
└── __init__.py
```

## 📦 Dependencies

When adding new dependencies:
1. Add to `requirements.txt`
2. Specify minimum version
3. Test installation on clean environment
4. Update Docker if needed

## 🐳 Docker

If you modify Docker configuration:
1. Test build: `docker build -t neurovoxel:test -f docker/Dockerfile .`
2. Test run: `docker run --gpus all -p 7860:7860 neurovoxel:test`
3. Verify Gradio interface works

## 📊 Performance Guidelines

Maintain performance standards:
- Latency (P50): < 500ms
- VRAM usage: < 8GB
- Throughput: > 2 FPS

Run benchmarks before submitting PRs that affect performance.

## 🔒 Security

- Never commit API keys or credentials
- Use environment variables for sensitive data
- Review dependencies for vulnerabilities

## 📄 License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.

## 💬 Questions?

- Open a GitHub issue
- Start a discussion
- Contact maintainers

## ✨ Recognition

Contributors will be acknowledged in:
- README.md Contributors section
- CHANGELOG.md for each release

Thank you for contributing to NeuroVoxel!
