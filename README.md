# LLM.265: Video Codecs are Secretly Tensor Codecs

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2407.00467-red)](https://arxiv.org/abs/2407.00467)
[![Conference](https://img.shields.io/badge/MICRO%202025-Accepted-green)](https://www.microarch.org/micro57/)

## Key Features

- **Hardware-accelerated model compression** using NVIDIA video codecs (HEVC/H.264)
- **Variable bitrate encoding** for optimal compression-quality trade-offs
- **Plug-and-play** weight replacement for existing LLM models
- **Minimal accuracy degradation** with significant compression ratios

## System Requirements

### Hardware Requirements
- **NVIDIA GPU** with NVENC/NVDEC support (Volta architecture or newer)
- **CUDA Compute Capability**: 7.5 or higher
- **Tested On**: Nvidia L20, L40S, RTX3090, A5000, A4000

### Software Requirements
- **Python**: 3.8 or newer
- **CUDA**: 11.8 or newer
- **NVIDIA Video Codec SDK**: 12.1.14 (included in vendor/)
- **PyTorch**: 2.0.0 or newer with CUDA support

## Installation

### Using UV (Recommended)

```bash
# Clone the repository
git clone <repository-url>
cd llm265

# Install using UV
uv sync

# Build the CUDA extensions
uv run python setup.py develop
```

### Manual Installation

```bash
# Install dependencies
pip install torch>=2.0.0 transformers>=4.20.0 tqdm datasets 
pip install "lm_eval[vllm]==0.4.2" sentencepiece protobuf pandas matplotlib seaborn numpy scipy safetensors

# Build CUDA extensions
python setup.py develop
```

## Usage

### Basic Compression and Evaluation

The main script compresses a Llama-3-8B model using variable bitrate encoding and evaluates it on the PIQA dataset:

```bash
# Using UV
uv run llm265-compress --codec hevc --output_json results.json

# Or directly with Python
uv run python -m llm265.utils.eval_compress_quarot_model_variable_bitrate_llama3 --codec hevc --output_json results.json
```

### Advanced Configuration

```bash
# Custom bitrate ranges
uv run llm265-compress \
    --model_id meta-llama/Meta-Llama-3-8B \
    --mlp_bitrate_start 1.0 \
    --mlp_bitrate_end 10.0 \
    --attn_bitrate_start 1.0 \
    --attn_bitrate_end 10.0 \
    --bitrate_max_multiplier 10.0 \
    --codec hevc \
    --output_json results.json
```

### Supported Codecs
- `hevc`: HEVC/H.265 (recommended for higher throughput)
- `h264`: H.264/AVC (wider compatibility)

## Paper Reference

If you use this code in your research, please cite:

```bibtex
@inproceedings{llm265,
  title={LLM.265: Video Codecs are Secretly Tensor Codecs}, 
  author={Ceyu Xu and Yongji Wu and Xinyu Yang and Beidi Chen and Matthew Lentz and Danyang Zhuo and Lisa Wu Wills},
  year = {2025},
  publisher = {Association for Computing Machinery},
  address = {Seoul, Korea},
  booktitle = {Proceedings of the 56th Annual IEEE/ACM International Symposium on Microarchitecture},
  location = {Seoul, Korea},
  series = {MICRO '25},
  note = {Preprint available at arXiv:2407.00467 [cs.LG]},
  url = {https://arxiv.org/abs/2407.00467}
}
```

## License
This project is licensed under the Apache License 2.0. See LICENSE file for details.

**Important Note:** The author reserves certain additional rights as specified in the [LICENSE_EXCEPTIONS](LICENSE_EXCEPTIONS) file. These exceptions allow the author to license parts of the project under proprietary terms and engage in closed-source collaborations with third parties.

