##### Document prepared by:
> - **Name**: Raoof Altaher
> - **Email**: raltaher@datanextstep.com
> - **Role**: AI software developer, Data Next Step
> - **Date**: 3 Jan 2026
  
# Qwen3-VL 2B-BF16 Deployment Guide

## Model Overview

**Qwen3-VL 2B** is the most powerful vision-language model in the Qwen family, developed by Qwen team at Alibaba Cloud. It's specifically designed for edge deployment on consumer hardware (laptops, Raspberry Pi, mobile devices).

### Key Capabilities

#### Visual Understanding
- **Advanced OCR**: Supports 32 languages with robust performance in low light, blur, and tilted text conditions
- **Document Parsing**: Powerful parsing of documents including text, layout positions, and HTML format
- **Visual Localization**: Accurate object grounding using bounding boxes or points in different formats

#### Video & Long Context
- **Native 256K Context**: Expandable to 1M tokens - can process hundreds of pages, entire textbooks, or 2-hour videos
- **Second-Level Indexing**: Remembers everything and retrieves details accurately down to the exact second in videos
- **Video Understanding**: Enhanced video OCR, long video understanding, and video grounding

#### Advanced Features
- **Visual Agent**: Operates PC/mobile GUIs - recognizes elements, understands functions, invokes tools, completes tasks
- **Visual Coding**: Generates Draw.io/HTML/CSS/JS code from images/videos
- **Spatial Reasoning**: Advanced 3D grounding for spatial understanding and embodied AI
- **Text Understanding**: Performance on text-only tasks matches Qwen3-235B-A22B - a true "text-grounded, multimodal powerhouse"

#### Architecture Innovations
- **Interleaved-MRoPE**: Full-frequency allocation over time, width, and height for enhanced long-horizon video reasoning
- **DeepStack**: Fuses multi-level ViT features to capture fine-grained details and sharpen image-text alignment
- **Text-Timestamp Alignment**: Precise, timestamp-grounded event localization for stronger video temporal modeling

### Model Specifications
- **Parameters**: 2.13B
- **Quantization**: Q4_K_M (BF16 via Ollama)
- **Model Size**: ~1.9GB
- **License**: Apache 2.0
- **Context Length**: 256K tokens (expandable to 1M)
- **Supported Formats**: Text, Images, Video (interleaved)

## 1. Pull and Run Ollama Container with GPU

```bash
docker run -d \
  --name qwen3-vl-server \
  --gpus all \
  -p 11434:11434 \
  -v ollama-data:/root/.ollama \
  ollama/ollama
```

## 2. Pull the Qwen3-VL Model

```bash
docker exec qwen3-vl-server ollama pull qwen3-vl:2b
```

## 3. Docker Compose Configuration

```yaml
version: '3.8'

services:
  qwen3-vl:
    image: ollama/ollama
    container_name: qwen3-vl-server
    ports:
      - "11434:11434"
    volumes:
      - ollama-data:/root/.ollama
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    networks:
      - app-network

  backend:
    # your backend config
    networks:
      - app-network

volumes:
  ollama-data:
    driver: local

networks:
  app-network:
    driver: bridge
```

## 4. API Endpoints

| Endpoint Type | URL | Use Case |
|---------------|-----|----------|
| **Ollama Native** | `http://qwen3-vl-server:11434/api/generate` | From Docker network |
| **OpenAI Compatible** | `http://qwen3-vl-server:11434/v1/chat/completions` | From Docker network |
| **Host Access** | `http://localhost:11434/v1/chat/completions` | From local machine |

## 5. Usage from Backend Composer

```python
# Python example
import requests

response = requests.post(
    "http://qwen3-vl-server:11434/v1/chat/completions",
    json={
        "model": "qwen3-vl:2b",
        "messages": [{"role": "user", "content": "Hello"}]
    }
)
```

```javascript
// Node.js example
const response = await fetch("http://qwen3-vl-server:11434/v1/chat/completions", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    model: "qwen3-vl:2b",
    messages: [{ role: "user", content: "Hello" }]
  })
});
```

**Container Details:**
- **Model**: Qwen3-VL 2B (BF16 precision via Ollama)
- **Port**: 11434
- **GPU**: CUDA enabled
- **Storage**: Persistent volume `ollama-data`
- **Network**: Shared Docker network for inter-service communication

## 6. Model Parameters and Tuning

### Core Parameters
- **`temperature`** (0.0-2.0, default: 0.8) - Controls randomness. Lower = more focused/deterministic, higher = more creative/random
- **`top_p`** (0.0-1.0, default: 0.9) - Nucleus sampling. Controls diversity by cumulative probability
- **`top_k`** (integer, default: 40) - Limits vocabulary to top K tokens
- **`max_tokens`** / **`num_predict`** (integer, default: 128) - Maximum tokens to generate
- **`repeat_penalty`** (default: 1.1) - Penalizes repetition (>1.0 reduces repeats)

### Advanced Parameters
- **`seed`** (integer) - For reproducible outputs
- **`stop`** (array of strings) - Stop sequences to end generation
- **`presence_penalty`** (-2.0 to 2.0) - Penalizes tokens based on presence
- **`frequency_penalty`** (-2.0 to 2.0) - Penalizes tokens based on frequency
- **`mirostat`** (0, 1, or 2) - Perplexity control algorithm
- **`mirostat_tau`** (default: 5.0) - Target perplexity for mirostat
- **`mirostat_eta`** (default: 0.1) - Learning rate for mirostat

### Context Parameters
- **`num_ctx`** (integer, default: 2048) - Context window size
- **`num_keep`** (integer) - Number of tokens to keep from initial prompt
- **`num_batch`** (integer, default: 512) - Batch size for processing

### Example with Parameters (OpenAI Compatible)

```python
# Python example with tuning parameters
response = requests.post(
    "http://qwen3-vl-server:11434/v1/chat/completions",
    json={
        "model": "qwen3-vl:2b",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 512,
        "repeat_penalty": 1.2,
        "seed": 42
    }
)
```

```javascript
// Node.js example with tuning parameters
const response = await fetch("http://qwen3-vl-server:11434/v1/chat/completions", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    model: "qwen3-vl:2b",
    messages: [{ role: "user", content: "Hello" }],
    temperature: 0.7,
    top_p: 0.9,
    max_tokens: 512,
    repeat_penalty: 1.2
  })
});
```

### Example with Parameters (Ollama Native API)

```python
# Ollama native API format
response = requests.post(
    "http://qwen3-vl-server:11434/api/generate",
    json={
        "model": "qwen3-vl:2b",
        "prompt": "Hello",
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "num_predict": 512,
            "repeat_penalty": 1.2,
            "seed": 42,
            "num_ctx": 4096
        }
    }
)
```

### Quick Tuning Tips
- **More deterministic**: `temperature=0.1-0.3`
- **Balanced**: `temperature=0.7-0.8`
- **More creative**: `temperature=1.0-1.5`
- **Reduce repetition**: Increase `repeat_penalty` to 1.2-1.5
- **Longer context**: Increase `num_ctx` (up to model's max)

## 7. Server Status and Logs

### Server Configuration
The Ollama server runs with the following environment configuration:

```bash
OLLAMA_CONTEXT_LENGTH: 4096
OLLAMA_DEBUG: INFO
OLLAMA_FLASH_ATTENTION: false
OLLAMA_GPU_OVERHEAD: 0
OLLAMA_HOST: http://0.0.0.0:11434
OLLAMA_KEEP_ALIVE: 5m0s
OLLAMA_MAX_LOADED_MODELS: 0
OLLAMA_MAX_QUEUE: 512
OLLAMA_MODELS: /root/.ollama/models
OLLAMA_NUM_PARALLEL: 1
```

### Monitoring Commands
```bash
# Check container status
docker ps -a | grep qwen3-vl-server

# View real-time logs
docker logs -f qwen3-vl-server

# Check GPU utilization
docker exec qwen3-vl-server nvidia-smi

# List available models
docker exec qwen3-vl-server ollama list
```
