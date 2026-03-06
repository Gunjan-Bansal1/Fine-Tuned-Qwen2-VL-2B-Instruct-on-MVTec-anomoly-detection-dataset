<div align="center">

# 🔬 Multimodal Product Inspection AI

### *AI-Powered Industrial Defect Detection & Structured Report Generation*

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-FFD21E?style=for-the-badge)](https://huggingface.co)
[![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)](https://gradio.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

<br/>

> An AI-powered **industrial product inspection system** that analyzes product images and automatically generates structured defect inspection reports using a **fine-tuned vision-language model** — bringing the power of multimodal AI to manufacturing quality control.

<br/>

**[🚀 Try Live Demo](https://gunjanbansalds-multimodel-product-inspection-ai.hf.space/?__theme=light&deep_link=tSTFecgaAA8)** &nbsp;|&nbsp; **[📓 Training Notebook](#training-pipeline)** &nbsp;|&nbsp; **[📦 Model Architecture](#model-architecture)**

</div>

---

## 📌 Table of Contents

| # | Section |
|---|---------|
| 1 | [Project Overview](#-project-overview) |
| 2 | [Problem Statement](#-problem-statement) |
| 3 | [Solution](#-solution) |
| 4 | [Model Architecture](#-model-architecture) |
| 5 | [System Architecture](#-system-architecture) |
| 6 | [Dataset](#-dataset) |
| 7 | [Training Pipeline](#-training-pipeline) |
| 8 | [Inference Pipeline](#-inference-pipeline) |
| 9 | [Model Performance Comparison](#-model-performance-comparison) |
| 10 | [Results](#-results) |
| 11 | [User Interface](#-user-interface) |
| 12 | [Project Structure](#-project-structure) |
| 13 | [Installation](#-installation) |
| 14 | [Technologies Used](#-technologies-used) |
| 15 | [Future Improvements](#-future-improvements) |
| 16 | [Applications](#-applications) |
| 17 | [Author](#-author) |

---

## 🏭 Project Overview

In modern manufacturing, product inspection is often performed manually by human operators. This process can be:

| Challenge | Impact |
|-----------|--------|
| ⏱️ Time-consuming | Slows down production throughput |
| ⚠️ Error-prone | Leads to quality escapes |
| 📈 Hard to scale | Bottleneck in high-volume lines |

This project proposes an **AI-driven inspection assistant** that can analyze product images and generate structured reports describing:

- 🏷️ **Product category**
- 🔍 **Detected defects**
- ⚡ **Severity level**
- ✅ **Recommended action**

The system leverages a **vision-language model** to understand both image content and textual instructions, eliminating the manual overhead.

---

## ❗ Problem Statement

Quality control in manufacturing industries requires identifying defects such as:

```
🔴  Surface scratches       🟠  Structural cracks
🟡  Deformations            🟣  Contamination
🔵  Missing components
```

**Manual inspection suffers from several critical challenges:**

| Problem | Description |
|---------|-------------|
| 😴 Human fatigue | Operators miss defects after long shifts |
| 🔄 Inconsistent judgments | Different results between operators |
| 🐢 Slow inspection speed | Cannot match production line pace |
| 💰 High labor cost | Dedicated QC staff per line |

> **Goal:** Build an **AI-based inspection system** capable of analyzing industrial product images and generating structured inspection reports — **automatically, consistently, and at scale.**

---

## 💡 Solution

We build a **multimodal AI pipeline** capable of understanding images and generating natural language inspection reports.

**The system flow:**

```
1. 🖼️  Accept an image of an industrial product
2. 🧠  Use a vision-language model to analyze the image
3. 📋  Generate a structured inspection report
```

**The generated report includes:**

```yaml
Product Category:  <product type>
Defect Detected:   Yes / No
Defect Type:       <type of defect or None>
Severity:          Low / Medium / High / None
Recommendation:    Accept / Reject / Reinspect
Explanation:       <human-readable reasoning>
```

---

## 🧠 Model Architecture

### 🔷 Base Model — Qwen2-VL-2B-Instruct

A powerful **Vision-Language Model (VLM)** capable of understanding both images and text prompts.

| Capability | Description |
|------------|-------------|
| 🖼️ Image Reasoning | Understands visual content semantically |
| 💬 Multimodal Conversation | Processes image + text together |
| 📍 Visual Grounding | Locates and identifies objects |
| 📝 Instruction Following | Responds to structured prompts |

---

### ⚡ Fine-Tuning Strategy — PEFT + LoRA

Instead of full model training, we use **LoRA (Low-Rank Adaptation)** via PEFT to efficiently adapt the base model to the defect inspection task.

```
Full Fine-Tuning:  ████████████████████  Billions of params updated
LoRA Fine-Tuning:  ██░░░░░░░░░░░░░░░░░░  Only adapter layers trained
```

**LoRA Advantages:**

| Benefit | Detail |
|---------|--------|
| 💾 Less GPU memory | Adapter layers are tiny |
| ⚡ Faster training | Only adapters backpropagate |
| 📦 Smaller saved model | Only adapter weights saved |
| 🚀 Easier deployment | Drop adapter onto any base model |

---

## ⚙️ Model Optimization

### 🔢 4-bit Quantization via BitsAndBytes

To reduce memory usage during inference, the model is loaded in **4-bit precision**, which allows running large models on smaller GPUs or even CPU environments.

| Benefit | Detail |
|---------|--------|
| 💾 Reduced memory usage | ~4× less VRAM vs FP32 |
| ⚡ Faster inference | Lower data movement overhead |
| 🖥️ Lower hardware requirements | Runs on consumer GPUs |

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                                                          │
│   📸 Product Image (Input)                               │
│          │                                               │
│          ▼                                               │
│   🔄 Image Preprocessing (RGB Conversion + Formatting)   │
│          │                                               │
│          ▼                                               │
│   🤖 Vision-Language Model (Qwen2-VL-2B-Instruct)        │
│          │                                               │
│          ▼                                               │
│   🔧 LoRA Adapter (Fine-Tuned Inspection Knowledge)      │
│          │                                               │
│          ▼                                               │
│   ✍️  Text Generation Engine                             │
│          │                                               │
│          ▼                                               │
│   📋 Structured Inspection Report (Output)               │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

---

## 📊 Dataset

The training dataset contains images of industrial products with corresponding inspection descriptions.

| Component | Description |
|-----------|-------------|
| 🖼️ Industrial product images | Bottles, screws, components, etc. |
| 🏷️ Defect annotations | Labelled defect types and locations |
| 📝 Inspection reports | Structured text targets for training |

> ℹ️ Due to size constraints, the full dataset is not included in this repository.

---

## 🏋️ Training Pipeline

### Step 1 — Dataset Preparation

- Product images collected from industrial inspection scenarios
- Inspection descriptions generated and formatted
- Multimodal training format (image + text pairs) created

---

### Step 2 — Prompt Engineering

Each training sample was structured as a multimodal conversation:

```
👤 User:
   Analyze this product image and generate an inspection report.
   [IMAGE]

🤖 Assistant:
   Product Category: ...
   Defect Detected: ...
   Defect Type: ...
   Severity: ...
   Recommendation: ...
   Explanation: ...
```

---

### Step 3 — LoRA Fine-Tuning

```
Base Model  ──────────────────►  Frozen (no gradient updates)
                                         │
LoRA Adapters ──────────────────►  Trained (lightweight)
                                         │
                                         ▼
                              Inspection-Aware Model
```

**Training Benefits:**

| Metric | Improvement |
|--------|-------------|
| ⚡ Training speed | Significantly faster |
| 📦 Model size | Adapter only (~MBs vs GBs) |
| 💾 GPU memory | Drastically reduced |

---

## 🔮 Inference Pipeline

```
Step 1 ──► 🖼️  Accept uploaded product image
Step 2 ──► 🔄  Convert image to RGB format
Step 3 ──► 📝  Format multimodal prompt (image + instruction)
Step 4 ──► 🤖  Send image + prompt to fine-tuned model
Step 5 ──► ✍️  Generate structured inspection report
Step 6 ──► 🖥️  Display output through Gradio UI
```

---

## 📈 Model Performance Comparison

### ❌ Before Fine-Tuning — Base Model

The base model produced **generic descriptions** rather than structured inspection reports.

```
Output:
"The image appears to show the top of a dark bottle. 
 The object looks intact and appears to be a glass container."
```

**Limitations observed:**

- ❌ No structured inspection format
- ❌ No defect classification
- ❌ Hallucinated product details
- ❌ Generic visual descriptions

---

### ✅ After Fine-Tuning — LoRA Adapted Model

After LoRA fine-tuning, the model learned to generate **precise, structured inspection reports**.

```yaml
Product Category:  Glass Bottle
Defect Detected:   No
Defect Type:       None
Severity:          None
Recommendation:    Accept
Explanation:       The bottle rim and surface appear intact 
                   with no visible cracks or scratches.
```

**Improvements observed:**

- ✅ Structured inspection reports with consistent format
- ✅ Accurate defect classification
- ✅ Reduced hallucination
- ✅ Improved domain-specific reasoning

---

### 📊 Summary of Improvements

| Feature | Base Model | Fine-Tuned Model |
|---------|:----------:|:----------------:|
| Structured Output | ❌ | ✅ |
| Defect Identification | ❌ | ✅ |
| Industrial Context Understanding | 🟡 Limited | ✅ Improved |
| Inspection Recommendation | ❌ | ✅ |
| Consistent Output Format | ❌ | ✅ |

> These results demonstrate how **parameter-efficient fine-tuning significantly improves domain-specific reasoning** for industrial inspection tasks without retraining the entire model.

---

## 🏆 Results

The system successfully demonstrates:

| Outcome | Details |
|---------|---------|
| 🤖 Automated product inspection | End-to-end, no human input required |
| 🧠 Multimodal reasoning | Combines visual + textual understanding |
| 📋 Structured defect reporting | Consistent, parseable output format |
| 💾 Efficient fine-tuning | LoRA keeps memory footprint minimal |
| ⚡ Quantized inference | 4-bit model runs on modest hardware |
| 🖥️ Interactive interface | Gradio UI for real-time inspection |

---

## 🖥️ User Interface

The project includes a web interface built with **Gradio**.

```
┌─────────────────────────────────────────┐
│       Multimodal Product Inspector       │
├─────────────────────────────────────────┤
│                                         │
│   [ 📤 Upload Product Image ]           │
│                                         │
│   [ 🔍 Run Inspection ]                 │
│                                         │
├─────────────────────────────────────────┤
│   📋 Inspection Report:                 │
│                                         │
│   Product Category:  Glass Bottle       │
│   Defect Detected:   No                 │
│   Severity:          None               │
│   Recommendation:    ✅ Accept          │
│                                         │
└─────────────────────────────────────────┘
```

**Features:**
- 📤 Upload any product image
- 🚀 One-click inspection run
- 📋 Instantly generated structured report
- 🌐 Accessible via browser

---

## 📂 Project Structure

```
multimodal-product-inspection-ai/
│
├── 📄 app.py                        # Main Gradio application
├── 📄 requirements.txt              # Python dependencies
├── 📄 README.md                     # Project documentation
│
├── 📁 lora_adapter/                 # Fine-tuned LoRA weights
│   ├── adapter_config.json          # LoRA adapter configuration
│   └── adapter_model.safetensors   # Trained adapter weights
│
├── 📁 notebooks/                    # Training notebooks
│   └── training_notebook.ipynb     # Full training pipeline
│
└── 📁 sample_images/               # Test images
    └── test_bottle.jpg             # Example product image
```

---

## 🚀 Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/multimodal-product-inspection-ai.git
cd multimodal-product-inspection-ai
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the application

```bash
python app.py
```

> 🌐 The Gradio interface will launch and be accessible at `http://localhost:7860`

---

## 🌐 Live Demo

A deployed demo is available on **Hugging Face Spaces**:

**👉 [Launch Live Demo](https://gunjanbansalds-multimodel-product-inspection-ai.hf.space/?__theme=light&deep_link=tSTFecgaAA8)**

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| 🐍 Python | Core programming language |
| 🔥 PyTorch | Deep learning framework |
| 🤗 Transformers | Model loading and inference |
| 🎛️ PEFT | Parameter-efficient fine-tuning |
| 🔬 LoRA | Low-rank adaptation strategy |
| 👁️ Qwen2-VL | Vision-language base model |
| 🗜️ BitsAndBytes | 4-bit quantization |
| 🎨 Gradio | Interactive web UI |

---

## 🔭 Future Improvements

| Feature | Description |
|---------|-------------|
| 📚 Larger datasets | Train on broader industrial data |
| 📹 Real-time camera | Live inspection from camera feed |
| 📦 Defect localization | Bounding box prediction for defects |
| 🔗 Pipeline integration | Connect to MES / ERP manufacturing systems |
| 🏭 Multi-product support | Extend to more product categories |

---

## 🏗️ Applications

This system can be deployed in:

```
🏭  Manufacturing quality control
🤖  Industrial automation
🏙️  Smart factories
✅  Automated product verification
🔍  AI-based inspection systems
```

---

## 👨‍💻 Author

<div align="center">

### **Gunjan Bansal**
*Machine Learning / AI Engineer*

[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-FFD21E?style=for-the-badge)](https://huggingface.co/Gunjan-Bansal1)

</div>

---

## 📄 License

This project is released under the **MIT License** — free for personal and commercial use.

---

<div align="center">

*Built with ❤️ using Vision-Language Models, LoRA Fine-Tuning, and the power of multimodal AI*

⭐ **Star this repository if you found it useful!** ⭐

</div>
