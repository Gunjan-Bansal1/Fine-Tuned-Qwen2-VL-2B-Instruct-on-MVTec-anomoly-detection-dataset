# Multimodal Product Inspection AI

An AI-powered **industrial product inspection system** that analyzes product images and automatically generates a structured defect inspection report using a fine-tuned vision-language model.

This project demonstrates how **multimodal AI models can be adapted for manufacturing quality control**, enabling automated visual inspection of products such as bottles, screws, and industrial components.

---

# Project Overview

In modern manufacturing, product inspection is often performed manually by human operators. This process can be:

* Time-consuming
* Error-prone
* Difficult to scale in high-volume production lines

This project proposes an **AI-driven inspection assistant** that can analyze product images and generate structured reports describing:

* Product category
* Detected defects
* Severity level
* Recommended action

The system leverages a **vision-language model** to understand both image content and textual instructions.

---

# Problem Statement

Quality control in manufacturing industries requires identifying defects such as:

* Surface scratches
* Structural cracks
* Deformations
* Contamination
* Missing components

Manual inspection suffers from several challenges:

* Human fatigue
* Inconsistent judgments
* Slow inspection speed
* High labor cost

The goal of this project is to build an **AI-based inspection system capable of analyzing industrial product images and generating structured inspection reports automatically.**

---

# Solution

We build a **multimodal AI pipeline** capable of understanding images and generating natural language reports.

The system:

1. Accepts an image of an industrial product.
2. Uses a **vision-language model** to analyze the image.
3. Generates a **structured inspection report** describing the product condition.

The report includes:

```
Product Category
Defect Detected
Defect Type
Severity
Recommendation
Explanation
```

---

# Model Architecture

This project uses the following technologies:

### Base Model

Qwen2-VL-2B-Instruct

A powerful **Vision-Language Model (VLM)** capable of understanding both images and text prompts.

Capabilities:

* Image reasoning
* Multimodal conversation
* Visual grounding
* Instruction following

---

### Fine-Tuning Strategy

Instead of full model training, we use:

PEFT

Specifically **LoRA (Low-Rank Adaptation)** to efficiently adapt the base model to the defect inspection task.

Advantages:

* Requires much less GPU memory
* Faster training
* Smaller trained model
* Easier deployment

---

# Model Optimization

To reduce memory usage during inference, we apply:

### Quantization

Using:

BitsAndBytes

The model is loaded in **4-bit precision**, which allows running large models on smaller GPUs or CPU environments.

Benefits:

* Reduced memory usage
* Faster inference
* Lower hardware requirements

---

# System Architecture

```
Product Image
      │
      ▼
Image Preprocessing
      │
      ▼
Vision-Language Model (Qwen2-VL)
      │
      ▼
LoRA Adapter (Fine-Tuned Knowledge)
      │
      ▼
Text Generation
      │
      ▼
Structured Inspection Report
```

---

# Dataset

The training dataset contains images of industrial products with corresponding inspection descriptions.

Example dataset components:

* Industrial product images
* Defect annotations
* Inspection reports

Due to size constraints, the full dataset is not included in this repository.
```

---

# Training Pipeline

Training was performed using the following steps:

### 1. Dataset Preparation

* Product images collected from industrial inspection scenarios
* Inspection descriptions generated and formatted
* Multimodal training format created

---

### 2. Prompt Engineering

Each training sample was formatted as:

```
User:
Analyze this product image and generate an inspection report.

Assistant:
(Product inspection report)
```

---

### 3. LoRA Fine-Tuning

Using PEFT LoRA:

* Base model frozen
* Only small adapter layers trained
* Efficient adaptation to inspection task

---

### Training Benefits

* Faster training
* Smaller model size
* Reduced GPU memory usage

---

# Inference Pipeline

The inference pipeline performs the following steps:

1. Accepts an uploaded product image
2. Converts image to RGB format
3. Formats multimodal prompt
4. Sends image + prompt to the model
5. Generates structured inspection report
6. Displays output through the UI

---

# User Interface

The project includes a web interface built with:

Gradio

Features:

* Upload product images
* Run inspection
* Generate structured report
* View results instantly

---

# Example Output

Example generated report:

```
Product Category: Glass Bottle
Defect Detected: No
Defect Type: None
Severity: None
Recommendation: Accept
Explanation: The bottle surface and rim appear intact with no visible cracks or scratches.
```

---

# Project Structure

```
multimodal-product-inspection-ai
│
├── app.py
├── requirements.txt
├── README.md
│
├── lora_adapter
│   ├── adapter_config.json
│   └── adapter_model.safetensors
│
├── notebooks
│   └── training_notebook.ipynb
│
└── sample_images
    └── test_bottle.jpg
```

---

# Installation

Clone the repository:

```
git clone https://github.com/YOUR_USERNAME/multimodal-product-inspection-ai.git
cd multimodal-product-inspection-ai
```

Install dependencies:

```
pip install -r requirements.txt
```

Run the application:

```
python app.py
```

---

# Live Demo

A deployed demo is available via Hugging Face Spaces:

```
([Add your Hugging Face Space link here](https://gunjanbansalds-multimodel-product-inspection-ai.hf.space/?__theme=light&deep_link=tSTFecgaAA8))
```

---

# Technologies Used

* Python
* PyTorch
* Transformers
* PEFT
* LoRA Fine-Tuning
* Vision-Language Models
* Quantization
* Gradio

---


## Model Performance Comparison

To evaluate the impact of fine-tuning, we compared the base vision-language model with the LoRA-adapted model on industrial product inspection tasks.

### Before Fine-Tuning (Base Model)

The base model produced generic descriptions rather than structured inspection reports.

Example output:

```
The image appears to show the top of a dark bottle. The object looks intact and appears to be a glass container.
```

Limitations observed:

* No structured inspection format
* No defect classification
* Hallucinated product details
* Generic visual descriptions

---

### After Fine-Tuning (LoRA Adapted Model)

After LoRA fine-tuning, the model learned to generate structured inspection reports.

Example output:

```
Product Category: Glass Bottle
Defect Detected: No
Defect Type: None
Severity: None
Recommendation: Accept
Explanation: The bottle rim and surface appear intact with no visible cracks or scratches.
```

Improvements observed:

* Structured inspection reports
* Consistent output format
* Reduced hallucination
* Improved defect reasoning

---

### Summary of Improvements

| Feature                          | Base Model | Fine-Tuned Model |
| -------------------------------- | ---------- | ---------------- |
| Structured Output                | ❌          | ✅                |
| Defect Identification            | ❌          | ✅                |
| Industrial Context Understanding | Limited    | Improved         |
| Inspection Recommendation        | ❌          | ✅                |

These results demonstrate how parameter-efficient fine-tuning significantly improves domain-specific reasoning for industrial inspection tasks.

---

# Results

The system successfully demonstrates:

* Automated product inspection
* Multimodal reasoning
* Structured defect reporting

Key outcomes:

* Efficient fine-tuning using LoRA
* Reduced memory footprint using quantization
* Interactive inspection interface

---

# Future Improvements

Possible improvements include:

* Training on larger industrial datasets
* Real-time camera inspection
* Defect localization (bounding boxes)
* Integration with manufacturing pipelines
* Multi-product inspection support

---

# Applications

This system can be used in:

* Manufacturing quality control
* Industrial automation
* Smart factories
* Automated product verification
* AI-based inspection systems

---

# Author

Gunjan Bansal

Machine Learning / AI Engineer

---

# License

This project is released under the MIT License.
