import gradio as gr
import torch
from PIL import Image

from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel
from transformers import BitsAndBytesConfig


# -----------------------------
# Model Setup
# -----------------------------

base_model = "Qwen/Qwen2-VL-2B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)

processor = AutoProcessor.from_pretrained(base_model)

model = AutoModelForImageTextToText.from_pretrained(
    base_model,
    quantization_config=bnb_config,
    device_map="auto"
)

model = PeftModel.from_pretrained(model, "./lora_adapter")


# -----------------------------
# Prediction Function
# -----------------------------

def predict(image):

    image = Image.open(image).convert("RGB")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": """
Analyze this industrial product image and generate a structured inspection report.
Return ONLY in this format:
Product Category:
Defect Detected:
Defect Type:
Severity:
Recommendation:
Explanation:
"""
                }
            ]
        }
    ]

    # Apply Qwen chat template
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():

        output = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=0.2
        )

    result = processor.decode(output[0], skip_special_tokens=True)

    # Remove system/user template text
    if "assistant" in result:
        result = result.split("assistant")[-1].strip()

    return result


# -----------------------------
# Gradio Interface
# -----------------------------

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="filepath", label="Upload Product Image"),
    outputs=gr.Textbox(label="Inspection Report", lines=12),
    title="Multimodal Product Inspection AI",
    description="Upload an industrial product image to detect product defects."
)

demo.launch()