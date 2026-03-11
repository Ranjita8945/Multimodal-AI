import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration
from diffusers import StableDiffusionPipeline
from PIL import Image
import torch

# -----------------------------
# 1. Image Captioning (BLIP direct)
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

def generate_caption(image):
    inputs = processor(images=image, return_tensors="pt").to(device)
    out = blip_model.generate(**inputs)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption


# -----------------------------
# 2. Text-to-Image (Stable Diffusion)
# -----------------------------
sd_pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
).to(device)

def text_to_image(prompt):
    image = sd_pipe(prompt).images[0]
    return image


# -----------------------------
# 3. Gradio Interface
# -----------------------------
with gr.Blocks() as demo:
    with gr.Tab("Image Captioning"):
        img_input = gr.Image(type="pil", label="Upload an image")
        caption_output = gr.Textbox(label="Generated Caption")
        img_button = gr.Button("Generate Caption")
        img_button.click(fn=generate_caption, inputs=img_input, outputs=caption_output)

    with gr.Tab("Text to Image"):
        text_input = gr.Textbox(label="Enter a text prompt")
        img_output = gr.Image(label="Generated Image")
        txt_button = gr.Button("Generate Image")
        txt_button.click(fn=text_to_image, inputs=text_input, outputs=img_output)

demo.launch()