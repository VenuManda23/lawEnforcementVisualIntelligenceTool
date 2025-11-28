# Clean and install required packages
!pip uninstall -y diffusers transformers accelerate huggingface_hub peft safetensors
!pip install -q diffusers==0.25.1 transformers==4.36.2 accelerate==0.26.0 huggingface_hub==0.20.3 peft==0.9.0 safetensors==0.4.3

from google.colab import drive
drive.mount('/content/drive')


import torch
from diffusers import StableDiffusionPipeline
from datetime import datetime
import os

# Paths
MODEL_CACHE_DIR = "/content/drive/MyDrive/stable_diffusion_model_cache"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

model_id = "dreamlike-art/dreamlike-photoreal-2.0"

dtype = torch.float16 if torch.cuda.is_available() else torch.float32
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    cache_dir=MODEL_CACHE_DIR,
    torch_dtype=dtype
).to(device)

print(f"[✓] Model loaded on {device} with dtype {dtype}")


from IPython.display import display
import ipywidgets as widgets

# --- Function to build prompts ---
def build_prompt(desc: str):
    default_realistic = (
        "ultra realistic, natural skin tones, high detail, 8k, "
        "50mm photography, cinematic lighting, shallow depth of field"
    )
    positive = f"photo of a {desc}, {default_realistic}"
    negative = "blurry, deformed, cartoon, lowres, bad anatomy, text"
    return positive, negative


# --- Wide text area for user input (Option 1) ---
victim_box = widgets.Textarea(
    placeholder='Enter full suspect description here...',
    description='Description:',
    layout=widgets.Layout(width='90%', height='120px')
)

button = widgets.Button(description="Confirm")
output = widgets.Output()

display(victim_box, button, output)

victim_desc = None

def on_button_click(b):
    global victim_desc
    with output:
        output.clear_output()
        victim_desc = victim_box.value.strip()
        if not victim_desc:
            print("⚠️ Please enter a description before confirming.")
        else:
            print(f"✅ Description saved:\n{victim_desc}")

button.on_click(on_button_click)


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"generated_{timestamp}.png"
file_path = os.path.join(OUTPUTS_DIR, filename)
positive_prompt, negative_prompt = build_prompt(victim_desc)


image = pipe(
    prompt=positive_prompt,
    negative_prompt=negative_prompt,
    guidance_scale=7.5,
    num_inference_steps=60,
    height=512,
    width=512
).images[0]

image.save(file_path)
print(f"[✓] Image generated and saved locally: {file_path}")

drive_output_dir = "/content/drive/MyDrive/GeneratedImages"
os.makedirs(drive_output_dir, exist_ok=True)

drive_file_path = os.path.join(drive_output_dir, filename)
image.save(drive_file_path)
print(f"[✓] Image also saved to Drive: {drive_file_path}")