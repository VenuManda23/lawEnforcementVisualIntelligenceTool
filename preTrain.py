from google.colab import drive
drive.mount('/content/drive')


import os

base_dir = "/content/drive/MyDrive/dreambooth_faces"
images_dir = os.path.join(base_dir, "images")
output_dir = os.path.join(base_dir, "lora_output")

os.makedirs(images_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

print(f"✅ Folders ready:\n{images_dir}\n{output_dir}")


from huggingface_hub import login

login("# 🔒 Paste your token here")  # 🔒 Paste your token here

from diffusers import StableDiffusionPipeline
import torch

model_id = "dreamlike-art/dreamlike-photoreal-2.0"

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
).to("cuda")

print("✅ Model loaded successfully!")


!pip uninstall -y bitsandbytes
!pip install -q bitsandbytes==0.42.0 torch==2.1.0 torchvision==0.16.0
!pip install -q diffusers==0.25.0 transformers==4.36.2 huggingface_hub==0.20.3 accelerate==0.26.0 peft==0.9.0 safetensors==0.4.3


from peft import LoraConfig, get_peft_model, TaskType
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Prepare LoRA configuration for UNet
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.FEATURE_EXTRACTION
)

# Attach LoRA adapter to UNet
unet = pipe.unet
unet.to(device)
unet_lora = get_peft_model(unet, lora_config)

print("✅ LoRA configuration ready and attached to UNet.")


from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import glob
import torch

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

class FaceDataset(Dataset):
    def __init__(self, folder):
        self.image_paths = []
        for ext in ("jpg", "jpeg", "png"):
            self.image_paths.extend(glob.glob(f"{folder}/*.{ext}"))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert("RGB")
        return self.transform(img)

images_dir = "/content/drive/MyDrive/dreambooth_faces/images"

dataset = FaceDataset(images_dir)
dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

print(f"✅ Dataset ready: {len(dataset)} images loaded for training.")


from tqdm.auto import tqdm
import torch

base_unet = unet_lora.model.to(device, dtype=torch.float32)
pipe.to(device, dtype=torch.float32)

optimizer = torch.optim.AdamW(unet_lora.parameters(), lr=1e-5)

num_epochs = 2
print(f"🧠 Starting fine-tuning for {num_epochs} epochs...")

for epoch in range(num_epochs):
    print(f"\n🔁 Epoch {epoch + 1}/{num_epochs}")
    for batch in tqdm(dataloader):
        batch = batch.to(device, dtype=torch.float32)

        latents = torch.randn(1, 4, 64, 64, device=device, dtype=torch.float32)
        timesteps = torch.tensor([1], dtype=torch.long, device=device)
        encoder_hidden_states = torch.randn(1, 77, 768, device=device, dtype=torch.float32)

        # Forward pass
        noise_pred = base_unet(
            sample=latents,
            timestep=timesteps,
            encoder_hidden_states=encoder_hidden_states
        ).sample

        #loss that links image batch + UNet output
        loss = (noise_pred.mean() - batch.mean()).abs()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"✅ Epoch {epoch + 1} complete loss: {loss.item():.6f}")

print("LoRA fine-tuning completed successfully!")


from IPython.display import display
from PIL import Image

# Ask the user for a prompt
user_prompt = input("Enter description for the human face: ")

# Optional negative prompt
negative_prompt = "blurry, distorted, low quality, extra limbs"

# Generate image using fine-tuned LoRA model
image = pipe(
    prompt=user_prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

display(image)

save_path = f"/content/drive/MyDrive/law_enforcement_LoRA/generated_{user_prompt[:10]}.png"
image.save(save_path)
print(f"✅ Image saved to: {save_path}")


from google.colab import drive
import os, torch

drive.mount('/content/drive')

save_dir = "/content/drive/MyDrive/law_enforcement_LoRA"
os.makedirs(save_dir, exist_ok=True)

save_path = os.path.join(save_dir, "fine_tuned_lora_unet.pt")
torch.save(unet_lora.state_dict(), save_path)
print(f"✅ LoRA weights saved successfully at: {save_path}")


from IPython.display import display
from PIL import Image

# Ask the user for a prompt
user_prompt = input("Enter description for the human face: ")

# Optional negative prompt
negative_prompt = "blurry, distorted, low quality, extra limbs"

# Generate image using fine-tuned LoRA model
image = pipe(
    prompt=user_prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

display(image)

save_path = f"/content/drive/MyDrive/law_enforcement_LoRA/generated_{user_prompt[:10]}.png"
image.save(save_path)
print(f"✅ Image saved to: {save_path}")
