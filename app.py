
import os
import torch
from flask import Flask, render_template, request
from PIL import Image
from torchvision import transforms
from src.models.proposed import ProposedSR

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load our trained Stage 3 model
model = ProposedSR(scale=4)

checkpoint = torch.load(
    "checkpoints/stage3_best.pth",
    map_location=device
)

model.load_state_dict(checkpoint)
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])


@app.route("/", methods=["GET", "POST"])
def home():
    original_image = None
    enhanced_image = None

    if request.method == "POST":
        file = request.files.get("image")

        if file and file.filename:
            image = Image.open(file).convert("L")

            original_path = os.path.join(
                UPLOAD_FOLDER, file.filename
            )
            image.save(original_path)

            input_tensor = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(input_tensor).clamp(0, 1)

            output_image = transforms.ToPILImage()(output[0, 0].cpu())

            enhanced_path = os.path.join(
                RESULT_FOLDER, "enhanced.png"
            )
            output_image.save(enhanced_path)

            original_image = original_path
            enhanced_image = enhanced_path

    return render_template(
        "index.html",
        original=original_image,
        enhanced=enhanced_image
    )


if __name__ == "__main__":
    app.run(debug=True)
