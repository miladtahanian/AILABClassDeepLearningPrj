import os
import torch
from PIL import Image
from torchvision import models

# ---------------------------------
# Load Pretrained ResNet18
# ---------------------------------
print("Loading model...")

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

model.eval()

# ImageNet class names
class_names = weights.meta["categories"]

# Preprocessing pipeline
transform = weights.transforms()

# ---------------------------------
# Prediction Function
# ---------------------------------
def predict_image(image_path):

    if not os.path.exists(image_path):
        print(f"\nError: File not found -> {image_path}")
        return

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"\nCould not open image: {e}")
        return

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)

    probabilities = torch.nn.functional.softmax(
        output[0],
        dim=0
    )

    top5_prob, top5_catid = torch.topk(
        probabilities,
        5
    )

    print("\n" + "=" * 60)
    print("TOP 5 PREDICTIONS")
    print("=" * 60)

    for i in range(5):
        print(
            f"{i+1}. "
            f"{class_names[top5_catid[i]]:<30} "
            f"{top5_prob[i].item()*100:.2f}%"
        )

    print("\nMost Likely Prediction:")
    print(
        f"{class_names[top5_catid[0]]} "
        f"({top5_prob[0].item()*100:.2f}%)"
    )

    print("=" * 60)


# ---------------------------------
# Main Program
# ---------------------------------
if __name__ == "__main__":

    print("\nEnter image path:")
    image_path = input("> ").strip()

    predict_image(image_path)