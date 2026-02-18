import torch
import torchvision.transforms as transforms
from PIL import Image
import json

from model import model

# loading ImageNet classes
with open("misc/imagenet_class_index.json", "r") as f:
    class_idx = json.load(f)

# helper function to preprocess images for inference on DenseNet121
def preprocess_image(image: Image.Image):

    # converts non RGB images to RGB for DenseNet models
    if image.mode != 'RGB':
        image = image.convert('RGB')

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transform(image).unsqueeze(0)  # adding batch dimension


# helper function to classify image using DenseNet121 and return the label
def classify_image(image: Image.Image) -> str:
    # preprocess the image
    img_tensor = preprocess_image(image)

    with torch.no_grad():
        # get predictions from DenseNet121 model
        outputs = model(img_tensor)
        _, predicted_class_idx = torch.max(outputs, 1)

    # map predicted class index to the actual label
    label = class_idx[str(predicted_class_idx.item())][1]  # class index -> label name
    return label