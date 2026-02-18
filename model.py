import torchvision.models as models

# loading pretrained DenseNet121 model
model = models.densenet121(pretrained=True)
# prepare model for inference
model.eval()