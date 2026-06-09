import torch
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image

cnn = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
cnn.classifier = torch.nn.Identity()
cnn.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

def extract_mri_features(image_path):
    img = Image.open(image_path)
    img = transform(img).unsqueeze(0)

    with torch.no_grad():
        features = cnn(img)

    return features.numpy().flatten()
