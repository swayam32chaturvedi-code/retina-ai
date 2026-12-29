import albumentations as A
import torch
from albumentations.pytorch import ToTensorV2
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from .data import preprocess, read_image

def build_model(pretrained=True):
    m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 5)
    return m

def transforms(train=False):
    aug = [A.HorizontalFlip(), A.VerticalFlip(), A.Rotate(limit=180, border_mode=0),
           A.RandomBrightnessContrast(0.15, 0.15, p=0.5)] if train else []
    return A.Compose(aug + [A.Normalize(), ToTensorV2()])

class Fundus(torch.utils.data.Dataset):
    def __init__(self, df, train=False):
        self.df, self.tf = df.reset_index(drop=True), transforms(train)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        row = self.df.iloc[i]
        return self.tf(image=preprocess(read_image(row.path)))["image"], int(row.diagnosis)
