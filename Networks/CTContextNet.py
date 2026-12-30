
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SEResNext50


class SEResNext50FeatureExtractor(SEResNext50):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.last_linear = nn.Identity()
        self.fc = nn.Linear(2048, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.linear = nn.Linear(32, 4)

    def forward(self, x):

        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.adaptive_avg_pool(x)
        x = torch.flatten(x, 1)
        features = x
        x = self.fc(x)
        x = self.bn2(x)
        x = self.relu2(x)
        logits = self.linear(x)
        hazards = torch.sigmoid(logits)
        survs = torch.cumprod(1 - hazards, dim=1)
        Y = F.softmax(logits, dim=1)

        return features, hazards, survs, Y
