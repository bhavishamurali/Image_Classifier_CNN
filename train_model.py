import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from PIL import Image, ImageDraw

os.makedirs('outputs', exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("🚀 Generating simple shape data (Squares vs Circles)...")
def make_shapes(num_samples=200):
    images, labels = [], []
    for _ in range(num_samples):
        img = Image.new('RGB', (32, 32), color=(0, 0, 0))
        draw = ImageDraw.Draw(img)
        label = np.random.choice([0, 1]) # 0: Square, 1: Circle
        x1, y1 = np.random.randint(2, 6), np.random.randint(2, 6)
        x2, y2 = np.random.randint(26, 30), np.random.randint(26, 30)
        
        if label == 0:
            draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0))
        else:
            draw.ellipse([x1, y1, x2, y2], fill=(0, 0, 255))
            
        images.append(np.array(img).transpose(2, 0, 1) / 255.0)
        labels.append(label)
    return torch.tensor(np.array(images), dtype=torch.float32), torch.tensor(np.array(labels), dtype=torch.long)

X_train, y_train = make_shapes(400)

class QuickCNN(nn.Module):
    def __init__(self):
        super(QuickCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 16 * 16, 2)
        )
    def forward(self, x): return self.classifier(self.features(x))

model = QuickCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

print("🔥 Training the CNN model layout...")
for epoch in range(5):
    optimizer.zero_grad()
    loss = criterion(model(X_train.to(device)), y_train.to(device))
    loss.backward()
    optimizer.step()
    print(f"Epoch [{epoch+1}/5] Loss: {loss.item():.4f}")

torch.save(model.state_dict(), 'outputs/shape_model.pth')
print("🎉 Model successfully built and saved into 'outputs/shape_model.pth'!")