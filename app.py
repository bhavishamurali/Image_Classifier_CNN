import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

st.set_page_config(page_title="Shape Classifier AI", page_icon="📐")
st.title("📐 Quick CNN Image Classifier Portal")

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

@st.cache_resource
def load_weights():
    model = QuickCNN()
    model.load_state_dict(torch.load('outputs/shape_model.pth', map_location='cpu'))
    model.eval()
    return model

try:
    model = load_weights()
    uploaded_file = st.file_uploader("Drop an image of a square or circle...", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        img = Image.open(uploaded_file).convert('RGB')
        st.image(img, caption="Uploaded View", width=200)
        tensor = transforms.Compose([transforms.Resize((32,32)), transforms.ToTensor()])(img).unsqueeze(0)
        out = model(tensor)
        prediction = "Circle" if torch.argmax(out, 1).item() == 1 else "Square"
        st.success(f"🎯 Network Prediction Result: **{prediction}**")
except Exception as e:
    st.error("Please run 'python train_model.py' in your terminal first.")