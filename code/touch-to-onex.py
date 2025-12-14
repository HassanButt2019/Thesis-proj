import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets

# --- 1.1. Define the LeNet-5 Architecture ---
# Note: Original LeNet-5 uses Tanh and average pooling, and expects 32x32 input.

class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.feature_extractor = nn.Sequential(
            # C1: Input (1x32x32) -> Output (6x28x28)
            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1),
            nn.Tanh(),
            # S2: Subsampling/AvgPool (6x28x28) -> Output (6x14x14)
            nn.AvgPool2d(kernel_size=2, stride=2),
            # C3: Input (6x14x14) -> Output (16x10x10)
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1),
            nn.Tanh(),
            # S4: Subsampling/AvgPool (16x10x10) -> Output (16x5x5)
            nn.AvgPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # C5: Input (16*5*5=400) -> Output (120)
            nn.Linear(in_features=16*5*5, out_features=120),
            nn.Tanh(),
            # F6: Input (120) -> Output (84)
            nn.Linear(in_features=120, out_features=84),
            nn.Tanh(),
            # Output: Input (84) -> Output (10 classes)
            nn.Linear(in_features=84, out_features=10),
        )

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.classifier(x)
        return x

# --- 1.2. Load Model and Weights ---
model = LeNet5()

# **IMPORTANT:** For a real project, you would load trained weights here:
# model.load_state_dict(torch.load('lenet5_trained.pth'))
# For this example, we use random weights.
model.eval()

# --- 1.3. Define Sample Input ---
# Batch size=1, 1 channel (grayscale), 32x32 image (as required by LeNet-5)
dummy_input = torch.randn(1, 1, 32, 32, requires_grad=True)

# --- 1.4. Export to ONNX ---
onnx_filename = "lenet5_mnist.onnx"

# Use the current PyTorch default opset version to avoid conversion issues
print("Exporting model to ONNX...")

try:
    # Export with minimal settings to avoid version conversion issues
    torch.onnx.export(
        model,
        dummy_input,
        onnx_filename,
        export_params=True,
        do_constant_folding=False,  # Disable to avoid optimization issues
        input_names=['input'],
        output_names=['output'],
        verbose=True  # Enable verbose to see what's happening
    )
    print(f"✅ Model successfully exported to {onnx_filename}")
    
except Exception as e:
    print(f"❌ ONNX export failed: {e}")
    print("Trying alternative approach...")
    
    # Try with JIT tracing instead
    try:
        traced_model = torch.jit.trace(model, dummy_input)
        traced_model.save("lenet5_traced.pt")
        print("✅ Model saved as traced PyTorch model (lenet5_traced.pt)")
        
        # Try ONNX export from traced model
        torch.onnx.export(
            traced_model,
            dummy_input,
            onnx_filename,
            export_params=True,
            input_names=['input'],
            output_names=['output']
        )
        print(f"✅ Traced model successfully exported to {onnx_filename}")
        
    except Exception as e2:
        print(f"❌ Traced model export also failed: {e2}")
        print("Manual weight extraction might be needed.")