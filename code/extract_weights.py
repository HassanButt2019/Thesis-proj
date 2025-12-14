#!/usr/bin/env python3
"""
Extract PyTorch model weights and generate C header files for bare-metal deployment.
This script extracts all weights and biases from the LeNet-5 model and creates
C arrays that can be used directly in embedded systems.
"""

import torch
import torch.nn as nn
import numpy as np

# Import the LeNet-5 model from the original script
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

def array_to_c_string(arr, name, indent="    "):
    """Convert numpy array to C array initialization string"""
    flat_arr = arr.flatten()
    c_str = f"const float {name}[{len(flat_arr)}] = {{\n"
    
    # Format values in rows of 8 for readability
    for i in range(0, len(flat_arr), 8):
        row = flat_arr[i:i+8]
        c_str += indent + ", ".join(f"{val:.6f}f" for val in row)
        if i + 8 < len(flat_arr):
            c_str += ","
        c_str += "\n"
    
    c_str += "};\n\n"
    return c_str

def extract_and_generate_weights():
    """Extract weights from LeNet-5 model and generate C header file"""
    
    # Create model instance
    model = LeNet5()
    
    # For demonstration, we'll use random weights (replace with model.load_state_dict() for real weights)
    model.eval()
    
    print("Extracting weights from LeNet-5 model...")
    
    # Start building the header file content
    header_content = """// model_weights_generated.h
// Auto-generated weights for LeNet-5 MNIST classifier
// Generated from PyTorch model

#ifndef MODEL_WEIGHTS_GENERATED_H
#define MODEL_WEIGHTS_GENERATED_H

#include "custom_types.h"

"""
    
    # Extract Conv2d layer 1 (C1)
    conv1 = model.feature_extractor[0]  # First Conv2d layer
    conv1_weight = conv1.weight.detach().numpy()  # Shape: [6, 1, 5, 5]
    conv1_bias = conv1.bias.detach().numpy()      # Shape: [6]
    
    header_content += f"// C1 Layer: Conv2d(1 -> 6, kernel=5x5)\n"
    header_content += f"// Weight shape: {list(conv1_weight.shape)}\n"
    header_content += array_to_c_string(conv1_weight, "C1_WEIGHTS")
    header_content += f"// Bias shape: {list(conv1_bias.shape)}\n"
    header_content += array_to_c_string(conv1_bias, "C1_BIASES")
    
    # Extract Conv2d layer 2 (C3)
    conv3 = model.feature_extractor[3]  # Second Conv2d layer
    conv3_weight = conv3.weight.detach().numpy()  # Shape: [16, 6, 5, 5]
    conv3_bias = conv3.bias.detach().numpy()      # Shape: [16]
    
    header_content += f"// C3 Layer: Conv2d(6 -> 16, kernel=5x5)\n"
    header_content += f"// Weight shape: {list(conv3_weight.shape)}\n"
    header_content += array_to_c_string(conv3_weight, "C3_WEIGHTS")
    header_content += f"// Bias shape: {list(conv3_bias.shape)}\n"
    header_content += array_to_c_string(conv3_bias, "C3_BIASES")
    
    # Extract Linear layer 1 (C5)
    fc1 = model.classifier[1]  # First Linear layer
    fc1_weight = fc1.weight.detach().numpy()  # Shape: [120, 400]
    fc1_bias = fc1.bias.detach().numpy()      # Shape: [120]
    
    header_content += f"// C5 Layer: Linear(400 -> 120)\n"
    header_content += f"// Weight shape: {list(fc1_weight.shape)}\n"
    header_content += array_to_c_string(fc1_weight, "C5_WEIGHTS")
    header_content += f"// Bias shape: {list(fc1_bias.shape)}\n"
    header_content += array_to_c_string(fc1_bias, "C5_BIASES")
    
    # Extract Linear layer 2 (F6)
    fc2 = model.classifier[3]  # Second Linear layer
    fc2_weight = fc2.weight.detach().numpy()  # Shape: [84, 120]
    fc2_bias = fc2.bias.detach().numpy()      # Shape: [84]
    
    header_content += f"// F6 Layer: Linear(120 -> 84)\n"
    header_content += f"// Weight shape: {list(fc2_weight.shape)}\n"
    header_content += array_to_c_string(fc2_weight, "F6_WEIGHTS")
    header_content += f"// Bias shape: {list(fc2_bias.shape)}\n"
    header_content += array_to_c_string(fc2_bias, "F6_BIASES")
    
    # Extract Output layer
    output = model.classifier[5]  # Output Linear layer
    output_weight = output.weight.detach().numpy()  # Shape: [10, 84]
    output_bias = output.bias.detach().numpy()      # Shape: [10]
    
    header_content += f"// Output Layer: Linear(84 -> 10)\n"
    header_content += f"// Weight shape: {list(output_weight.shape)}\n"
    header_content += array_to_c_string(output_weight, "OUTPUT_WEIGHTS")
    header_content += f"// Bias shape: {list(output_bias.shape)}\n"
    header_content += array_to_c_string(output_bias, "OUTPUT_BIASES")
    
    # Add size constants
    header_content += """
// Layer size constants
#define C1_FILTERS 6
#define C1_KERNEL_SIZE 5
#define C3_FILTERS 16
#define C3_KERNEL_SIZE 5
#define C5_NEURONS 120
#define F6_NEURONS 84
#define OUTPUT_CLASSES 10

#endif // MODEL_WEIGHTS_GENERATED_H
"""
    
    # Write to file
    with open("model_weights_generated.h", "w") as f:
        f.write(header_content)
    
    print("✅ Successfully generated model_weights_generated.h")
    print("✅ This file contains all the neural network weights in C array format")
    
    # Also generate a simple test input (a digit "7" pattern)
    print("Generating test image data...")
    
    # Create a simple "7" digit pattern (32x32)
    test_image = np.zeros((32, 32), dtype=np.float32)
    
    # Draw a "7" pattern
    # Horizontal line at top
    test_image[8:11, 4:28] = 1.0
    # Diagonal line
    for i in range(11, 25):
        x = 25 - (i - 11)
        if 0 <= x < 32:
            test_image[i, max(0, x-1):min(32, x+2)] = 1.0
    
    # Generate test image header
    test_header = """// test_image.h
// Test image data for LeNet-5 (represents digit "7")

#ifndef TEST_IMAGE_H
#define TEST_IMAGE_H

"""
    test_header += array_to_c_string(test_image, "TEST_IMAGE_7")
    test_header += "\n#endif // TEST_IMAGE_H\n"
    
    with open("test_image.h", "w") as f:
        f.write(test_header)
    
    print("✅ Successfully generated test_image.h with digit '7' pattern")

if __name__ == "__main__":
    extract_and_generate_weights()
