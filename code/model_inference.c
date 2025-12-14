// model_inference.c
#include "model_weight.h"

// Define the activation buffer here
float ACTIVATION_BUFFER[NN_BUFFER_SIZE];

// Function declarations for generated kernels (omitted for brevity)
// void conv2d_run(...);
// void matmul_run(...);

// Main function to run the entire network inference
void nn_run_inference(const float* input_data, float* output_result) {
    // Generated C code calls specific kernel functions using ACTIVATION_BUFFER
    // as intermediate memory.
    
    // Example: Run the first conv layer
    // conv2d_run(input_data, ACTIVATION_BUFFER, ...); 
    
    // ... all 5 layers run here ...

    // Final result copied to output_result
}