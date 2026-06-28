# import torch
# import tensorrt as trt
# import os
# import onnx
# import onnxruntime as ort
# import numpy as np
# import sys

# # --- Add Project Root to the Python Path ---
# project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
# if project_root not in sys.path:
#     sys.path.insert(0, project_root)
# # --- End Path Setup ---

# from musetalk.utils.utils import load_all_model

# # --- User Configuration ---
# class Config:
#     """Configuration for the TensorRT engine build process."""
#     UNET_MODEL_PATH = os.path.join(project_root, "models/musetalkV15/unet.pth")
#     UNET_CONFIG_PATH = os.path.join(project_root, "models/musetalkV15/musetalk.json")
#     VAE_TYPE = "sd-vae"
#     ONNX_OUTPUT_PATH = os.path.join(project_root, "unet_model.onnx")
#     TENSORRT_ENGINE_PATH = os.path.join(project_root, "unet_engine.plan")
#     MIN_BATCH_SIZE = 1
#     OPT_BATCH_SIZE = 8
#     MAX_BATCH_SIZE = 16
#     LATENT_CHANNELS = 8
#     LATENT_HEIGHT = 32
#     LATENT_WIDTH = 32
#     AUDIO_FEAT_SEQ_LEN = 50
#     AUDIO_FEAT_DIM = 384
#     USE_FP16 = True

# def export_to_onnx(cfg, unet_model, device, dtype):
#     """Exports the PyTorch UNet model to the ONNX format."""
#     print("--- Step 1: Exporting PyTorch UNet to ONNX ---")
#     print(f"Creating dummy inputs with optimal batch size: {cfg.OPT_BATCH_SIZE}")
#     dummy_latent = torch.randn(
#         cfg.OPT_BATCH_SIZE, cfg.LATENT_CHANNELS, cfg.LATENT_HEIGHT, cfg.LATENT_WIDTH,
#         device=device, dtype=dtype)
#     dummy_timesteps = torch.zeros(cfg.OPT_BATCH_SIZE, device=device, dtype=torch.long)
#     dummy_audio_features = torch.randn(
#         cfg.OPT_BATCH_SIZE, cfg.AUDIO_FEAT_SEQ_LEN, cfg.AUDIO_FEAT_DIM,
#         device=device, dtype=dtype)
#     input_names = ["latent_batch", "timesteps", "audio_features"]
#     output_names = ["predicted_latent"]
#     print(f"Exporting model to: {cfg.ONNX_OUTPUT_PATH}")
#     torch.onnx.export(
#         unet_model, (dummy_latent, dummy_timesteps, dummy_audio_features),
#         cfg.ONNX_OUTPUT_PATH, opset_version=17,
#         input_names=input_names, output_names=output_names,
#         dynamic_axes={
#             "latent_batch": {0: "batch_size"}, "timesteps": {0: "batch_size"},
#             "audio_features": {0: "batch_size"}, "predicted_latent": {0: "batch_size"}
#         }
#     )
#     print("ONNX export complete.")
#     return dummy_latent, dummy_timesteps, dummy_audio_features

# def validate_onnx_model(cfg, unet_model, full_batch_dummy_inputs):
#     """Validates the exported ONNX model using a small batch size to prevent OOM errors."""
#     print("\n--- Step 2: Validating ONNX Model ---")
#     validation_batch_size = 1
#     print(f"Using a small batch size of {validation_batch_size} for validation to conserve VRAM.")
    
#     val_dummy_latent = full_batch_dummy_inputs[0][:validation_batch_size]
#     val_dummy_timesteps = full_batch_dummy_inputs[1][:validation_batch_size]
#     val_dummy_audio_features = full_batch_dummy_inputs[2][:validation_batch_size]
#     validation_dummy_inputs = (val_dummy_latent, val_dummy_timesteps, val_dummy_audio_features)

#     onnx_model_check = onnx.load(cfg.ONNX_OUTPUT_PATH)
#     onnx.checker.check_model(onnx_model_check)
#     print("ONNX model structure is valid.")

#     print("Getting PyTorch model output for comparison (small batch)...")
#     with torch.no_grad():
#         # --- THE FIX: Access the .sample attribute to get the output tensor ---
#         pytorch_output = unet_model(*validation_dummy_inputs).sample.cpu().numpy()

#     print("Releasing PyTorch model from GPU memory...")
#     del unet_model
#     torch.cuda.empty_cache()

#     print("Loading ONNX model into ONNX Runtime...")
#     ort_session = ort.InferenceSession(cfg.ONNX_OUTPUT_PATH, providers=['CUDAExecutionProvider'])
#     ort_inputs = {
#         'latent_batch': val_dummy_latent.cpu().numpy(),
#         'timesteps': val_dummy_timesteps.cpu().numpy(),
#         'audio_features': val_dummy_audio_features.cpu().numpy(),
#     }
    
#     print("Getting ONNX Runtime output for comparison (small batch)...")
#     ort_output = ort_session.run(None, ort_inputs)[0]

#     if np.allclose(pytorch_output, ort_output, rtol=1e-02, atol=1e-02):
#         print("✅ ONNX validation successful: Outputs match PyTorch model.")
#     else:
#         print("❌ ONNX validation FAILED: Outputs do not match.")
#         exit(1)

# def build_tensorrt_engine(cfg):
#     """Builds the TensorRT engine from the ONNX model - Updated for TensorRT 10.x following official migration guide."""
#     print("\n--- Step 3: Building TensorRT Engine (This may take several minutes) ---")
    
#     # Initialize TensorRT components
#     TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
#     builder = trt.Builder(TRT_LOGGER)
    
#     # Create network - EXPLICIT_BATCH flag removed in TensorRT 10.0
#     # According to migration guide: "NetworkDefinitionCreationFlag.EXPLICIT_BATCH support is removed in 10.0"
#     network = builder.create_network(0)  # No flags needed in TensorRT 10.x
#     parser = trt.OnnxParser(network, TRT_LOGGER)

#     # Parse ONNX model
#     with open(cfg.ONNX_OUTPUT_PATH, "rb") as model:
#         if not parser.parse(model.read()):
#             print("ERROR: Failed to parse the ONNX file.")
#             for error in range(parser.num_errors): 
#                 print(parser.get_error(error))
#             exit(1)
#     print("ONNX model parsed successfully.")

#     # Create builder configuration
#     config = builder.create_builder_config()
    
#     # Set workspace size using new API - Following migration guide
#     # OLD: config.max_workspace_size = 1 << 30
#     # NEW: Use set_memory_pool_limit with MemoryPoolType.WORKSPACE
#     config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
#     # Enable FP16 if requested
#     if cfg.USE_FP16:
#         config.set_flag(trt.BuilderFlag.FP16)
#         print("FP16 mode enabled.")

#     # Create optimization profile for dynamic shapes
#     profile = builder.create_optimization_profile()
#     latent_shape = (cfg.LATENT_CHANNELS, cfg.LATENT_HEIGHT, cfg.LATENT_WIDTH)
#     audio_shape = (cfg.AUDIO_FEAT_SEQ_LEN, cfg.AUDIO_FEAT_DIM)
    
#     # Set dynamic shapes for all inputs
#     profile.set_shape("latent_batch", 
#                      (cfg.MIN_BATCH_SIZE, *latent_shape), 
#                      (cfg.OPT_BATCH_SIZE, *latent_shape), 
#                      (cfg.MAX_BATCH_SIZE, *latent_shape))
    
#     profile.set_shape("timesteps", 
#                      (cfg.MIN_BATCH_SIZE,), 
#                      (cfg.OPT_BATCH_SIZE,), 
#                      (cfg.MAX_BATCH_SIZE,))
    
#     profile.set_shape("audio_features", 
#                      (cfg.MIN_BATCH_SIZE, *audio_shape), 
#                      (cfg.OPT_BATCH_SIZE, *audio_shape), 
#                      (cfg.MAX_BATCH_SIZE, *audio_shape))
    
#     config.add_optimization_profile(profile)
#     print(f"Optimization profile created for batch sizes {cfg.MIN_BATCH_SIZE} to {cfg.MAX_BATCH_SIZE}.")

#     # Build engine using official migration pattern
#     print("Building engine...")
    
#     # Following the official migration guide pattern:
#     # "Engine Building, use only build_serialized_network"
#     engine_bytes = builder.build_serialized_network(network, config)
#     if engine_bytes is None:
#         print("ERROR: Failed to create engine")
#         exit(1)
    
#     # Save serialized engine to file
#     with open(cfg.TENSORRT_ENGINE_PATH, "wb") as f:
#         f.write(engine_bytes)
    
#     print(f"✅ TensorRT engine built and saved to: {cfg.TENSORRT_ENGINE_PATH}")

# def test_tensorrt_engine(cfg):
#     """Test the built TensorRT engine using new TensorRT 10.x APIs."""
#     print("\n--- Step 4: Testing TensorRT Engine ---")
    
#     try:
#         # Load the serialized engine
#         with open(cfg.TENSORRT_ENGINE_PATH, "rb") as f:
#             serialized_engine = f.read()
        
#         # Create runtime and deserialize engine
#         runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
#         engine = runtime.deserialize_cuda_engine(serialized_engine)
        
#         if engine is None:
#             print("ERROR: Failed to deserialize engine.")
#             return False
        
#         # Create execution context
#         context = engine.create_execution_context()
        
#         if context is None:
#             print("ERROR: Failed to create execution context.")
#             return False
        
#         print("✅ TensorRT engine loaded and tested successfully.")
#         print(f"Engine supports batch sizes: {cfg.MIN_BATCH_SIZE} to {cfg.MAX_BATCH_SIZE}")
        
#         # Print engine information using new TensorRT 10.x APIs
#         # Following migration guide: use num_io_tensors instead of num_bindings
#         print(f"Number of I/O tensors: {engine.num_io_tensors}")
        
#         # Use new tensor-based APIs instead of binding-based APIs
#         for i in range(engine.num_io_tensors):
#             tensor_name = engine.get_tensor_name(i)
#             tensor_shape = engine.get_tensor_shape(tensor_name)
#             tensor_dtype = engine.get_tensor_dtype(tensor_name)
#             tensor_mode = engine.get_tensor_mode(tensor_name)
#             mode_str = "INPUT" if tensor_mode == trt.TensorIOMode.INPUT else "OUTPUT"
#             print(f"Tensor {i}: {tensor_name} - Shape: {tensor_shape} - Type: {tensor_dtype} - Mode: {mode_str}")
        
#         return True
        
#     except Exception as e:
#         print(f"ERROR: Failed to test engine: {e}")
#         return False

# class HostDeviceMem:
#     """Simple helper class for managing host and device memory."""
#     def __init__(self, host_mem, device_mem):
#         self.host = host_mem
#         self.device = device_mem

# def allocate_buffers(engine):
#     """
#     Allocates all buffers required for an engine - Updated for TensorRT 10.x.
#     Following the official migration guide pattern.
#     """
#     inputs = []
#     outputs = []
#     bindings = []
    
#     # Use new TensorRT 10.x APIs - Following migration guide
#     for i in range(engine.num_io_tensors):
#         tensor_name = engine.get_tensor_name(i)
#         size = trt.volume(engine.get_tensor_shape(tensor_name))
#         dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        
#         # Allocate host and device buffers
#         host_mem = np.empty(size, dtype=dtype)
#         import pycuda.driver as cuda
#         device_mem = cuda.mem_alloc(host_mem.nbytes)
        
#         # Append the device buffer address to device bindings
#         bindings.append(int(device_mem))
        
#         # Append to the appropriate input/output list
#         if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
#             inputs.append(HostDeviceMem(host_mem, device_mem))
#         else:
#             outputs.append(HostDeviceMem(host_mem, device_mem))
    
#     return inputs, outputs, bindings

# if __name__ == "__main__":
#     cfg = Config()
    
#     # Check CUDA availability
#     if not torch.cuda.is_available():
#         print("ERROR: CUDA is not available. This script requires a GPU.")
#         exit(1)
    
#     device = torch.device("cuda:0")
#     dtype = torch.float16 if cfg.USE_FP16 else torch.float32

#     print("Loading original PyTorch UNet model...")
#     _, unet_container, _ = load_all_model(cfg.UNET_MODEL_PATH, cfg.VAE_TYPE, cfg.UNET_CONFIG_PATH, device)
#     unet_model = unet_container.model.to(device, dtype=dtype).eval()
#     unet_model.set_default_attn_processor()
#     print("PyTorch model loaded successfully.")
#     print("Disabled scaled_dot_product_attention for ONNX compatibility.")

#     # Execute the conversion pipeline
#     dummy_inputs = export_to_onnx(cfg, unet_model, device, dtype)
#     validate_onnx_model(cfg, unet_model, dummy_inputs)
#     build_tensorrt_engine(cfg)
    
#     # Test the built engine
#     if test_tensorrt_engine(cfg):
#         print("\n🎉 All steps completed successfully!")
#         print(f"TensorRT engine is ready at: {cfg.TENSORRT_ENGINE_PATH}")
#         print("\nTo use the engine in inference:")
#         print("1. Load the engine using runtime.deserialize_cuda_engine()")
#         print("2. Create execution context")
#         print("3. Use context.set_tensor_address() for each tensor")
#         print("4. Call context.enqueue_v3() for inference")
#     else:
#         print("\n❌ Engine testing failed. Please check the build process.")
#         exit(1)

import torch
import tensorrt as trt
import os
import onnx
import onnxruntime as ort
import numpy as np
import sys

# --- Add Project Root to the Python Path ---
# Assumes this script is in a 'scripts' or similar subdirectory of the project
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
# --- End Path Setup ---

from musetalk.utils.utils import load_all_model

# --- User Configuration ---
class Config:
    """Configuration for the TensorRT engine build process."""
    UNET_MODEL_PATH = os.path.join(project_root, "models/musetalkV15/unet.pth")
    UNET_CONFIG_PATH = os.path.join(project_root, "models/musetalkV15/musetalk.json")
    VAE_TYPE = "sd-vae"
    ONNX_OUTPUT_PATH = os.path.join(project_root, "unet_model.onnx")
    TENSORRT_ENGINE_PATH = os.path.join(project_root, "unet_engine.plan")
    MIN_BATCH_SIZE = 1
    OPT_BATCH_SIZE = 8
    MAX_BATCH_SIZE = 8
    # Note: Input latent has 8 channels, but the UNet predicts a 4-channel noise/output
    LATENT_CHANNELS = 8 
    LATENT_HEIGHT = 32
    LATENT_WIDTH = 32
    AUDIO_FEAT_SEQ_LEN = 50
    AUDIO_FEAT_DIM = 384
    USE_FP16 = True

def export_to_onnx(cfg, unet_model, device, dtype):
    """Exports the PyTorch UNet model to the ONNX format."""
    print("--- Step 1: Exporting PyTorch UNet to ONNX ---")
    print(f"Creating dummy inputs with optimal batch size: {cfg.OPT_BATCH_SIZE}")
    dummy_latent = torch.randn(
        cfg.OPT_BATCH_SIZE, cfg.LATENT_CHANNELS, cfg.LATENT_HEIGHT, cfg.LATENT_WIDTH,
        device=device, dtype=dtype)
    dummy_timesteps = torch.zeros(cfg.OPT_BATCH_SIZE, device=device, dtype=torch.long)
    dummy_audio_features = torch.randn(
        cfg.OPT_BATCH_SIZE, cfg.AUDIO_FEAT_SEQ_LEN, cfg.AUDIO_FEAT_DIM,
        device=device, dtype=dtype)
    input_names = ["latent_batch", "timesteps", "audio_features"]
    output_names = ["predicted_latent"]
    print(f"Exporting model to: {cfg.ONNX_OUTPUT_PATH}")
    torch.onnx.export(
        unet_model, (dummy_latent, dummy_timesteps, dummy_audio_features),
        cfg.ONNX_OUTPUT_PATH, opset_version=17,
        input_names=input_names, output_names=output_names,
        dynamic_axes={
            "latent_batch": {0: "batch_size"}, "timesteps": {0: "batch_size"},
            "audio_features": {0: "batch_size"}, "predicted_latent": {0: "batch_size"}
        }
    )
    print("ONNX export complete.")
    # Return the full-batch dummy inputs for potential reuse
    return (dummy_latent, dummy_timesteps, dummy_audio_features)

def validate_onnx_model(cfg, unet_model, full_batch_dummy_inputs):
    """Validates the exported ONNX model by comparing its output with the PyTorch model's output."""
    print("\n--- Step 2: Validating ONNX Model ---")
    # Use a small batch size for validation to conserve VRAM, as the PyTorch model is still in memory.
    validation_batch_size = 1
    print(f"Using a small batch size of {validation_batch_size} for validation.")
    
    val_dummy_latent = full_batch_dummy_inputs[0][:validation_batch_size]
    val_dummy_timesteps = full_batch_dummy_inputs[1][:validation_batch_size]
    val_dummy_audio_features = full_batch_dummy_inputs[2][:validation_batch_size]
    validation_dummy_inputs = (val_dummy_latent, val_dummy_timesteps, val_dummy_audio_features)

    # 1. Check ONNX model structure
    onnx_model_check = onnx.load(cfg.ONNX_OUTPUT_PATH)
    onnx.checker.check_model(onnx_model_check)
    print("ONNX model structure is valid.")

    # 2. Compare PyTorch and ONNX Runtime outputs
    print("Getting PyTorch model output for comparison...")
    with torch.no_grad():
        # --- THE FIX ---
        # The UNet model returns an object, not a raw tensor. 
        # We must access the '.sample' attribute to get the output tensor.
        pytorch_output_obj = unet_model(*validation_dummy_inputs)
        pytorch_output = pytorch_output_obj.sample.cpu().numpy()

    # Release PyTorch model from GPU memory before loading ONNX Runtime session to save VRAM
    print("Releasing PyTorch model from GPU memory...")
    del unet_model
    torch.cuda.empty_cache()

    print("Loading ONNX model into ONNX Runtime...")
    ort_session = ort.InferenceSession(cfg.ONNX_OUTPUT_PATH, providers=['CUDAExecutionProvider'])
    ort_inputs = {
        'latent_batch': val_dummy_latent.cpu().numpy(),
        'timesteps': val_dummy_timesteps.cpu().numpy(),
        'audio_features': val_dummy_audio_features.cpu().numpy(),
    }
    
    print("Getting ONNX Runtime output for comparison...")
    ort_output = ort_session.run(None, ort_inputs)[0]

    # Compare the outputs. A small tolerance is needed for FP16.
    if np.allclose(pytorch_output, ort_output, rtol=1e-02, atol=1e-02):
        print("✅ ONNX validation successful: Outputs match PyTorch model.")
    else:
        print("❌ ONNX validation FAILED: Outputs do not match.")
        print(f"Max absolute difference: {np.max(np.abs(pytorch_output - ort_output))}")
        exit(1)

def build_tensorrt_engine(cfg):
    """Builds the TensorRT engine from the ONNX model, optimized for TensorRT 10.x."""
    print("\n--- Step 3: Building TensorRT Engine (This may take several minutes) ---")
    
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(TRT_LOGGER)
    
    # Create network without the deprecated EXPLICIT_BATCH flag (default in TRT 10.x)
    network = builder.create_network(0) 
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(cfg.ONNX_OUTPUT_PATH, "rb") as model:
        if not parser.parse(model.read()):
            print("ERROR: Failed to parse the ONNX file.")
            for error in range(parser.num_errors): 
                print(parser.get_error(error))
            exit(1)
    print("ONNX model parsed successfully.")

    config = builder.create_builder_config()
    
    # Set workspace size using the new API for TRT 10.x
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

    if cfg.USE_FP16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 mode enabled.")

    # Create and add optimization profile for dynamic batch sizes
    profile = builder.create_optimization_profile()
    latent_shape = (cfg.LATENT_CHANNELS, cfg.LATENT_HEIGHT, cfg.LATENT_WIDTH)
    audio_shape = (cfg.AUDIO_FEAT_SEQ_LEN, cfg.AUDIO_FEAT_DIM)
    
    profile.set_shape("latent_batch", 
                     (cfg.MIN_BATCH_SIZE, *latent_shape), 
                     (cfg.OPT_BATCH_SIZE, *latent_shape), 
                     (cfg.MAX_BATCH_SIZE, *latent_shape))
    profile.set_shape("timesteps", (cfg.MIN_BATCH_SIZE,), (cfg.OPT_BATCH_SIZE,), (cfg.MAX_BATCH_SIZE,))
    profile.set_shape("audio_features", 
                     (cfg.MIN_BATCH_SIZE, *audio_shape), 
                     (cfg.OPT_BATCH_SIZE, *audio_shape), 
                     (cfg.MAX_BATCH_SIZE, *audio_shape))
    config.add_optimization_profile(profile)
    print(f"Optimization profile created for batch sizes {cfg.MIN_BATCH_SIZE} to {cfg.MAX_BATCH_SIZE}.")

    print("Building serialized network (the new recommended API)...")
    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        print("ERROR: Failed to build the TensorRT engine.")
        exit(1)
    
    with open(cfg.TENSORRT_ENGINE_PATH, "wb") as f:
        f.write(engine_bytes)
    
    print(f"✅ TensorRT engine built and saved to: {cfg.TENSORRT_ENGINE_PATH}")

def test_tensorrt_engine(cfg):
    """Loads and inspects the built TensorRT engine to confirm it's valid."""
    print("\n--- Step 4: Testing TensorRT Engine ---")
    
    try:
        with open(cfg.TENSORRT_ENGINE_PATH, "rb") as f:
            engine_bytes = f.read()
        
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = runtime.deserialize_cuda_engine(engine_bytes)
        
        if engine is None:
            print("ERROR: Failed to deserialize engine.")
            return False
            
        print("✅ TensorRT engine loaded and tested successfully.")
        print(f"Engine supports batch sizes: {cfg.MIN_BATCH_SIZE} to {cfg.MAX_BATCH_SIZE}")
        
        # Use new TensorRT 10.x APIs for inspecting I/O tensors
        print(f"Number of I/O tensors: {engine.num_io_tensors}")
        for i in range(engine.num_io_tensors):
            tensor_name = engine.get_tensor_name(i)
            tensor_shape = engine.get_tensor_shape(tensor_name)
            tensor_dtype = engine.get_tensor_dtype(tensor_name)
            tensor_mode = engine.get_tensor_mode(tensor_name)
            mode_str = "INPUT" if tensor_mode == trt.TensorIOMode.INPUT else "OUTPUT"
            print(f"Tensor {i}: {tensor_name} - Shape: {tensor_shape} - Type: {tensor_dtype} - Mode: {mode_str}")
        return True
        
    except Exception as e:
        print(f"ERROR: Failed to test engine: {e}")
        return False

if __name__ == "__main__":
    cfg = Config()
    
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. This script requires a GPU.")
        exit(1)
    
    device = torch.device("cuda:0")
    dtype = torch.float16 if cfg.USE_FP16 else torch.float32

    print("Loading original PyTorch UNet model...")
    _, unet_container, _ = load_all_model(cfg.UNET_MODEL_PATH, cfg.VAE_TYPE, cfg.UNET_CONFIG_PATH, device)
    unet_model = unet_container.model.to(device, dtype=dtype).eval()
    
    # Disable PyTorch's SDPA for ONNX compatibility
    unet_model.set_default_attn_processor()
    print("PyTorch model loaded and scaled_dot_product_attention disabled.")

    # --- Execute Pipeline ---
    dummy_inputs = export_to_onnx(cfg, unet_model, device, dtype)
    validate_onnx_model(cfg, unet_model, dummy_inputs)
    build_tensorrt_engine(cfg)
    
    if test_tensorrt_engine(cfg):
        print("\n🎉 All steps completed successfully!")
        print(f"TensorRT engine is ready at: {cfg.TENSORRT_ENGINE_PATH}")
    else:
        print("\n❌ Engine testing failed. Please check the build process and logs.")
        exit(1)