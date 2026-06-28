# -*- coding: utf-8 -*-
"""
gfpgan_processor.py (MODIFIED FOR MEMORY EFFICIENCY)

A standalone, command-line script to enhance faces in a video using GFPGAN.
This version has been refactored to use a single-pass, streaming architecture
to prevent memory overload when processing long videos. It reads, enhances,
blends, and writes one frame at a time.

Usage:
    python gfpgan_processor.py --input /path/to/input_video.mp4 --output /path/to/output_video.mp4 \
    --blend_start_y_ratio 0.45 --blend_end_y_ratio 0.55
    (THIS IS THE MODIFIED VERSION FOR PARALLEL SEGMENT PROCESSING)

"""

import argparse
import os
import sys
import fileinput
import time
import torch
import cv2
import numpy as np
import urllib.request
from gfpgan import GFPGANer
from tqdm import tqdm
import gc
# Note: subprocess is used here only for checks if needed, not for muxing.

def setup_environment():
    """Applies necessary patches and checks for GPU."""
    try:
        import basicsr
        packages_path = os.path.dirname(basicsr.__file__)
        degradations_file = os.path.join(packages_path, 'data/degradations.py')
        if os.path.exists(degradations_file):
            with fileinput.FileInput(degradations_file, inplace=True) as file:
                for line in file:
                    # Fix for torchvision.transforms.functional_tensor
                    print(line.replace(
                        'from torchvision.transforms.functional_tensor import rgb_to_grayscale',
                        'from torchvision.transforms.functional import rgb_to_grayscale'
                    ), end='')
            print("Basicsr patch applied successfully.", file=sys.stderr)
    except Exception as e:
        print(f"Could not patch basicsr: {e}", file=sys.stderr)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", file=sys.stderr)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", file=sys.stderr)
    return device

def initialize_models(device):
    """Downloads and initializes the GFPGAN model."""
    model_dir = os.path.join('/workspace/models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'GFPGANv1.4.pth')
    
    if not os.path.exists(model_path):
        print("Downloading GFPGAN model...", file=sys.stderr)
        url = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth'
        try:
            urllib.request.urlretrieve(url, model_path)
            print("Model downloaded.", file=sys.stderr)
        except Exception as e:
            print(f"Error downloading GFPGAN model: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        print("GFPGAN model already exists.", file=sys.stderr)

    print("Initializing GFPGANer...", file=sys.stderr)
    face_enhancer = GFPGANer(
        model_path=model_path,
        upscale=4, # Keep upscale factor consistent
        arch='clean',
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,       
    )
    print("Models initialized.", file=sys.stderr)
    return face_enhancer

def process_video_segment_streaming(input_path, output_path, face_enhancer,
                                    start_frame_idx, end_frame_idx,
                                    input_fps, output_fps,
                                    only_center_face=False,
                                    blend_start_y_ratio=0.45, blend_end_y_ratio=0.55):
    """
    Processes a specific segment (frame range) of a video using a memory-efficient
    single-pass streaming method. It reads, enhances, blends, and writes one frame at a time.
    Outputs a silent video segment. This function DOES NOT handle audio muxing.
    """
    if not os.path.exists(input_path):
        print(f"❌ ERROR: Video not found at {input_path}", file=sys.stderr)
        return False

    print(f"▶️ Starting video segment enhancement for: {input_path} (Frames {start_frame_idx}-{end_frame_idx})", file=sys.stderr)
    
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"❌ ERROR: Could not open video file {input_path}", file=sys.stderr)
        return False

    # Seek to start frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_idx)

    # --- Read first frame of segment to determine output resolution ---
    ret, first_frame_bgr_of_segment = cap.read()
    if not ret:
        print(f"❌ ERROR: Could not read first frame of segment ({start_frame_idx}) from {input_path}.", file=sys.stderr)
        cap.release()
        return False
        
    try:
        _, _, first_enhanced_bgr = face_enhancer.enhance(
            first_frame_bgr_of_segment, has_aligned=False, only_center_face=only_center_face, paste_back=True)
    except RuntimeError as error:
        print(f"❌ ERROR: GFPGAN failed on the first frame of segment: {error}. Cannot determine output size.", file=sys.stderr)
        cap.release()
        return False

    upscaled_height, upscaled_width, _ = first_enhanced_bgr.shape
    print(f"Segment resolution: {upscaled_width}x{upscaled_height}, Output FPS: {output_fps}", file=sys.stderr)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for output
    out = cv2.VideoWriter(output_path, fourcc, output_fps, (upscaled_width, upscaled_height))

    # --- Pre-calculate Blending Mask ---
    blend_start_y = int(upscaled_height * blend_start_y_ratio)
    blend_end_y = int(upscaled_height * blend_end_y_ratio)
    if blend_end_y <= blend_start_y:
        blend_end_y = blend_start_y + 1 # Ensure at least 1 pixel for blending
        
    alpha_mask = np.zeros((upscaled_height, 1, 1), dtype=np.float32)
    alpha_mask[blend_end_y:, :, :] = 1.0 # Bottom part fully enhanced
    if blend_end_y > blend_start_y:
        gradient = np.linspace(0, 1, blend_end_y - blend_start_y, dtype=np.float32)
        alpha_mask[blend_start_y:blend_end_y, :, :] = gradient.reshape(-1, 1, 1) # Gradient blend
        
    # --- Process the first frame of the segment (already enhanced) ---
    original_upscaled_bgr = cv2.resize(first_frame_bgr_of_segment, (upscaled_width, upscaled_height), interpolation=cv2.INTER_LANCZOS4)
    blended_frame = (original_upscaled_bgr * (1 - alpha_mask)) + (first_enhanced_bgr * alpha_mask)
    blended_frame = np.clip(blended_frame, 0, 255).astype(np.uint8)
    out.write(blended_frame)
    previous_frame = blended_frame.copy()
    
    # --- Main Streaming Loop (for remaining frames in segment) ---
    alpha_smoothing = 0.8  # Temporal smoothing factor to reduce flickering

    # Loop from start_frame_idx + 1 up to (but not including) end_frame_idx
    for i in tqdm(range(start_frame_idx + 1, end_frame_idx), desc=f"Segment {start_frame_idx}-{end_frame_idx}"):
        ret, frame_bgr = cap.read()
        if not ret:
            print(f"⚠️ Warning: Reached end of video or failed to read frame {i} prematurely within segment.", file=sys.stderr)
            break
        
        try:
            _, _, enhanced_frame_bgr = face_enhancer.enhance(
                frame_bgr, has_aligned=False, only_center_face=only_center_face, paste_back=True)

            original_upscaled_bgr = cv2.resize(frame_bgr, (upscaled_width, upscaled_height), interpolation=cv2.INTER_LANCZOS4)
            
            current_blended_frame = (original_upscaled_bgr * (1 - alpha_mask)) + (enhanced_frame_bgr * alpha_mask)
            current_blended_frame = np.clip(current_blended_frame, 0, 255).astype(np.uint8)
            
            # Temporal Smoothing
            final_output_frame = cv2.addWeighted(current_blended_frame, alpha_smoothing, previous_frame, 1 - alpha_smoothing, 0)
            
            out.write(final_output_frame)
            previous_frame = final_output_frame.copy()

        except RuntimeError as error:
            print(f"❌ GFPGAN failed on frame {i} in segment {start_frame_idx}-{end_frame_idx}: {error}. Reusing previous frame to avoid stutter.", file=sys.stderr)
            if previous_frame is not None:
                out.write(previous_frame)
            else:
                # If even the previous_frame is None (e.g., first frame failed), write a black frame or skip
                print(f"❌ No previous frame available, skipping frame {i}.", file=sys.stderr)

    # --- Release Resources ---
    cap.release()
    out.release()
    # Explicitly clear GPU memory if running on CUDA
    if torch.cuda.is_available():
        del face_enhancer # Remove the large GFPGANer object
        torch.cuda.empty_cache() # Clear CUDA cache
    del previous_frame, alpha_mask # Clean up large objects
    gc.collect()
    
    print(f"✅ Video segment enhancement complete for frames {start_frame_idx}-{end_frame_idx}.", file=sys.stderr)
    return True # Indicate success

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhance faces in a video segment using GFPGAN.")
    parser.add_argument("--input", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("--output", type=str, required=True, help="Path for the output (enhanced) video segment file (silent).")
    parser.add_argument("--start_frame", type=int, default=0, help="Starting frame index (inclusive) for this segment.")
    parser.add_argument("--end_frame", type=int, required=True, help="Ending frame index (exclusive) for this segment.")
    parser.add_argument("--input_fps", type=float, required=True, help="Original video's frames per second (for metadata).")
    parser.add_argument("--output_fps", type=float, required=True, help="FPS to use for the output video segment.")
    parser.add_argument("--only_center_face", action="store_true", help="Only enhance the center face in each frame.")
    parser.add_argument("--blend_start_y_ratio", type=float, default=0.45,
                        help="Y-coordinate ratio where blending starts.")
    parser.add_argument("--blend_end_y_ratio", type=float, default=0.55,
                        help="Y-coordinate ratio where blending ends.")
    args = parser.parse_args()

    start_time = time.time()
    
    print("--- GFPGAN Video Segment Enhancement (Streaming Mode) ---", file=sys.stderr)
    selected_device = setup_environment()
    gfpgan_enhancer = initialize_models(selected_device)
    
    success = process_video_segment_streaming(
        args.input,
        args.output,
        gfpgan_enhancer, # Pass the initialized enhancer object
        args.start_frame,
        args.end_frame,
        args.input_fps,
        args.output_fps,
        args.only_center_face,
        args.blend_start_y_ratio,
        args.blend_end_y_ratio
    )
    
    total_time = time.time() - start_time
    print(f"--- Segment processing time: {total_time:.2f} seconds ---", file=sys.stderr)
    sys.exit(0 if success else 1) # Exit with status 0 on success, 1 on failure