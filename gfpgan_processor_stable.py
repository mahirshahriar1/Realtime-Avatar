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
import subprocess

def setup_environment():
    """Applies necessary patches and checks for GPU."""
    try:
        import basicsr
        packages_path = os.path.dirname(basicsr.__file__)
        degradations_file = os.path.join(packages_path, 'data/degradations.py')
        if os.path.exists(degradations_file):
            with fileinput.FileInput(degradations_file, inplace=True) as file:
                for line in file:
                    print(line.replace(
                        'from torchvision.transforms.functional_tensor import rgb_to_grayscale',
                        'from torchvision.transforms.functional import rgb_to_grayscale'
                    ), end='')
            print("Basicsr patch applied successfully.")
    except Exception as e:
        print(f"Could not patch basicsr: {e}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    return device

def initialize_models(device):
    """Downloads and initializes the GFPGAN model."""
    model_dir = os.path.join('/workspace/models')
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'GFPGANv1.4.pth')
    
    if not os.path.exists(model_path):
        print("Downloading GFPGAN model...")
        url = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth'
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded.")
    else:
        print("GFPGAN model already exists.")

    print("Initializing GFPGANer...")
    face_enhancer = GFPGANer(
        model_path=model_path,
        upscale=4,
        arch='clean',
        channel_multiplier=2,
        bg_upsampler=None,
        device=device,       
    )
    print("Models initialized.")
    return face_enhancer

def process_video_streaming(input_path, output_path, face_enhancer, max_frames=None, only_center_face=False,
                            blend_start_y_ratio=0.45, blend_end_y_ratio=0.55):
    """
    Processes a video using a memory-efficient single-pass streaming method.
    It reads, enhances, blends, and writes one frame at a time.
    """
    if not os.path.exists(input_path):
        print(f"❌ ERROR: Video not found at {input_path}", file=sys.stderr)
        return

    print(f"▶️ Starting video enhancement for: {input_path}")
    
    # --- Setup Input and Output Video Streams ---
    cap = cv2.VideoCapture(input_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    if max_frames and max_frames < frame_count:
        frame_count = max_frames

    # We need to process one frame to determine the output resolution
    ret, first_frame_bgr = cap.read()
    if not ret:
        print("❌ ERROR: Could not read the first frame of the video.", file=sys.stderr)
        cap.release()
        return
        
    try:
        _, _, first_enhanced_bgr = face_enhancer.enhance(
            first_frame_bgr, has_aligned=False, only_center_face=only_center_face, paste_back=True)
    except RuntimeError as error:
        print(f"❌ ERROR: GFPGAN failed on the first frame: {error}. Cannot determine output size.", file=sys.stderr)
        cap.release()
        return

    upscaled_height, upscaled_width, _ = first_enhanced_bgr.shape
    print(f"Video will be processed at resolution: {upscaled_width}x{upscaled_height}")
    
    temp_silent_video_path = os.path.join(os.path.dirname(output_path), f"temp_silent_{os.path.basename(output_path)}")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_silent_video_path, fourcc, fps, (upscaled_width, upscaled_height))

    # --- Pre-calculate Blending Mask ---
    blend_start_y = int(upscaled_height * blend_start_y_ratio)
    blend_end_y = int(upscaled_height * blend_end_y_ratio)
    if blend_end_y <= blend_start_y:
        blend_end_y = blend_start_y + 1
        
    alpha_mask = np.zeros((upscaled_height, 1, 1), dtype=np.float32)
    alpha_mask[blend_end_y:, :, :] = 1.0
    if blend_end_y > blend_start_y:
        gradient = np.linspace(0, 1, blend_end_y - blend_start_y, dtype=np.float32)
        alpha_mask[blend_start_y:blend_end_y, :, :] = gradient.reshape(-1, 1, 1)
        
    # --- Process the first frame (already enhanced) ---
    original_upscaled_bgr = cv2.resize(first_frame_bgr, (upscaled_width, upscaled_height), interpolation=cv2.INTER_LANCZOS4)
    blended_frame = (original_upscaled_bgr * (1 - alpha_mask)) + (first_enhanced_bgr * alpha_mask)
    blended_frame = np.clip(blended_frame, 0, 255).astype(np.uint8)
    out.write(blended_frame)
    previous_frame = blended_frame.copy()
    
    # --- Main Streaming Loop (for remaining frames) ---
    print("\n--- Processing and streaming frames ---")
    alpha_smoothing = 0.8  # Temporal smoothing factor

    for i in tqdm(range(1, frame_count), desc="Enhancing Frames"):
        ret, frame_bgr = cap.read()
        if not ret:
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
            print(f"GFPGAN failed on frame {i}: {error}. Reusing previous frame to avoid stutter.", file=sys.stderr)
            # Write the previous successful frame to avoid video stutter/corruption
            if previous_frame is not None:
                out.write(previous_frame)

    # --- Release Resources ---
    cap.release()
    out.release()
    del face_enhancer, previous_frame, alpha_mask # Clean up large objects
    gc.collect()
    torch.cuda.empty_cache()

    # --- FINAL STEP: Add Audio using FFmpeg ---
    print(f"\n--- Adding audio from {input_path} to final output ---")
    ffmpeg_command = [
        "ffmpeg", "-y",
        "-i", temp_silent_video_path,
        "-i", input_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-shortest",
        output_path
    ]
    try:
        subprocess.run(ffmpeg_command, check=True, capture_output=True, text=True)
        print(f"✅ Video enhancement complete! Final file at: {output_path}")
    except subprocess.CalledProcessError as e:
        print("❌ FFMPEG command failed. The silent video is available.", file=sys.stderr)
        print(f"FFMPEG Error (STDERR):\n{e.stderr}", file=sys.stderr)
        # In case of failure, rename the silent video to the final output name
        os.rename(temp_silent_video_path, output_path)
    finally:
        # Clean up the temporary silent video file if it still exists
        if os.path.exists(temp_silent_video_path):
            os.remove(temp_silent_video_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhance faces in a video using GFPGAN.")
    parser.add_argument("--input", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("--output", type=str, required=True, help="Path for the output (enhanced) video file.")
    parser.add_argument("--max_frames", type=int, default=None, help="Process only the first N frames for testing.")
    parser.add_argument("--only_center_face", action="store_true", help="Only enhance the center face in each frame.")
    parser.add_argument("--blend_start_y_ratio", type=float, default=0.45,
                        help="Y-coordinate ratio where blending starts.")
    parser.add_argument("--blend_end_y_ratio", type=float, default=0.55,
                        help="Y-coordinate ratio where blending ends.")
    args = parser.parse_args()

    start_time = time.time()
    
    print("--- GFPGAN Video Enhancement (Streaming Mode) ---")
    selected_device = setup_environment()
    gfpgan_enhancer = initialize_models(selected_device)
    
    # MODIFICATION: Call the new streaming function
    process_video_streaming(
        args.input,
        args.output,
        gfpgan_enhancer,
        args.max_frames,
        args.only_center_face,
        args.blend_start_y_ratio,
        args.blend_end_y_ratio
    )
    
    total_time = time.time() - start_time
    print(f"--- Total execution time: {total_time:.2f} seconds ---")