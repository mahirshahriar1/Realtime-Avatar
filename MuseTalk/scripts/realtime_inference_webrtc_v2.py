import sys
import os

# --- Add MuseTalk project root to Python path and define for Avatar class ---
script_dir = os.path.dirname(os.path.abspath(__file__))
musetalk_root_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
if musetalk_root_dir not in sys.path:
    print(f"Adding project root {musetalk_root_dir} to sys.path for 'musetalk' module discovery", file=sys.stderr)
    sys.path.insert(0, musetalk_root_dir)
# --- End MuseTalk Path Setup ---

import traceback
import argparse
import threading
import time
import queue
import copy
import shutil
import pickle
import glob
import gc
import subprocess
import uuid
import json
import asyncio
import base64
import math
from io import BytesIO

import requests
import soundfile as sf
import cv2
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import numpy as np
import torch
from tqdm import tqdm
from omegaconf import OmegaConf
from transformers import WhisperModel

from musetalk.utils.utils import datagen
from musetalk.utils.preprocessing import read_imgs
from musetalk.utils.blending import get_image_blending
from musetalk.utils.utils import load_all_model
from musetalk.utils.audio_processor import AudioProcessor

# --- Global Queues & Configuration ---
raw_text_input_queue = queue.Queue(maxsize=100)
audio_segment_pending_queue = queue.Queue(maxsize=100)
tts_to_musetalk_queue = queue.Queue(maxsize=10)

# --- Bounded buffer for completed segments ---
COMPLETED_SEGMENT_QUEUE_MAX_SIZE = 10
NUM_MUSESALK_WORKERS = 2
completed_segment_queue = queue.Queue(maxsize=COMPLETED_SEGMENT_QUEUE_MAX_SIZE)

sequencer_shutdown_event = threading.Event()

# --- Global MuseTalk Models & Variables ---
device: any = None
weight_dtype: any = None
vae: any = None
unet: any = None
pe: any = None
timesteps: any = None
audio_processor_g: AudioProcessor = None
whisper_model_g: WhisperModel = None
avatar_g: any = None
args_g: argparse.Namespace = None

FIXED_WINDOW_WIDTH = 512
FIXED_WINDOW_HEIGHT = 840

idle_frames_list_g = []
IDLE_ANIMATION_FPS_g = 25.0
IDLE_GRACE_PERIOD_S_g = 0.0

render_worker_state = {
    "shutdown_event": threading.Event(),
    "current_audio_play_thread": None,
    "expected_unique_chunk_id_for_frames": None,
    "audio_playback_start_time": None,
    "active_display_mode": "PLAYING_IDLE",
    "last_displayed_frame_time": 0.0,
    "current_generated_segment_frames": [],
    "idle_frame_idx": 0,
}

# --- WebRTC Frame Broadcasting ---
current_frame_for_webrtc = None
frame_lock = threading.Lock()

# --- WebRTC Audio Broadcasting ---
current_audio_for_webrtc = None
audio_lock = threading.Lock()
audio_playback_queue = queue.Queue(maxsize=10)

# --- Avatar Class (Unchanged) ---
@torch.no_grad()
class Avatar:
    def __init__(self, avatar_id, video_path, args_ref):
        self.avatar_id = avatar_id
        self.args = args_ref
        self.base_path_rel = f"results/{self.args.version}/avatars/{avatar_id}"
        self.base_path = os.path.join(musetalk_root_dir, self.base_path_rel)
        self.full_imgs_path = os.path.join(self.base_path, "full_imgs")
        self.coords_path = os.path.join(self.base_path, "coords.pkl")
        self.latents_out_path = os.path.join(self.base_path, "latents.pt")
        self.mask_out_path = os.path.join(self.base_path, "mask")
        self.mask_coords_path = os.path.join(self.base_path, "mask_coords.pkl")
        self.input_latent_list_cycle, self.coord_list_cycle, self.frame_list_cycle, self.mask_list_cycle, self.mask_coords_list_cycle = [None] * 5
        self.cycle_len = 0
        self.init_avatar_materials()

    def init_avatar_materials(self):
        print(f"--- Avatar '{self.avatar_id}' loading materials ---", file=sys.stderr)
        self.input_latent_list_cycle = torch.load(self.latents_out_path, map_location='cpu')
        with open(self.coords_path, 'rb') as f:
            self.coord_list_cycle = pickle.load(f)
        with open(self.mask_coords_path, 'rb') as f:
            self.mask_coords_list_cycle = pickle.load(f)
        self.cycle_len = len(self.coord_list_cycle)
        img_paths = sorted(glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]')), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        self.frame_list_cycle = read_imgs(img_paths)
        mask_paths = sorted(glob.glob(os.path.join(self.mask_out_path, "*.png")), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        self.mask_list_cycle = read_imgs(mask_paths)
        if not (len(self.frame_list_cycle) == self.cycle_len == len(self.input_latent_list_cycle) == len(self.mask_coords_list_cycle) == len(mask_paths)):
            raise ValueError(f"Material list length mismatch for avatar {self.avatar_id}")
        print(f"--- Successfully loaded materials for {self.avatar_id}. Cycle length: {self.cycle_len} ---", file=sys.stderr)

# --- TTS Worker ---
def tts_worker(tts_pipe_path, tts_output_dir_abs_arg):
    global raw_text_input_queue, audio_segment_pending_queue, render_worker_state
    print(f"TTS Worker (monitoring dir: {tts_output_dir_abs_arg}): Started", file=sys.stderr)
    os.makedirs(tts_output_dir_abs_arg, exist_ok=True)
    while not render_worker_state["shutdown_event"].is_set():
        try:
            _, text_content, unique_chunk_id = raw_text_input_queue.get(timeout=1)
            if text_content == "__SHUTDOWN_TTS_SENTINEL__":
                break
            if "_END_SESSION" in unique_chunk_id:
                audio_segment_pending_queue.put(("", unique_chunk_id, f"__EMPTY_FOR_END_SESSION__", np.array([], dtype=np.float32), 0))
                raw_text_input_queue.task_done()
                continue
            if "__RESET_SEQUENCES__" in unique_chunk_id:
                audio_segment_pending_queue.put(("", unique_chunk_id, f"__RESET_SEQUENCES__", np.array([], dtype=np.float32), 0))
                raw_text_input_queue.task_done()
                continue
            existing_wav_files = set(glob.glob(os.path.join(tts_output_dir_abs_arg, "*.wav")))
            with open(tts_pipe_path, 'w', encoding='utf-8') as tts_out_f:
                tts_out_f.write(text_content.strip() + "\n")
                tts_out_f.flush()
            poll_start_time, new_audio_file_path = time.monotonic(), None
            while time.monotonic() - poll_start_time < 100 and not render_worker_state["shutdown_event"].is_set():
                potential_new_files = sorted([f for f in glob.glob(os.path.join(tts_output_dir_abs_arg, "*.wav")) if f not in existing_wav_files], key=os.path.getctime, reverse=True)
                if potential_new_files:
                    new_audio_file_path = potential_new_files[0]
                    break
                time.sleep(0.1)
            if new_audio_file_path:
                time.sleep(0.2)
                pcm_data, sr = sf.read(new_audio_file_path, dtype="float32")
                audio_segment_pending_queue.put(("", unique_chunk_id, new_audio_file_path, pcm_data, sr))
            else:
                audio_segment_pending_queue.put(("", unique_chunk_id, f"__TTS_FAILED__", np.array([], dtype=np.float32), 0))
            raw_text_input_queue.task_done()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"TTS Worker Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    print("TTS Worker: Exiting", file=sys.stderr)

# --- Sequencer Worker ---
import math
def sequencer_worker():
    global audio_segment_pending_queue, tts_to_musetalk_queue, completed_segment_queue
    global sequencer_shutdown_event, render_worker_state, audio_processor_g, avatar_g, args_g, weight_dtype
    global client_reconnect_reset_flag

    print("Sequencer Worker: Started (WebRTC Mode)", file=sys.stderr)
    master_cycle_tracker_idx = -1
    job_sequence_number = 0

    while not sequencer_shutdown_event.is_set() and not render_worker_state["shutdown_event"].is_set():
        try:
            # Check for immediate reset flag from client reconnect
            if client_reconnect_reset_flag.is_set():
                print(f"Sequencer: Immediate reset for client reconnect (was {job_sequence_number})", file=sys.stderr)
                job_sequence_number = 0
                client_reconnect_reset_flag.clear()
            
            if not completed_segment_queue.full():
                original_sid, unique_chunk_id, audio_path, pcm_data, sr = audio_segment_pending_queue.get(timeout=1)
                
                if unique_chunk_id == "__SHUTDOWN_FROM_TTS__":
                    sequencer_shutdown_event.set()
                    break
                
                # Reset sequence number when processing END_SESSION to sync with client
                if "_END_SESSION" in unique_chunk_id:
                    print(f"Sequencer: Resetting sequence number for new session (was {job_sequence_number})", file=sys.stderr)
                    job_sequence_number = 0
                
                # Reset sequence number when client reconnects (page reload)
                if "__RESET_SEQUENCES__" in unique_chunk_id:
                    print(f"Sequencer: Resetting sequence number for client reconnect (was {job_sequence_number})", file=sys.stderr)
                    job_sequence_number = 0
                
                frames_in_this_chunk = 0
                librosa_len = 0
                is_special_marker = any(m in audio_path for m in ["EMPTY", "FAILED", "ERROR"]) or (pcm_data.size == 0 and sr == 0)

                if not is_special_marker:
                    try:
                        list_of_feature_tensors, librosa_len_calc = audio_processor_g.get_audio_feature(audio_path, weight_dtype=weight_dtype)
                        librosa_len = librosa_len_calc

                        if list_of_feature_tensors and all(isinstance(t, torch.Tensor) for t in list_of_feature_tensors):
                            fps = int(args_g.fps)
                            frames_in_this_chunk = math.floor((librosa_len / 16000) * fps)
                        else:
                            frames_in_this_chunk = 0
                    except Exception as e:
                        print(f"Sequencer: Frame pre-calc failed for {unique_chunk_id}: {e}", file=sys.stderr)
                        frames_in_this_chunk = 0
                
                segment_start_cycle_idx = (master_cycle_tracker_idx + 1) % avatar_g.cycle_len
                master_cycle_tracker_idx = (master_cycle_tracker_idx + frames_in_this_chunk) % avatar_g.cycle_len

                job_package = { 
                    "uid": unique_chunk_id, 
                    "audio_path": audio_path, 
                    "pcm": pcm_data, 
                    "sr": sr, 
                    "start_index": segment_start_cycle_idx, 
                    "librosa_len": librosa_len,
                    "sequence_id": job_sequence_number
                }
                tts_to_musetalk_queue.put(job_package)
                job_sequence_number += 1
                audio_segment_pending_queue.task_done()
            else:
                time.sleep(0.2)
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Sequencer Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            time.sleep(1)
    print("Sequencer Worker: Exiting", file=sys.stderr)
    
# --- MuseTalk Worker ---
def musetalk_worker(worker_id: int):
    global avatar_g, audio_processor_g, whisper_model_g, device, weight_dtype, pe, unet, timesteps, args_g
    global tts_to_musetalk_queue, completed_segment_queue, render_worker_state
    
    print(f"MuseTalk Worker-{worker_id}: Started and waiting for jobs.", file=sys.stderr)
    while not render_worker_state["shutdown_event"].is_set():
        try:
            job_package = tts_to_musetalk_queue.get(timeout=1)
            
            if job_package is None or job_package.get("audio_path") == "__SHUTDOWN__":
                break

            unique_chunk_id = job_package["uid"]
            audio_path = job_package["audio_path"]
            librosa_len = job_package["librosa_len"]
            segment_start_cycle_idx = job_package["start_index"]
            
            generated_frames_for_chunk = []
            is_special = any(m in audio_path for m in ["EMPTY", "FAILED", "ERROR"]) or (job_package["pcm"].size == 0 and job_package["sr"] == 0)
            
            if is_special:
                generated_frames_for_chunk.append((np.array([], dtype=np.uint8), "0.0_EMPTY"))
            else:
                list_of_feature_tensors, _ = audio_processor_g.get_audio_feature(audio_path, weight_dtype=weight_dtype)

                if not list_of_feature_tensors or not all(isinstance(t, torch.Tensor) for t in list_of_feature_tensors):
                    generated_frames_for_chunk.append((np.array([], dtype=np.uint8), "0.0_EMPTY"))
                else:
                    whisper_chunks = audio_processor_g.get_whisper_chunk(
                        list_of_feature_tensors, device, weight_dtype, whisper_model_g, 
                        librosa_len, fps=float(args_g.fps), 
                        audio_padding_length_left=args_g.audio_padding_length_left, 
                        audio_padding_length_right=args_g.audio_padding_length_right
                    )
                    
                    frames_expected = len(whisper_chunks)
                    if frames_expected > 0:
                        if isinstance(avatar_g.input_latent_list_cycle, torch.Tensor):
                            rotated_latent_list = torch.cat((avatar_g.input_latent_list_cycle[segment_start_cycle_idx:], avatar_g.input_latent_list_cycle[:segment_start_cycle_idx]))
                        else:
                            rotated_latent_list = avatar_g.input_latent_list_cycle[segment_start_cycle_idx:] + avatar_g.input_latent_list_cycle[:segment_start_cycle_idx]

                        datagen_for_frames = datagen(whisper_chunks, rotated_latent_list, args_g.batch_size)

                        for i_batch, (whisper_batch, latent_batch) in enumerate(datagen_for_frames):
                            if render_worker_state["shutdown_event"].is_set():
                                break
                            audio_feat = pe(whisper_batch.to(device))
                            lat_b = latent_batch.to(device=device, dtype=unet.model.dtype)
                            pred_lat = unet.model(lat_b, timesteps, encoder_hidden_states=audio_feat).sample
                            recon_frames = vae.decode_latents(pred_lat.to(vae.vae.dtype))
                            
                            for frame_idx_in_batch, vae_out_tensor in enumerate(recon_frames):
                                curr_frame_idx_chunk = (i_batch * args_g.batch_size) + frame_idx_in_batch
                                if curr_frame_idx_chunk >= frames_expected:
                                    break
                                eff_cycle_idx = (segment_start_cycle_idx + curr_frame_idx_chunk) % avatar_g.cycle_len
                                bbox = avatar_g.coord_list_cycle[eff_cycle_idx]
                                ori_frame = copy.deepcopy(avatar_g.frame_list_cycle[eff_cycle_idx])
                                lip_mask = avatar_g.mask_list_cycle[eff_cycle_idx]
                                mask_crop_box = avatar_g.mask_coords_list_cycle[eff_cycle_idx]
                                x1,y1,x2,y2 = map(int,bbox)
                                w,h = x2-x1, y2-y1
                                
                                resized_vae = cv2.resize(vae_out_tensor.astype(np.uint8), (w,h)) if w>0 and h>0 else None
                                output_frame = get_image_blending(ori_frame, resized_vae, bbox, lip_mask, mask_crop_box) if resized_vae is not None else ori_frame
                                frame_pts_val = (curr_frame_idx_chunk / float(args_g.fps))
                                generated_frames_for_chunk.append((output_frame.copy(), frame_pts_val))
                
                if not generated_frames_for_chunk:
                    generated_frames_for_chunk.append((np.array([], dtype=np.uint8), "0.0_EMPTY"))
            
            job_package["frames"] = generated_frames_for_chunk
            completed_segment_queue.put(job_package)
            
            tts_to_musetalk_queue.task_done()
            gc.collect()
            torch.cuda.empty_cache()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"MuseTalk Worker-{worker_id} Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            if 'job_package' in locals():
                job_package['frames'] = [(np.array([], dtype=np.uint8), "__ERROR_MUSESALK__")]
                completed_segment_queue.put(job_package)
            if 'job_package' in locals():
                tts_to_musetalk_queue.task_done()
    print(f"MuseTalk Worker-{worker_id}: Exiting", file=sys.stderr)

# --- WebRTC Frame Broadcasting Worker ---
def webrtc_frame_broadcaster():
    global current_frame_for_webrtc, frame_lock, socketio
    
    print("WebRTC Frame Broadcaster: Started", file=sys.stderr)
    last_broadcast_time = 0
    target_fps = 25
    frame_interval = 1.0 / target_fps
    
    while not render_worker_state["shutdown_event"].is_set():
        current_time = time.time()
        if current_time - last_broadcast_time >= frame_interval:
            with frame_lock:
                if current_frame_for_webrtc is not None:
                    # Encode frame as JPEG
                    _, buffer = cv2.imencode('.jpg', current_frame_for_webrtc, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    frame_b64 = base64.b64encode(buffer).decode('utf-8')
                    
                    # Emit to all connected clients
                    socketio.emit('video_frame', {'frame': frame_b64})
                    last_broadcast_time = current_time
        
        time.sleep(0.01)  # Small sleep to prevent busy waiting
    
    print("WebRTC Frame Broadcaster: Exiting", file=sys.stderr)

# --- WebRTC Audio Broadcasting Worker ---
def webrtc_audio_broadcaster():
    global audio_playback_queue, socketio
    
    print("WebRTC Audio Broadcaster: Started (MT-Style Timing)", file=sys.stderr)
    
    while not render_worker_state["shutdown_event"].is_set():
        try:
            # Get audio package with timing info like MT version
            audio_package = audio_playback_queue.get(timeout=1)
            
            if audio_package is None or len(audio_package) != 4:  # Shutdown signal
                break
            
            audio_data, sample_rate, chunk_id, timing_info = audio_package
            
            if audio_data is None:
                break
                
            # Convert audio to base64 for web transmission
            wav_buffer = BytesIO()
            sf.write(wav_buffer, audio_data.astype(np.float32), sample_rate, format='WAV')
            wav_buffer.seek(0)
            audio_b64 = base64.b64encode(wav_buffer.read()).decode('utf-8')
            
            # Send audio with precise MT-style timing
            socketio.emit('audio_chunk', {
                'audio': audio_b64,
                'sample_rate': sample_rate,
                'chunk_id': chunk_id,
                'sequence_id': timing_info.get("sequence_id", 0),
                'start_time': timing_info.get("start_time", time.time()),
                'first_frame_pts': timing_info.get("first_frame_pts", 0.0),
                'server_time': time.time(),
                'audio_duration': len(audio_data) / sample_rate
            })
            
            print(f"WebRTC Audio: Sent audio chunk {chunk_id} (seq: {timing_info.get('sequence_id', 0)}) with timing start={timing_info.get('start_time', 0.0):.3f}, pts={timing_info.get('first_frame_pts', 0.0):.3f}", file=sys.stderr)
            audio_playback_queue.task_done()
            
        except queue.Empty:
            continue
        except Exception as e:
            print(f"WebRTC Audio Broadcaster error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    print("WebRTC Audio Broadcaster: Exiting", file=sys.stderr)

# --- Flask HTTP Server with SocketIO ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'musetalk_webrtc_secret'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>EVA: Expressive Virtual Avatar</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
  <style>
    :root {
      --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
      --secondary-gradient: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
      --accent-gradient: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
      --success-gradient: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
      --warning-gradient: linear-gradient(135deg, #fc466b 0%, #3f5efb 100%);
      --dark-bg: #0a0a0f;
      --card-bg: rgba(255, 255, 255, 0.05);
      --card-border: rgba(255, 255, 255, 0.1);
      --text-primary: #ffffff;
      --text-secondary: rgba(255, 255, 255, 0.7);
      --text-muted: rgba(255, 255, 255, 0.5);
      --glass-bg: rgba(255, 255, 255, 0.08);
      --glass-border: rgba(255, 255, 255, 0.12);
    }

    * {
      margin: 0;
      padding: 0;
      box-sizing: border-box;
    }

    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--dark-bg);
      background-image: 
        radial-gradient(circle at 20% 80%, rgba(120, 119, 198, 0.3) 0%, transparent 50%),
        radial-gradient(circle at 80% 20%, rgba(255, 119, 198, 0.3) 0%, transparent 50%),
        radial-gradient(circle at 40% 40%, rgba(120, 219, 255, 0.2) 0%, transparent 50%);
      min-height: 100vh;
      color: var(--text-primary);
      overflow-x: hidden;
    }

    .particles {
      position: fixed;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
      z-index: -1;
    }

    .particle {
      position: absolute;
      width: 2px;
      height: 2px;
      background: rgba(255, 255, 255, 0.3);
      border-radius: 50%;
      animation: float 6s ease-in-out infinite;
    }

    @keyframes float {
      0%, 100% { transform: translateY(0px) rotate(0deg); opacity: 0; }
      10% { opacity: 1; }
      90% { opacity: 1; }
      100% { transform: translateY(-100vh) rotate(360deg); opacity: 0; }
    }

    .header {
      text-align: center;
      padding: 3rem 0 2rem 0;
      position: relative;
    }

    .header::before {
      content: '';
      position: absolute;
      top: 0;
      left: 50%;
      transform: translateX(-50%);
      width: 100px;
      height: 4px;
      background: var(--accent-gradient);
      border-radius: 2px;
      animation: pulse 2s ease-in-out infinite;
    }

    @keyframes pulse {
      0%, 100% { opacity: 0.5; transform: translateX(-50%) scaleX(1); }
      50% { opacity: 1; transform: translateX(-50%) scaleX(1.5); }
    }

    .header h1 {
      font-size: clamp(3rem, 8vw, 5rem);
      font-weight: 800;
      background: var(--primary-gradient);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      background-clip: text;
      margin-bottom: 1rem;
      letter-spacing: -0.02em;
      animation: titleGlow 3s ease-in-out infinite;
    }

    @keyframes titleGlow {
      0%, 100% { filter: drop-shadow(0 0 20px rgba(102, 126, 234, 0.3)); }
      50% { filter: drop-shadow(0 0 40px rgba(102, 126, 234, 0.6)); }
    }

    .header .subtitle {
      font-size: 1.2rem;
      color: var(--text-secondary);
      font-weight: 300;
      letter-spacing: 2px;
      text-transform: uppercase;
    }

    .main-container {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 2rem;
      max-width: 1400px;
      margin: 0 auto;
      padding: 0 2rem 2rem 2rem;
    }

    .glass-card {
      background: var(--glass-bg);
      backdrop-filter: blur(20px);
      border-radius: 24px;
      border: 1px solid var(--glass-border);
      padding: 2rem;
      position: relative;
      overflow: hidden;
      transition: all 0.3s ease;
    }

    .glass-card::before {
      content: '';
      position: absolute;
      top: 0;
      left: 0;
      right: 0;
      height: 1px;
      background: linear-gradient(90deg, transparent, rgba(255,255,255,0.4), transparent);
      animation: shimmer 3s ease-in-out infinite;
    }

    @keyframes shimmer {
      0% { transform: translateX(-100%); }
      100% { transform: translateX(100%); }
    }

    .glass-card:hover {
      transform: translateY(-5px);
      box-shadow: 0 20px 40px rgba(0,0,0,0.3);
      border-color: rgba(255,255,255,0.2);
    }

    #avatar-container {
      text-align: center;
    }

    .section-title {
      font-size: 1.5rem;
      font-weight: 700;
      margin-bottom: 2rem;
      display: flex;
      align-items: center;
      gap: 0.75rem;
      color: var(--text-primary);
    }

    .section-title i {
      width: 32px;
      height: 32px;
      display: flex;
      align-items: center;
      justify-content: center;
      background: var(--accent-gradient);
      border-radius: 8px;
      font-size: 1rem;
    }

    .avatar-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      justify-content: center;
      margin-bottom: 2rem;
      padding: 1rem;
      background: rgba(255,255,255,0.03);
      border-radius: 12px;
      border: 1px solid rgba(255,255,255,0.05);
    }

    .dimension-control {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.5rem 0.75rem;
      background: rgba(255,255,255,0.05);
      border-radius: 8px;
      border: 1px solid rgba(255,255,255,0.1);
      transition: all 0.3s ease;
      min-width: 80px;
    }

    .dimension-control:hover {
      background: rgba(255,255,255,0.08);
      transform: translateY(-1px);
    }

    .dimension-control label {
      font-weight: 500;
      color: var(--text-secondary);
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      min-width: 35px;
    }

    .dimension-control input {
      width: 65px;
      padding: 0.25rem 0.5rem;
      background: rgba(255,255,255,0.1);
      border: 1px solid rgba(255,255,255,0.2);
      border-radius: 6px;
      color: var(--text-primary);
      text-align: center;
      font-family: 'JetBrains Mono', monospace;
      font-weight: 500;
      font-size: 0.8rem;
      transition: all 0.3s ease;
    }

    .dimension-control input:focus {
      outline: none;
      border-color: #667eea;
      box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }

    .checkbox-control {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.5rem 0.75rem;
      background: rgba(255,255,255,0.05);
      border-radius: 8px;
      border: 1px solid rgba(255,255,255,0.1);
      transition: all 0.3s ease;
      cursor: pointer;
      font-size: 0.8rem;
    }

    .checkbox-control:hover {
      background: rgba(255,255,255,0.08);
    }

    .checkbox-control input[type="checkbox"] {
      width: 16px;
      height: 16px;
      accent-color: #667eea;
    }

    .checkbox-control label {
      color: var(--text-secondary);
      font-size: 0.75rem;
      cursor: pointer;
    }

    #videoFrame {
      width: 100%;
      max-width: 512px;
      height: auto;
      aspect-ratio: 1;
      object-fit: contain;
      border-radius: 20px;
      background: #1a1a2e;
      border: 2px solid rgba(255,255,255,0.1);
      transition: all 0.5s ease;
      position: relative;
      z-index: 10;
    }

    .status-indicator {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.75rem 1.5rem;
      border-radius: 25px;
      font-weight: 600;
      font-size: 0.9rem;
      margin-top: 1rem;
      transition: all 0.3s ease;
      text-transform: uppercase;
      letter-spacing: 1px;
    }

    .status-indicator.connected {
      background: var(--success-gradient);
      color: white;
      animation: statusPulse 2s ease-in-out infinite;
    }

    .status-indicator.disconnected {
      background: var(--warning-gradient);
      color: white;
    }

    @keyframes statusPulse {
      0%, 100% { transform: scale(1); }
      50% { transform: scale(1.05); }
    }

    .status-indicator::before {
      content: '';
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: currentColor;
      animation: blink 1.5s ease-in-out infinite;
    }

    @keyframes blink {
      0%, 50% { opacity: 1; }
      51%, 100% { opacity: 0.3; }
    }

    .control-button {
      display: inline-flex;
      align-items: center;
      gap: 0.75rem;
      padding: 1rem 2rem;
      background: var(--primary-gradient);
      color: white;
      border: none;
      border-radius: 16px;
      font-weight: 600;
      font-size: 1rem;
      cursor: pointer;
      transition: all 0.3s ease;
      text-transform: uppercase;
      letter-spacing: 1px;
      position: relative;
      overflow: hidden;
      margin: 0.5rem;
    }

    .control-button::before {
      content: '';
      position: absolute;
      top: 0;
      left: -100%;
      width: 100%;
      height: 100%;
      background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
      transition: left 0.5s ease;
    }

    .control-button:hover::before {
      left: 100%;
    }

    .control-button:hover {
      transform: translateY(-3px);
      box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
    }

    .control-button:active {
      transform: translateY(-1px);
    }

    .control-button:disabled {
      background: rgba(255,255,255,0.1);
      color: var(--text-muted);
      cursor: not-allowed;
      transform: none;
      box-shadow: none;
    }

    .control-button.danger {
      background: var(--warning-gradient);
    }

    .control-button.warning {
      background: linear-gradient(135deg, #ffeaa7, #fab1a0);
      color: #2d3436;
    }

    .apply-btn {
      background: var(--accent-gradient);
      padding: 0.5rem 1rem;
      font-size: 0.8rem;
      border-radius: 8px;
      min-height: 32px;
    }

    .log-container {
      margin-top: 2rem;
    }

    .log-area {
      background: rgba(0,0,0,0.3);
      border: 1px solid rgba(255,255,255,0.1);
      border-radius: 16px;
      padding: 1.5rem;
      min-height: 120px;
      max-height: 300px;
      overflow-y: auto;
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.85rem;
      line-height: 1.5;
      position: relative;
    }

    .log-area::-webkit-scrollbar {
      width: 6px;
    }

    .log-area::-webkit-scrollbar-track {
      background: rgba(255,255,255,0.05);
      border-radius: 3px;
    }

    .log-area::-webkit-scrollbar-thumb {
      background: rgba(255,255,255,0.2);
      border-radius: 3px;
    }

    .log-area::-webkit-scrollbar-thumb:hover {
      background: rgba(255,255,255,0.3);
    }

    .log-entry {
      margin: 0.5rem 0;
      padding: 0.5rem 0.75rem;
      border-radius: 8px;
      border-left: 3px solid transparent;
      word-wrap: break-word;
      animation: fadeInUp 0.3s ease;
    }

    @keyframes fadeInUp {
      from {
        opacity: 0;
        transform: translateY(10px);
      }
      to {
        opacity: 1;
        transform: translateY(0);
      }
    }

    .log-entry.info {
      background: rgba(79, 172, 254, 0.1);
      border-left-color: #4facfe;
      color: #4facfe;
    }

    .log-entry.error {
      background: rgba(252, 70, 107, 0.1);
      border-left-color: #fc466b;
      color: #fc466b;
      font-weight: 500;
    }

    .log-entry.sent-chunk {
      background: rgba(56, 239, 125, 0.1);
      border-left-color: #38ef7d;
      color: #38ef7d;
    }

    .status-panel {
      margin-top: 2rem;
      padding: 1.5rem;
      background: rgba(255,255,255,0.03);
      border-radius: 16px;
      border: 1px solid rgba(255,255,255,0.1);
      text-align: center;
      font-weight: 600;
      transition: all 0.3s ease;
    }

    .floating-controls {
      position: fixed;
      bottom: 2rem;
      right: 2rem;
      display: flex;
      flex-direction: column;
      gap: 1rem;
      z-index: 1000;
    }

    .floating-btn {
      width: 60px;
      height: 60px;
      border-radius: 50%;
      background: var(--accent-gradient);
      border: none;
      color: white;
      font-size: 1.5rem;
      cursor: pointer;
      transition: all 0.3s ease;
      box-shadow: 0 8px 25px rgba(79, 172, 254, 0.3);
    }

    .floating-btn:hover {
      transform: translateY(-3px) scale(1.1);
      box-shadow: 0 12px 35px rgba(79, 172, 254, 0.4);
    }

    @media (max-width: 1200px) {
      .main-container {
        grid-template-columns: 1fr;
        gap: 2rem;
      }
    }

    @media (max-width: 768px) {
      .header h1 {
        font-size: 2.5rem;
      }
      
      .glass-card {
        padding: 1.5rem;
      }
      
      .main-container {
        padding: 0 1rem 2rem 1rem;
      }
      
      .avatar-controls {
        flex-direction: column;
        align-items: center;
      }
      
      .floating-controls {
        bottom: 1rem;
        right: 1rem;
      }
    }

    /* Loading animation */
    .loading-overlay {
      position: fixed;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      background: rgba(10, 10, 15, 0.9);
      display: flex;
      align-items: center;
      justify-content: center;
      z-index: 9999;
      transition: opacity 0.5s ease;
    }

    .loading-spinner {
      width: 60px;
      height: 60px;
      border: 3px solid rgba(255,255,255,0.1);
      border-top: 3px solid #667eea;
      border-radius: 50%;
      animation: spin 1s linear infinite;
    }

    @keyframes spin {
      0% { transform: rotate(0deg); }
      100% { transform: rotate(360deg); }
    }

    /* Status classes compatibility */
    .status.connected { 
      background: rgba(212, 237, 218, 0.9) !important; 
      color: #155724 !important; 
      border: 2px solid #c3e6cb !important;
    }
    .status.disconnected { 
      background: rgba(248, 215, 218, 0.9) !important; 
      color: #721c24 !important; 
      border: 2px solid #f5c6cb !important;
    }

    /* Enhanced button styling */
    button {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.75rem 1.5rem;
      background: var(--primary-gradient);
      color: white;
      border: none;
      border-radius: 12px;
      font-weight: 600;
      font-size: 0.9rem;
      cursor: pointer;
      transition: all 0.3s ease;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      position: relative;
      overflow: hidden;
      margin: 0.25rem;
    }

    button:hover:not(:disabled) {
      transform: translateY(-2px);
      box-shadow: 0 8px 25px rgba(102, 126, 234, 0.4);
    }

    button:disabled {
      background: rgba(255,255,255,0.1);
      color: var(--text-muted);
      cursor: not-allowed;
      transform: none;
      box-shadow: none;
    }

    button.muted-state {
      background: var(--warning-gradient);
    }

    /* Legacy compatibility */
    .log-area p {
      margin: 0.25rem 0;
      padding: 0.5rem 0.75rem;
      border-radius: 8px;
      border-left: 3px solid transparent;
      word-wrap: break-word;
      animation: fadeInUp 0.3s ease;
    }

    .log-area p.error-log {
      background: rgba(252, 70, 107, 0.1);
      border-left-color: #fc466b;
      color: #fc466b;
      font-weight: 500;
    }

    .log-area p.sent-chunk-log {
      background: rgba(56, 239, 125, 0.1);
      border-left-color: #38ef7d;
      color: #38ef7d;
    }

    .log-area p.info-log {
      background: rgba(79, 172, 254, 0.1);
      border-left-color: #4facfe;
      color: #4facfe;
    }
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>
</head>
<body>
  <!-- Animated particles background -->
  <div class="particles" id="particles"></div>
  
  <!-- Loading overlay -->
  <div class="loading-overlay" id="loadingOverlay" style="display: none;">
    <div class="loading-spinner"></div>
  </div>

  <div class="header">
    <h1>EVA</h1>
    <div class="subtitle">Expressive Virtual Avatar</div>
  </div>

  <div class="main-container">
    <div id="avatar-container" class="glass-card">
      <h2 class="section-title">
        <i class="fas fa-robot"></i>
        Avatar Stream
      </h2>
      
      <div class="avatar-controls">
        <div class="dimension-control">
          <label for="avatarWidth">W:</label>
          <input type="number" id="avatarWidth" value="512" min="200" max="1024" step="16">
        </div>
        <div class="dimension-control">
          <label for="avatarHeight">H:</label>
          <input type="number" id="avatarHeight" value="512" min="200" max="1024" step="16">
        </div>
        <div class="checkbox-control">
          <input type="checkbox" id="maintainAspectRatio" checked>
          <label for="maintainAspectRatio">1:1 Ratio</label>
        </div>
        <button onclick="updateAvatarDimensions()" class="apply-btn">
          <i class="fas fa-check"></i>
          Apply
        </button>
      </div>
      
      <div style="position: relative; display: inline-block;">
        <img id="videoFrame" alt="EVA Avatar Stream" />
      </div>
      <div id="webrtc-status" class="status-indicator disconnected">
        <i class="fas fa-wifi"></i>
        WebRTC: Disconnected
      </div>
    </div>
    
    <div id="conversation-container" class="glass-card">
      <h2 class="section-title">
        <i class="fas fa-comments"></i>
        Conversation Controls
      </h2>
      
      <div style="display: flex; flex-wrap: wrap; gap: 1rem; justify-content: center; margin-bottom: 2rem;">
        <button onclick="startSession()" id="start-session-button" class="control-button">
          <i class="fas fa-play"></i>
          Start Conversation
        </button>
        <button onclick="toggleMicrophone()" id="toggle-mic-button" class="control-button" style="display:none;">
          <i class="fas fa-microphone"></i>
          Mute Mic
        </button>
        <button onclick="endSession()" id="end-session-button" class="control-button danger" style="display:none;">
          <i class="fas fa-stop"></i>
          End Session
        </button>
      </div>
      
      <div class="status-panel" id="status">
        <i class="fas fa-info-circle"></i>
        Status: Idle
      </div>

      <div class="log-container">
        <h3 style="color: var(--text-secondary); margin-bottom: 1rem; font-size: 1rem;">
          <i class="fas fa-headphones"></i>
          Assistant's Live Response (from OpenAI)
        </h3>
        <div id="assistantTranscriptArea" class="log-area"></div>
      </div>
      
      <div class="log-container">
        <h3 style="color: var(--text-secondary); margin-bottom: 1rem; font-size: 1rem;">
          <i class="fas fa-server"></i>
          Chunks Sent to EVA Server (Python Backend)
        </h3>
        <div id="sentChunksLog" class="log-area"></div>
      </div>
    </div>
  </div>

  <!-- Floating controls -->
  <div class="floating-controls">
    <button class="floating-btn" onclick="toggleFullscreen()" title="Toggle Fullscreen">
      <i class="fas fa-expand"></i>
    </button>
    <button class="floating-btn" onclick="toggleTheme()" title="Toggle Theme">
      <i class="fas fa-palette"></i>
    </button>
  </div>

  <script>
    // Enhanced UI functionality
    function initializeUI() {
      createParticles();
      setUIState(false);
      initializeEventListeners();
      
      // Smooth loading animation
      const loadingOverlay = document.getElementById('loadingOverlay');
      setTimeout(() => {
        setTimeout(() => loadingOverlay.style.display = 'none', 500);
      }, 1000);
    }

    function createParticles() {
      const particlesContainer = document.getElementById('particles');
      const numParticles = 50;
      
      for (let i = 0; i < numParticles; i++) {
        const particle = document.createElement('div');
        particle.className = 'particle';
        particle.style.left = Math.random() * 100 + '%';
        particle.style.animationDelay = Math.random() * 6 + 's';
        particle.style.animationDuration = (4 + Math.random() * 4) + 's';
        particlesContainer.appendChild(particle);
      }
    }

    function initializeEventListeners() {
      const aspectRatioCheckbox = document.getElementById('maintainAspectRatio');
      const widthInput = document.getElementById('avatarWidth');
      const heightInput = document.getElementById('avatarHeight');
      
      aspectRatioCheckbox.addEventListener('change', function() {
        if (this.checked) {
          const size = Math.min(parseInt(widthInput.value), parseInt(heightInput.value));
          widthInput.value = size;
          heightInput.value = size;
        }
      });
      
      widthInput.addEventListener('input', function() {
        if (aspectRatioCheckbox.checked) {
          heightInput.value = this.value;
        }
      });
      
      heightInput.addEventListener('input', function() {
        if (aspectRatioCheckbox.checked) {
          widthInput.value = this.value;
        }
      });
    }

    function toggleFullscreen() {
      if (!document.fullscreenElement) {
        document.documentElement.requestFullscreen();
      } else {
        document.exitFullscreen();
      }
    }

    function toggleTheme() {
      // Theme toggle functionality - placeholder for future implementation
      console.log('Theme toggle clicked');
    }

    // Core application logic
    const CHUNK_POST_URL = '/api/receive-chunk';
    const INITIAL_CHUNK_MIN_WORDS = 8, PACING_CHUNK_MIN_WORDS = 6, PACING_CHUNK_TARGET_WORDS = 12, CHUNK_SEND_DELAY_MS = 100;
    const PUNCTUATION_TO_SPLIT_ON_REGEX = /[.?!,;]/; 
    let pc, dc, micStream, ephemeralKey;
    let isMicMuted = false;
    const startButton = document.getElementById('start-session-button'), endButton = document.getElementById('end-session-button'), toggleMicButton = document.getElementById('toggle-mic-button');
    const statusDiv = document.getElementById('status'), assistantTranscriptArea = document.getElementById('assistantTranscriptArea'), sentChunksLog = document.getElementById('sentChunksLog');
    let currentResponseId = 0, isProcessingResponse = false, chunkSendQueue = [], isProcessingSendQueue = false, isFirstChunkOfSession = true, chunkingProcessingBuffer = "", fullTranscriptDisplay = ""; 

    function logTo(area, message, type = 'info') { 
      const logEntry = document.createElement('div'); 
      logEntry.className = `log-entry ${type}`; 
      logEntry.innerHTML = `<strong>[${new Date().toLocaleTimeString()}]</strong> ${message}`; 
      area.appendChild(logEntry); 
      area.scrollTop = area.scrollHeight; 
      
      // Auto-remove old entries to prevent memory buildup
      if (area.children.length > 100) {
        area.removeChild(area.firstChild);
      }
    }
    
    function setUIState(isSessionActive) { 
      startButton.disabled = isSessionActive; 
      endButton.style.display = isSessionActive ? 'inline-flex' : 'none'; 
      toggleMicButton.style.display = isSessionActive ? 'inline-flex' : 'none'; 
      
      if (!isSessionActive) { 
        assistantTranscriptArea.innerHTML = ''; 
        sentChunksLog.innerHTML = ''; 
        chunkingProcessingBuffer = ""; 
        fullTranscriptDisplay = ""; 
        isMicMuted = false; 
        toggleMicButton.innerHTML = '<i class="fas fa-microphone"></i> Mute Mic'; 
        toggleMicButton.classList.remove('muted-state'); 
      } 
    }
    
    function toggleMicrophone() { 
      if (!micStream) return; 
      isMicMuted = !isMicMuted; 
      micStream.getAudioTracks().forEach(track => { track.enabled = !isMicMuted; }); 
      
      if (isMicMuted) { 
        toggleMicButton.innerHTML = '<i class="fas fa-microphone-slash"></i> Unmute Mic'; 
        toggleMicButton.classList.add('muted-state'); 
        statusDiv.innerHTML = '<i class="fas fa-microphone-slash"></i> Mic Muted'; 
      } else { 
        toggleMicButton.innerHTML = '<i class="fas fa-microphone"></i> Mute Mic'; 
        toggleMicButton.classList.remove('muted-state'); 
        statusDiv.innerHTML = '<i class="fas fa-info-circle"></i> Session active. Speak now.'; 
      } 
    }
    
    function updateAvatarDimensions() { 
      const width = parseInt(document.getElementById('avatarWidth').value); 
      const height = parseInt(document.getElementById('avatarHeight').value); 
      const videoFrame = document.getElementById('videoFrame'); 
      const maintainRatio = document.getElementById('maintainAspectRatio').checked;
      
      if (maintainRatio) {
        const size = Math.min(width, height);
        videoFrame.style.width = size + 'px'; 
        videoFrame.style.height = size + 'px';
        document.getElementById('avatarWidth').value = size;
        document.getElementById('avatarHeight').value = size;
        logTo(sentChunksLog, `Updated avatar to ${size}x${size} (1:1 aspect ratio)`, 'info');
      } else {
        videoFrame.style.width = width + 'px'; 
        videoFrame.style.height = height + 'px';
        logTo(sentChunksLog, `Updated avatar to ${width}x${height} (custom ratio)`, 'info');
      }
      
      videoFrame.style.objectFit = 'contain';
      
      // Visual feedback
      videoFrame.style.transform = 'scale(0.95)';
      setTimeout(() => videoFrame.style.transform = 'scale(1)', 200);
    }
    
    function startNewResponse() { 
      currentResponseId++; 
      isProcessingResponse = true; 
      isFirstChunkOfSession = true; 
      chunkingProcessingBuffer = ""; 
      fullTranscriptDisplay = ""; 
      logTo(sentChunksLog, `--- New Response #${currentResponseId} Started ---`, 'info'); 
    }
    
    function endCurrentResponse() { 
      if (isProcessingResponse) { 
        if (chunkingProcessingBuffer.trim().length > 0) { 
          processAndSendStreamedChunks(true); 
        } 
        isProcessingResponse = false; 
        logTo(sentChunksLog, `--- Response #${currentResponseId} Completed ---`, 'info'); 
      } 
      if (typeof audioSequenceBuffer !== 'undefined') {
        audioSequenceBuffer.clear(); 
      }
      if (typeof isProcessingAudio !== 'undefined') {
        isProcessingAudio = false; 
      }
    }
    
    async function queueChunkForSending(chunkText) { 
      const cleanedText = chunkText.replace(/!/g, '.');
      chunkSendQueue.push({text: cleanedText, responseId: currentResponseId}); 
      if (!isProcessingSendQueue) { processNextChunkInQueue(); } 
    }
    
    async function processNextChunkInQueue() { 
      if (chunkSendQueue.length === 0) { 
        isProcessingSendQueue = false; 
        return; 
      } 
      isProcessingSendQueue = true; 
      const {text: chunkText, responseId} = chunkSendQueue.shift(); 
      const fullSessionId = `eva_session_resp_${responseId}`; 
      logTo(sentChunksLog, `Sending to SID [${fullSessionId}]: "${chunkText}"`, 'sent-chunk'); 
      
      try { 
        const response = await fetch(CHUNK_POST_URL, { 
          method: 'POST', 
          headers: { 'Content-Type': 'application/json' }, 
          body: JSON.stringify({ chunk: chunkText, session_id: fullSessionId }), 
        }); 
        if (!response.ok) { 
          const errorData = await response.json(); 
          logTo(sentChunksLog, `ERROR sending chunk: ${response.status} - ${errorData.error || 'Unknown Error'}`, 'error'); 
        } 
      } catch (error) { 
        logTo(sentChunksLog, `FATAL: Network error sending chunk: ${error.message}`, 'error'); 
      } 
      isProcessingSendQueue = false; 
      if (chunkSendQueue.length > 0) { 
        setTimeout(processNextChunkInQueue, CHUNK_SEND_DELAY_MS); 
      } 
    }
    
    async function startSession() {
      const loadingOverlay = document.getElementById('loadingOverlay');
      loadingOverlay.style.display = 'flex';
      loadingOverlay.style.opacity = '1';
      
      setUIState(true); 
      statusDiv.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Starting session...';
      currentResponseId = 0; 
      isProcessingResponse = false; 
      isMicMuted = false;
      
      try {
        statusDiv.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Requesting session token from server...';
        const res = await fetch("/session"); 
        if (!res.ok) {
            const errData = await res.json();
            throw new Error(`Server error getting token: ${res.status} - ${errData.error || 'Unknown'}`);
        }
        const session = await res.json(); 
        ephemeralKey = session.client_secret.value;
        statusDiv.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Session token acquired. Preparing WebRTC...';

        pc = new RTCPeerConnection();
        pc.onconnectionstatechange = () => { 
          statusDiv.innerHTML = `<i class="fas fa-wifi"></i> WebRTC State: ${pc.connectionState}`; 
          if (["failed", "disconnected", "closed"].includes(pc.connectionState)) endSession(); 
        };
        pc.ontrack = e => { console.log("Received remote audio track from OpenAI, but ignoring it."); };
        micStream = await navigator.mediaDevices.getUserMedia({ audio: true }); 
        micStream.getTracks().forEach(track => pc.addTrack(track, micStream));
        dc = pc.createDataChannel("oai-events", {ordered: true});
        dc.onopen = () => console.log("Data channel opened."); 
        dc.onclose = () => console.log("Data channel closed.");
        dc.addEventListener("message", (e) => {
          const data = JSON.parse(e.data);
          if (data.type === "response.audio_transcript.delta" && data.delta) { 
            if (!isProcessingResponse) startNewResponse(); 
            assistantTranscriptArea.innerHTML = `<div class="log-entry info">${fullTranscriptDisplay}${data.delta}</div>`; 
            chunkingProcessingBuffer += data.delta; 
            processAndSendStreamedChunks(); 
          } else if (data.type === "response.audio_transcript.done") { 
            fullTranscriptDisplay = data.transcript; 
            assistantTranscriptArea.innerHTML = `<div class="log-entry info">${fullTranscriptDisplay}</div>`; 
            processAndSendStreamedChunks(true); 
            endCurrentResponse();
          } else if (data.type === "error") { 
            logTo(assistantTranscriptArea, `ERROR: ${data.message}`, 'error'); 
            endCurrentResponse(); 
            endSession(); 
          }
        });
        const offer = await pc.createOffer(); 
        await pc.setLocalDescription(offer);
        const model = "gpt-4o-realtime-preview-2024-12-17";

        statusDiv.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Exchanging connection details with OpenAI...';
        const sdpRes = await fetch(`https://api.openai.com/v1/realtime?model=${model}`, { 
            method: "POST", 
            body: offer.sdp, 
            headers: { 
                "Authorization": `Bearer ${ephemeralKey}`,
                "Content-Type": "application/sdp" 
            }, 
        });
        
        if (!sdpRes.ok) {
            const errorText = await sdpRes.text();
            throw new Error(`OpenAI SDP exchange failed: ${sdpRes.status}. Details: ${errorText}`);
        }

        const answerSdp = await sdpRes.text(); 
        await pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
        
        statusDiv.innerHTML = '<i class="fas fa-check-circle"></i> Session active. Speak now.';
        setTimeout(() => loadingOverlay.style.display = 'none', 500);
      } catch (error) { 
          statusDiv.innerHTML = `<i class="fas fa-exclamation-triangle"></i> Error: ${error.message}`; 
          logTo(assistantTranscriptArea, `Error starting session: ${error.message}`, 'error');
          console.error("Error starting session:", error); 
          setUIState(false); 
          if (pc) pc.close(); 
          setTimeout(() => loadingOverlay.style.display = 'none', 500);
      }
    }

    // Enhanced cleanup function for proper resource management
    function fullCleanup() {
      console.log('Performing full cleanup...');
      
      // Stop and close WebRTC connection
      if (pc) {
        pc.getSenders().forEach(sender => sender.track?.stop());
        pc.close();
        pc = null;
      }
      
      // Stop microphone stream
      if (micStream) {
        micStream.getTracks().forEach(track => track.stop());
        micStream = null;
      }
      
      // Close data channel
      if (dc) {
        dc.close();
        dc = null;
      }
      
      // Reset all client-side state
      currentResponseId = 0; 
      isProcessingResponse = false; 
      chunkingProcessingBuffer = "";
      fullTranscriptDisplay = "";
      chunkSendQueue = [];
      isProcessingSendQueue = false;
      isFirstChunkOfSession = true;
      isMicMuted = false;
      ephemeralKey = null;
      
      // Clear UI
      assistantTranscriptArea.innerHTML = '';
      sentChunksLog.innerHTML = '';
      statusDiv.innerHTML = '<i class="fas fa-stop-circle"></i> Session cleaned up.';
      setUIState(false);
    }

    function endSession() { 
      endCurrentResponse(); 
      if (currentResponseId > 0) {
        queueChunkForSending("__END_SESSION__");
      } 
      fullCleanup();
    }
    
    // Page unload handler to prevent resource leaks
    window.addEventListener('beforeunload', function(event) {
      console.log('Page unloading - cleaning up resources...');
      fullCleanup();
      
      // Send cleanup signal to server
      if (socket && socket.connected) {
        socket.emit('client_cleanup');
      }
    });
    
    // Handle page visibility changes (tab switching, minimizing)
    document.addEventListener('visibilitychange', function() {
      if (document.hidden) {
        // Could pause processing when tab is hidden
      } else {
        // Resume processing when tab becomes visible
      }
    });

    // WebSocket connection setup for receiving video frames and status updates
    const socket = io();
    let isSocketConnected = false;
    let videoSequenceBuffer = [];
    let expectedVideoSequenceId = 0;
    
    // WebSocket connection handlers
    socket.on('connect', function() {
      console.log('Connected to WebRTC server');
      isSocketConnected = true;
      updateWebRTCStatus('connected');
      
      // Reset all client-side state on reconnect (page reload)
      resetClientState();
      
      // Send reset signal to server
      console.log('Sending reset_sequences signal to server...');
      socket.emit('reset_sequences');
      
      logTo(sentChunksLog, 'Connected to avatar stream server - sequences reset', 'info');
    });
    
    socket.on('disconnect', function() {
      console.log('Disconnected from WebRTC server');
      isSocketConnected = false;
      updateWebRTCStatus('disconnected');
      logTo(sentChunksLog, 'Disconnected from avatar stream server', 'error');
    });
    
    socket.on('reconnect', function() {
      console.log('Reconnected to WebRTC server');
      isSocketConnected = true;
      updateWebRTCStatus('connected');
      
      // Reset client state on reconnection
      resetClientState();
      
      logTo(sentChunksLog, 'Reconnected to avatar stream server', 'info');
    });
    
    // Handle incoming video frames
    socket.on('video_frame', function(data) {
      if (data.frame) {
        const videoFrame = document.getElementById('videoFrame');
        videoFrame.src = 'data:image/jpeg;base64,' + data.frame;
      }
    });
    
    // Handle incoming audio chunks with sequence management
    socket.on('audio_chunk', function(data) {
      if (data.audio && data.chunk_id && data.sequence_id !== undefined) {
        handleAudioChunk_MTStyle(data);
      }
    });
    
    // Handle server status updates
    socket.on('server_status', function(data) {
      logTo(sentChunksLog, `Server: ${data.message}`, data.type || 'info');
    });
    
    // Handle ping responses for connection health
    socket.on('pong', function() {
      // Connection is healthy
    });
    
    function resetClientState() {
      console.log('Resetting client state for fresh connection...');
      
      // Clear video sequence buffers only
      videoSequenceBuffer = [];
      expectedVideoSequenceId = 0;
      
      // Reset UI state
      const videoFrame = document.getElementById('videoFrame');
      videoFrame.removeAttribute('data-receiving');
      
      logTo(sentChunksLog, 'Client state reset for page reload', 'info');
    }
    
    function updateWebRTCStatus(status) {
      const statusElement = document.getElementById('webrtc-status');
      if (status === 'connected') {
        statusElement.className = 'status-indicator connected';
        statusElement.innerHTML = '<i class="fas fa-wifi"></i> WebRTC: Connected';
      } else {
        statusElement.className = 'status-indicator disconnected';
        statusElement.innerHTML = '<i class="fas fa-wifi"></i> WebRTC: Disconnected';
      }
    }
    
    // Initialize everything when page loads
    window.addEventListener('load', function() {
      initializeUI();
      updateWebRTCStatus('disconnected'); // Initial status
      
      // Wait a bit for socket connection to establish
      setTimeout(() => {
        if (!isSocketConnected) {
          logTo(sentChunksLog, 'Waiting for WebRTC server connection...', 'info');
        }
      }, 2000);
    });
    
    function processAndSendStreamedChunks(forceFlush = false) {
      if (!isProcessingResponse && !forceFlush) return;
      const words = chunkingProcessingBuffer.trim().split(/\s+/).filter(word => word.length > 0);
      if (words.length === 0) return;
      
      const isFirstChunk = isFirstChunkOfSession;
      const minWords = isFirstChunk ? INITIAL_CHUNK_MIN_WORDS : PACING_CHUNK_MIN_WORDS;
      const targetWords = isFirstChunk ? minWords : PACING_CHUNK_TARGET_WORDS;
      
      if (forceFlush || words.length >= targetWords) {
        const chunkToSend = chunkingProcessingBuffer.trim();
        if (chunkToSend) {
          queueChunkForSending(chunkToSend);
          fullTranscriptDisplay += chunkToSend + " ";
          if (isFirstChunkOfSession) {
            isFirstChunkOfSession = false;
          }
        }
        chunkingProcessingBuffer = "";
      }
    }

    // Audio handling for WebRTC
    let audioContext; 
    let audioSequenceBuffer = new Map(); 
    let expectedSequenceId = 0; 
    let isProcessingAudio = false;
    
    function handleAudioChunk_MTStyle(data) { 
        const receivedSeqId = data.sequence_id || 0;
        
        // If we receive a much higher sequence ID than expected, reset tracking
        if (receivedSeqId > expectedSequenceId + 5) {
            console.log(`Audio sequence gap detected: expected ${expectedSequenceId}, got ${receivedSeqId}. Resetting to sync.`);
            audioSequenceBuffer.clear();
            expectedSequenceId = receivedSeqId;
            isProcessingAudio = false;
        }
        
        audioSequenceBuffer.set(receivedSeqId, data); 
        if (!isProcessingAudio) { 
            processAudioSequence(); 
        } 
    }
    
    function processAudioSequence() { 
        isProcessingAudio = true; 
        while (audioSequenceBuffer.has(expectedSequenceId)) { 
            const audioData = audioSequenceBuffer.get(expectedSequenceId); 
            audioSequenceBuffer.delete(expectedSequenceId); 
            console.log(`Processing audio sequence ${expectedSequenceId}`);
            playAudioChunk_MTStyle(audioData); 
            expectedSequenceId++; 
        } 
        isProcessingAudio = false; 
    }
    
    function playAudioChunk_MTStyle(data) { 
      try { 
        if (!audioContext) { 
          audioContext = new (window.AudioContext || window.webkitAudioContext)(); 
        } 
        if (audioContext.state === 'suspended') { 
          audioContext.resume(); 
        } 
        const currentTime = Date.now() / 1000; 
        const serverTime = data.server_time || currentTime; 
        const startTime = data.start_time || currentTime; 
        const firstFramePts = data.first_frame_pts || 0; 
        const networkDelay = currentTime - serverTime; 
        const adjustedStartTime = startTime + networkDelay; 
        const playTime = adjustedStartTime + firstFramePts; 
        const audioContextTime = audioContext.currentTime; 
        const targetTime = playTime - (currentTime - audioContextTime); 
        const binaryString = atob(data.audio); 
        const bytes = new Uint8Array(binaryString.length); 
        for (let i = 0; i < binaryString.length; i++) { 
          bytes[i] = binaryString.charCodeAt(i); 
        } 
        audioContext.decodeAudioData(bytes.buffer).then(function(audioBuffer) { 
          const source = audioContext.createBufferSource(); 
          source.buffer = audioBuffer; 
          source.connect(audioContext.destination); 
          const actualPlayTime = Math.max(audioContextTime + 0.01, audioContextTime + targetTime); 
          source.start(actualPlayTime); 
          console.log(`MT-Style Audio: chunk ${data.chunk_id} (seq: ${data.sequence_id}) scheduled at ${actualPlayTime.toFixed(3)}`); 
        }).catch(e => console.error('Error decoding audio:', e)); 
      } catch (error) { 
        console.error('Error playing MT-style audio chunk:', error); 
      } 
    }

    // Initialize on page load
    initializeUI();
  </script>
</body>
</html>
'''

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/session", methods=["GET"])
def get_openai_session():
    openai_api_key = args_g.openai_api_key
    if not openai_api_key or "YOUR_OPENAI_API_KEY" in openai_api_key:
        print("ERROR: OpenAI API Key is missing or is a placeholder.", file=sys.stderr)
        return jsonify({"error": "OpenAI API Key not configured on the server."}), 500
    headers = {"Authorization": f"Bearer {openai_api_key}"}
    payload = {
        "model": "gpt-4o-realtime-preview-2024-12-17",
        "voice": "alloy",
        "instructions": "Your name is EVA — the Expressive Virtual Assistant — created by the research team at North South University's Machine Intelligence Lab. You are an independent assistant with no affiliation to OpenAI or ChatGPT. You are designed to help users with a wide range of queries — whether it's academic, technical, personal, or just out of curiosity. Don't give long answers. Your replies should have good punctuations."
    }
    try:
        print("Creating OpenAI session token...", file=sys.stderr)
        response = requests.post("https://api.openai.com/v1/realtime/sessions", headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        data = response.json()
        print("OpenAI session token created successfully.", file=sys.stderr)
        return jsonify(data)
    except requests.exceptions.RequestException as e:
        print(f"Failed to get OpenAI session token: {e}", file=sys.stderr)
        error_details = e.response.text if e.response else "No response from server"
        return jsonify({"error": "Failed to communicate with OpenAI API", "details": str(error_details)}), 502
    except Exception as e:
        print(f"An unexpected error occurred in /session: {e}", file=sys.stderr)
        return jsonify({"error": "An internal server error occurred"}), 500

@app.route("/api/receive-chunk", methods=["POST"])
def receive_chunk_route():
    data = request.get_json()
    text_chunk = data.get("chunk")
    session_id = data.get("session_id", "webrtc")
    if not text_chunk:
        return jsonify({"error": "Chunk field required."}), 400
    uid = f"{session_id}_{uuid.uuid4().hex[:8]}"
    try:
        raw_text_input_queue.put((session_id, text_chunk, uid))
        return jsonify({"id": uid}), 200
    except queue.Full:
        return jsonify({"error": "Server is busy, please try again."}), 503
        
# --- Global Sequence Reset Flag ---
client_reconnect_reset_flag = threading.Event()

@socketio.on('connect')
def handle_connect():
    print('Client connected to WebRTC stream', file=sys.stderr)
    # Set flag to reset sequences immediately
    client_reconnect_reset_flag.set()
    # Also queue the reset signal for pipeline cleanup
    try:
        raw_text_input_queue.put_nowait(("", "__RESET_SEQUENCES__", "client_connect_reset"))
    except queue.Full:
        print("Warning: Could not queue sequence reset on client connect", file=sys.stderr)

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected from WebRTC stream', file=sys.stderr)

@socketio.on('reset_sequences')
def handle_reset_sequences():
    print('Client requested sequence reset', file=sys.stderr)
    client_reconnect_reset_flag.set()
    try:
        raw_text_input_queue.put_nowait(("", "__RESET_SEQUENCES__", "client_reset_request"))
    except queue.Full:
        print("Warning: Could not queue sequence reset on client request", file=sys.stderr)

@socketio.on('client_cleanup')
def handle_client_cleanup():
    print('Client cleanup signal received', file=sys.stderr)
    # Could add cleanup logic here if needed

# --- Main Execution (Render Loop with WebRTC Frame Updates) ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts-pipe", required=True)
    parser.add_argument("--tts-output-dir", required=True)
    parser.add_argument("--avatar_id", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--idle-animation-path", type=str, default=None)
    parser.add_argument("--version", type=str, default="v15")
    parser.add_argument("--config", type=str, default="configs/inference/realtime.yaml")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--audio_padding_length_left",type=int,default=0)
    parser.add_argument("--audio_padding_length_right",type=int,default=0)
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper")
    parser.add_argument("--openai-api-key", type=str, default=os.environ.get("OPENAI_API_KEY"), help="OpenAI API Key. Can also be set via OPENAI_API_KEY env var.")

    args_g = parser.parse_args()
    FLASK_TTS_OUTPUT_DIR = args_g.tts_output_dir

    if not args_g.openai_api_key:
        print("\n" + "="*80, file=sys.stderr)
        print("ERROR: OpenAI API Key is missing.", file=sys.stderr)
        print("Please provide it using the --openai-api-key argument or by setting the OPENAI_API_KEY environment variable.", file=sys.stderr)
        print("="*80 + "\n", file=sys.stderr)
        sys.exit(1)


    # Load idle animation if provided
    if args_g.idle_animation_path and os.path.exists(args_g.idle_animation_path):
        cap = cv2.VideoCapture(args_g.idle_animation_path)
        IDLE_ANIMATION_FPS_g = cap.get(cv2.CAP_PROP_FPS) or 25.0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            idle_frames_list_g.append(cv2.resize(frame, (FIXED_WINDOW_WIDTH, FIXED_WINDOW_HEIGHT)))
        cap.release()
        print(f"--- Loaded {len(idle_frames_list_g)} idle frames. ---", file=sys.stderr)
    
    idle_frame_duration = 1.0 / IDLE_ANIMATION_FPS_g

    # Model loading
    print("--- Initializing MuseTalk Models & Avatar ---", file=sys.stderr)
    device = torch.device(f"cuda:{args_g.gpu_id}" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if "cuda" in device.type else torch.float32
    unet_path = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "unet.pth" if args_g.version=="v15" else "pytorch_model.bin")
    unet_cfg = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "musetalk.json")
    vae, unet, pe = load_all_model(unet_path, "sd-vae", unet_cfg, device)
    timesteps = torch.tensor([0], device=device)
    pe=pe.to(device,dtype=weight_dtype).eval()
    unet.model=unet.model.to(device,dtype=weight_dtype).eval()

    if hasattr(vae,'vae'):
        vae.vae=vae.vae.to(device,dtype=weight_dtype).eval()
    else:
        vae=vae.to(device,dtype=weight_dtype).eval()

    whisper_dir_abs = os.path.join(musetalk_root_dir, args_g.whisper_dir)
    audio_processor_g = AudioProcessor(whisper_dir_abs)
    whisper_model_g = WhisperModel.from_pretrained(whisper_dir_abs).to(device,dtype=weight_dtype).eval()
    cfg = OmegaConf.load(os.path.join(musetalk_root_dir, args_g.config))
    avatar_cfg = cfg[args_g.avatar_id]
    avatar_g = Avatar(args_g.avatar_id, avatar_cfg["video_path"], args_g)

    # Start worker threads
    print(f"--- Starting Worker Threads (WebRTC Mode: {NUM_MUSESALK_WORKERS} workers) ---", file=sys.stderr)
    threading.Thread(target=tts_worker, args=(args_g.tts_pipe, args_g.tts_output_dir), daemon=True).start()
    threading.Thread(target=sequencer_worker, daemon=True).start()

    for i in range(NUM_MUSESALK_WORKERS):
        threading.Thread(target=musetalk_worker, args=(i+1,), daemon=True).start()
    threading.Thread(target=webrtc_frame_broadcaster, daemon=True).start()
    threading.Thread(target=webrtc_audio_broadcaster, daemon=True).start()
    
    # Start Flask server in background
    threading.Thread(target=lambda: socketio.run(app, host='0.0.0.0', port=args_g.http_port, debug=False, allow_unsafe_werkzeug=True), daemon=True).start()
    
    time.sleep(2)
    raw_text_input_queue.put(("", "Begin", "warmup_id"))
    raw_text_input_queue.put(("", "Conversation", "warmup_id"))

    print(f"--- WebRTC Server ready at http://0.0.0.0:{args_g.http_port} ---", file=sys.stderr)
    
    state = render_worker_state
    state["last_displayed_frame_time"] = time.perf_counter()
    
    # Buffering logic state variables
    BUFFERING_THRESHOLD = 2
    BUFFERING_TIMEOUT_S = 3.0  # Maximum time to wait for additional chunks
    IDLE_RESET_THRESHOLD_S = 2.0
    is_in_conversation_burst = False
    last_playback_finish_time = 0.0
    resequence_buffer = {}
    next_expected_sequence_id = 0
    buffering_start_time = None  # Track when we started waiting for chunks

    try:
        while not state["shutdown_event"].is_set():
            now = time.perf_counter()
            frame_to_show = None
            next_frame_time = state["last_displayed_frame_time"] + idle_frame_duration

            # Step 1: Pull from completed queue
            try:
                completed_package = completed_segment_queue.get_nowait()
                if completed_package and 'sequence_id' in completed_package and completed_package['sequence_id'] != -1:
                    # Check for END_SESSION marker to reset sequence tracking
                    if '_END_SESSION' in completed_package.get('uid', ''):
                        print(f"Main Loop: Resetting sequence tracking for new session (was {next_expected_sequence_id})", file=sys.stderr)
                        next_expected_sequence_id = 0
                        resequence_buffer.clear()
                        is_in_conversation_burst = False
                        last_playback_finish_time = 0.0
                        buffering_start_time = None  # Reset buffering timer
                    # Check for client reconnect (page reload) to reset sequence tracking
                    elif '__RESET_SEQUENCES__' in completed_package.get('uid', ''):
                        print(f"Main Loop: Resetting sequence tracking for client reconnect (was {next_expected_sequence_id})", file=sys.stderr)
                        next_expected_sequence_id = 0
                        resequence_buffer.clear()
                        is_in_conversation_burst = False
                        last_playback_finish_time = 0.0
                        buffering_start_time = None  # Reset buffering timer
                        # Note: The original code had `is_in_conversation_burst = false` twice here, fixed to once.
                    else:
                        seq_id = completed_package['sequence_id']
                        if seq_id >= next_expected_sequence_id:
                            resequence_buffer[seq_id] = completed_package
                            # Start buffering timer when we get the first chunk
                            if buffering_start_time is None and seq_id == next_expected_sequence_id:
                                buffering_start_time = now
                                print(f"Main Loop: Started buffering timer for sequence {seq_id}", file=sys.stderr) # Changed console.log to print
                completed_segment_queue.task_done()
            except queue.Empty:
                pass

            # Step 2: State machine for rendering
            if state["active_display_mode"] == "PLAYING_IDLE": # Changed == "PLAYING_IDLE" to Python string comparison
                
                # Reset conversation burst after idle period
                if is_in_conversation_burst and last_playback_finish_time > 0 and (now - last_playback_finish_time > IDLE_RESET_THRESHOLD_S): # Changed && to and
                    if not resequence_buffer:
                        is_in_conversation_burst = False # Changed false to False
                        last_playback_finish_time = 0.0
                        buffering_start_time = None  # Reset buffering timer

                final_package_for_render = None
                can_start_playback = False # Changed false to False

                if is_in_conversation_burst:
                    if next_expected_sequence_id in resequence_buffer:
                        can_start_playback = True # Changed true to True
                else:
                    # Dynamic buffering logic with timer
                    has_expected_chunk = next_expected_sequence_id in resequence_buffer
                    
                    if has_expected_chunk:
                        # Check if we have enough chunks OR timeout has been reached
                        chunks_available = len([seq for seq in range(next_expected_sequence_id, next_expected_sequence_id + BUFFERING_THRESHOLD) if seq in resequence_buffer])
                        buffering_time_elapsed = (now - buffering_start_time) if buffering_start_time else 0
                        
                        # Start playback if:
                        # 1. We have enough chunks (normal buffering), OR
                        # 2. We've waited long enough (timeout), OR  
                        # 3. We have at least 1 chunk and it's been more than half timeout
                        if (chunks_available >= BUFFERING_THRESHOLD or 
                            buffering_time_elapsed >= BUFFERING_TIMEOUT_S or
                            (chunks_available >= 1 and buffering_time_elapsed >= BUFFERING_TIMEOUT_S * 0.5)):
                            
                            is_in_conversation_burst = True # Changed true to True
                            can_start_playback = True # Changed true to True
                            buffering_start_time = None  # Reset timer
                            
                            print(f"Main Loop: Starting playback - chunks={chunks_available}, elapsed={buffering_time_elapsed:.2f}s", file=sys.stderr) # Changed console.log to print
                
                if can_start_playback:
                    final_package_for_render = resequence_buffer.pop(next_expected_sequence_id)
                    next_expected_sequence_id += 1
                    last_playback_finish_time = 0.0
                
                if final_package_for_render:
                    playing_cid = final_package_for_render['uid']
                    frames_for_chunk = final_package_for_render['frames']
                    is_err = not frames_for_chunk or any(m in str(frames_for_chunk[0][1]) for m in ["EMPTY", "ERROR"])
                    
                    resized_frames_with_pts = []
                    if not is_err:
                        for d, p in frames_for_chunk:
                            if d.size > 0:
                                resized_frames_with_pts.append((cv2.resize(d, (FIXED_WINDOW_WIDTH, FIXED_WINDOW_HEIGHT)), p))
                    
                    if is_err or not resized_frames_with_pts:
                        first_frame, first_pts, remaining = np.zeros((FIXED_WINDOW_HEIGHT, FIXED_WINDOW_WIDTH, 3), dtype=np.uint8), 0.0, []
                        is_err = True # Changed true to True
                    else:
                        (first_frame, first_pts), *remaining = resized_frames_with_pts
                    
                    state["active_display_mode"] = "PLAYING_GENERATED"
                    state["expected_unique_chunk_id_for_frames"] = playing_cid
                    state["current_generated_segment_frames"] = remaining
                    frame_to_show = first_frame
                    state[f"is_error_{playing_cid}"] = is_err
                    
                    if not is_err:
                        state["audio_playback_start_time"] = now - first_pts
                        # Queue audio for WebRTC streaming with MT-style timing
                        timing_info = {
                            "start_time": state["audio_playback_start_time"], 
                            "first_frame_pts": first_pts,
                            "sequence_id": final_package_for_render["sequence_id"]
                        }
                        try:
                            audio_playback_queue.put_nowait((
                                final_package_for_render["pcm"], 
                                final_package_for_render["sr"], 
                                playing_cid,
                                timing_info
                            ))
                        except queue.Full:
                            print(f"Audio queue full, dropping audio for {playing_cid}", file=sys.stderr) # Changed console.log to print
                    else:
                        state["audio_playback_start_time"] = now
                    
                    if state["current_generated_segment_frames"]:
                        next_frame_time = state["audio_playback_start_time"] + state["current_generated_segment_frames"][0][1]
                else:
                    # Show idle frame or fallback frame
                    if idle_frames_list_g and now >= next_frame_time - 0.002: # Changed && to and
                        frame_to_show = idle_frames_list_g[state["idle_frame_idx"]]
                        state["idle_frame_idx"] = (state["idle_frame_idx"] + 1) % len(idle_frames_list_g)
                    elif not idle_frames_list_g and avatar_g and avatar_g.frame_list_cycle: # Changed && to and
                        # Fallback: use first avatar frame when no idle animation is available
                        if now >= next_frame_time - 0.002:
                            fallback_frame = avatar_g.frame_list_cycle[0]
                            frame_to_show = cv2.resize(fallback_frame, (FIXED_WINDOW_WIDTH, FIXED_WINDOW_HEIGHT))
                            print("Main Loop: Using fallback avatar frame (no idle animation)", file=sys.stderr) # Changed console.log to print

            elif state["active_display_mode"] == "PLAYING_GENERATED": # Changed else if to elif, string comparison
                playing_cid = state["expected_unique_chunk_id_for_frames"]
                is_err = state.get(f"is_error_{playing_cid}", False) # Changed false to False
                seg_finished = False # Changed false to False
                
                if is_err:
                    seg_finished = now - state.get("audio_playback_start_time", now) > 0.05
                else:
                    seg_finished = not state["current_generated_segment_frames"] # Changed ! to not
                
                if seg_finished:
                    del state[f"is_error_{playing_cid}"]
                    state["active_display_mode"] = "PLAYING_IDLE"
                    last_playback_finish_time = time.perf_counter()
                    
                elif not is_err and state["current_generated_segment_frames"]: # Changed else if to elif, && to and
                    next_f_data, next_f_pts = state["current_generated_segment_frames"][0]
                    frame_due_at = state["audio_playback_start_time"] + next_f_pts
                    if now >= frame_due_at - 0.002:
                        frame_to_show, _ = state["current_generated_segment_frames"].pop(0)
                    next_frame_time = frame_due_at
            else: # Added an else for completeness in case of unhandled modes (though unlikely here)
                pass # Or some default action, e.g., show a black frame

            # Update WebRTC frame and timing
            if frame_to_show is not None: # Changed != null to is not None
                with frame_lock:
                    current_frame_for_webrtc = frame_to_show.copy()
                state["last_displayed_frame_time"] = now
            
            sleep_time = next_frame_time - time.perf_counter()
            if sleep_time > 0.001:
                time.sleep(sleep_time)
            
    except (KeyboardInterrupt, SystemExit) as e: # Combined exceptions and corrected syntax
        print("\nShutdown signal received.", file=sys.stderr) # Changed console.log to print
    except Exception as e: # Catch all other exceptions
        print(f"Unexpected error in main loop: {e}", file=sys.stderr) # Changed console.log to print
        traceback.print_exc(file=sys.stderr)
    finally:
        print("--- Main loop ended. Initiating shutdown... ---", file=sys.stderr) # Changed console.log to print
        state["shutdown_event"].set()
        sequencer_shutdown_event.set()
        try:
            raw_text_input_queue.put_nowait(("", "__SHUTDOWN_TTS_SENTINEL__", "")) 
        except queue.Full as e: # Catch specific queue.Full exception
            print(f"Error queuing TTS shutdown: {e}", file=sys.stderr) # Changed console.log to print
        try:
            audio_segment_pending_queue.put_nowait(("", "__SHUTDOWN_FROM_TTS__", "", None, 0))
        except queue.Full as e: # Catch specific queue.Full exception
            print(f"Error queuing audio segment shutdown: {e}", file=sys.stderr) # Changed console.log to print
        try:
            tts_to_musetalk_queue.put_nowait({"audio_path": "__SHUTDOWN__"})
        except queue.Full as e: # Catch specific queue.Full exception
            print(f"Error queuing MuseTalk shutdown: {e}", file=sys.stderr) # Changed console.log to print
        try:
            completed_segment_queue.put_nowait({'sequence_id': -1})
        except queue.Full as e: # Catch specific queue.Full exception
            print(f"Error queuing completed segment shutdown: {e}", file=sys.stderr) # Changed console.log to print
        try:
            audio_playback_queue.put_nowait((None, None, None, None))  # Shutdown signal for audio broadcaster
        except queue.Full as e: # Catch specific queue.Full exception
            print(f"Error queuing audio playback shutdown: {e}", file=sys.stderr) # Changed console.log to print
        time.sleep(2)
        print("--- Cleanup complete. Exiting. ---", file=sys.stderr) # Changed console.log to print