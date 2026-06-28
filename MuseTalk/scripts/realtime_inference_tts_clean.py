#!/usr/bin/env python3
"""
MuseTalk TTS-based Realtime Inference (VAD-Free Version)
Clean implementation using OpenAI Conversational API + TTS for lip-sync generation
No VAD processing - pure text-to-speech pipeline
"""

import argparse
import base64
import copy
import cv2
import gc
import glob
import json
import librosa
import logging
import math
import numpy as np
import os
import pickle
import queue
import re
import requests
import soundfile as sf
import sys
import threading
import time
import torch
import torchaudio
import traceback
import uuid

# --- Add MuseTalk project root to Python path ---
script_dir = os.path.dirname(os.path.abspath(__file__))
musetalk_root_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
if musetalk_root_dir not in sys.path:
    print(f"Adding project root {musetalk_root_dir} to sys.path for 'musetalk' module discovery", file=sys.stderr)
    sys.path.insert(0, musetalk_root_dir)
# --- End MuseTalk Path Setup ---

from io import BytesIO

# --- Third-party Imports ---
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from omegaconf import OmegaConf
from transformers import WhisperModel

# --- MuseTalk Imports ---
from musetalk.utils.utils import datagen
from musetalk.utils.preprocessing import read_imgs
from musetalk.utils.blending import get_image_blending
from musetalk.utils.utils import load_all_model
from musetalk.utils.audio_processor import AudioProcessor

# --- Global Queues & Configuration ---
text_chunk_queue = queue.Queue(maxsize=50)  # Queue for text chunks to be converted to speech
tts_to_musetalk_queue = queue.Queue(maxsize=10)
completed_segment_queue = queue.Queue(maxsize=10)
audio_playback_queue = queue.Queue(maxsize=10)
frame_playback_queue = queue.Queue(maxsize=20) # Queue for video frames

# --- Shutdown & Control Events ---
render_worker_state = { "shutdown_event": threading.Event() }

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Player Control Events ---
player_is_busy_event = threading.Event()       # Signals if the player is currently playing a chunk
sequencer_reset_ack_event = threading.Event()  # Sequencer acknowledges it has halted

# --- GPU & Work Tracking ---
gpu_lock = threading.Lock()
active_jobs_lock = threading.Lock()
active_jobs = {} # {sequence_id: worker_id}
stop_accepting_new_jobs_event = threading.Event()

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

# --- Audio Output Directory ---
TTS_TEMP_AUDIO_DIR = "/tmp/musetalk_tts_audio"

# --- Fixed Window & Idle Animation ---
FIXED_WINDOW_WIDTH = 512
FIXED_WINDOW_HEIGHT = 512
idle_frames_list_g = []
idle_frame_idx_g = 0
IDLE_ANIMATION_FPS_g = 25.0

# --- Avatar Class ---
@torch.no_grad()
class Avatar:
    def __init__(self, avatar_id, video_path, args_ref):
        self.avatar_id = avatar_id
        self.args = args_ref
        self.base_path = os.path.join(musetalk_root_dir, f"results/{self.args.version}/avatars/{avatar_id}")
        self.full_imgs_path = os.path.join(self.base_path, "full_imgs")
        self.coords_path = os.path.join(self.base_path, "coords.pkl")
        self.latents_out_path = os.path.join(self.base_path, "latents.pt")
        self.mask_out_path = os.path.join(self.base_path, "mask")
        self.mask_coords_path = os.path.join(self.base_path, "mask_coords.pkl")
        self.input_latent_list_cycle, self.coord_list_cycle, self.frame_list_cycle, self.mask_list_cycle, self.mask_coords_list_cycle = [None] * 5
        self.cycle_len = 0
        self.init_avatar_materials()

    def init_avatar_materials(self):
        print(f"[AVATAR] --- Avatar '{self.avatar_id}' loading materials ---", file=sys.stderr)
        self.input_latent_list_cycle = torch.load(self.latents_out_path, map_location='cpu')
        with open(self.coords_path, 'rb') as f: self.coord_list_cycle = pickle.load(f)
        with open(self.mask_coords_path, 'rb') as f: self.mask_coords_list_cycle = pickle.load(f)
        self.cycle_len = len(self.coord_list_cycle)
        img_paths = sorted(glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]')), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        self.frame_list_cycle = read_imgs(img_paths)
        mask_paths = sorted(glob.glob(os.path.join(self.mask_out_path, "*.png")), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
        self.mask_list_cycle = read_imgs(mask_paths)
        if not (len(self.frame_list_cycle) == self.cycle_len == len(self.input_latent_list_cycle) == len(self.mask_coords_list_cycle) == len(mask_paths)):
            raise ValueError(f"Material list length mismatch for avatar {self.avatar_id}")
        print(f"[AVATAR] --- Successfully loaded materials for {self.avatar_id}. Cycle length: {self.cycle_len} ---", file=sys.stderr)

# --- TTS Processing Worker ---
def tts_processing_worker():
    global args_g, tts_to_musetalk_queue, text_chunk_queue
    print(f"[TTS] TTS Processing Worker created. Waiting for text input.", file=sys.stderr)
    print(f"[TTS] Config: voice={args_g.tts_voice}, model={args_g.tts_model}", file=sys.stderr)

    while not render_worker_state["shutdown_event"].is_set():
        try:
            # Wait for text chunks from the text processing queue
            text_chunk_data = text_chunk_queue.get(timeout=0.1)
            if text_chunk_data is None:
                break
            
            chunk_id = text_chunk_data.get('chunk_id', 0)
            text_chunk = text_chunk_data.get('text', '').strip()
            
            if not text_chunk:
                print(f"[TTS] Empty text chunk received (ID: {chunk_id})", file=sys.stderr)
                text_chunk_queue.task_done()
                continue
            
            print(f"[TTS] Processing text chunk {chunk_id}: '{text_chunk[:50]}...'", file=sys.stderr)
            
            # Call OpenAI TTS API
            try:
                headers = {
                    "Authorization": f"Bearer {args_g.openai_api_key}",
                    "Content-Type": "application/json"
                }
                
                payload = {
                    "model": args_g.tts_model,
                    "input": text_chunk,
                    "voice": args_g.tts_voice,
                    "response_format": "wav"
                }
                
                response = requests.post(
                    "https://api.openai.com/v1/audio/speech",
                    headers=headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code == 200:
                    # Save the audio to a temporary file
                    unique_id = f"tts_{chunk_id}_{uuid.uuid4().hex[:8]}"
                    filename = os.path.join(TTS_TEMP_AUDIO_DIR, f"{unique_id}.wav")
                    
                    with open(filename, 'wb') as f:
                        f.write(response.content)
                    
                    # Load audio to get PCM data
                    audio_data, sample_rate = sf.read(filename)
                    if len(audio_data.shape) > 1:  # Convert stereo to mono
                        audio_data = np.mean(audio_data, axis=1)
                    
                    # Resample to 16kHz if needed
                    if sample_rate != 16000:
                        audio_data = librosa.resample(audio_data, orig_sr=sample_rate, target_sr=16000)
                        sample_rate = 16000
                        # Re-save the resampled audio
                        sf.write(filename, audio_data, sample_rate)
                    
                    # Queue for sequencer processing
                    job_package = {
                        "uid": unique_id,
                        "audio_path": filename,
                        "pcm": audio_data,
                        "sr": sample_rate,
                        "chunk_id": chunk_id,
                        "audio_for_playback": audio_data,  # Include audio data for synchronized playback
                        "generation_time": time.time()
                    }
                    tts_to_musetalk_queue.put(job_package)
                    
                    # Don't queue audio immediately - let MuseTalk worker handle sync
                    print(f"[TTS] Generated audio for chunk {chunk_id}: {len(audio_data)/sample_rate:.2f}s", file=sys.stderr)
                    
                else:
                    print(f"[TTS] ERROR: TTS API failed for chunk {chunk_id}: {response.status_code} - {response.text}", file=sys.stderr)
                    
            except Exception as e:
                print(f"[TTS] ERROR: Exception during TTS generation for chunk {chunk_id}: {e}", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
            
            text_chunk_queue.task_done()
            
        except queue.Empty:
            continue
        except Exception as e:
            print(f"[TTS] ERROR: Unhandled error in TTS worker: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
    
    print("[TTS] TTS Processing Worker: Exiting", file=sys.stderr)

# --- Text Chunking Helper Function ---
def chunk_text(text, chunk_size_words=None, chunk_size_chars=None, overlap_words=0):
    """
    Chunk text into smaller pieces for TTS processing.
    
    Args:
        text: Input text to chunk
        chunk_size_words: Maximum words per chunk
        chunk_size_chars: Maximum characters per chunk
        overlap_words: Number of words to overlap between chunks
    
    Returns:
        List of text chunks
    """
    if not text.strip():
        return []
    
    # Split by sentences first to maintain natural breaks
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        # Check if adding this sentence would exceed limits
        potential_chunk = current_chunk + " " + sentence if current_chunk else sentence
        
        words_count = len(potential_chunk.split())
        chars_count = len(potential_chunk)
        
        # Check if we should start a new chunk
        should_split = False
        if chunk_size_words and words_count > chunk_size_words:
            should_split = True
        if chunk_size_chars and chars_count > chunk_size_chars:
            should_split = True
        
        if should_split and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
        else:
            current_chunk = potential_chunk
    
    # Add the last chunk if it exists
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    return chunks

# --- Sequencer Worker (Simplified for TTS) ---
def sequencer_worker():
    global tts_to_musetalk_queue, completed_segment_queue, audio_processor_g, avatar_g, args_g, weight_dtype
    global render_worker_state, stop_accepting_new_jobs_event, sequencer_reset_ack_event

    print("[SEQUENCER|INFO] Sequencer Worker: Started", file=sys.stderr)
    master_cycle_tracker_idx = -1
    job_sequence_number = 0
    
    while not render_worker_state["shutdown_event"].is_set():
        if stop_accepting_new_jobs_event.is_set():
            # --- HALTED STATE ---
            if job_sequence_number != 0:
                print(f"[SEQUENCER|HALT] Reset signal DETECTED. Halting. Resetting sequence number from {job_sequence_number} to 0.", file=sys.stderr)
                job_sequence_number = 0
                master_cycle_tracker_idx = -1
            
            if not sequencer_reset_ack_event.is_set():
                print("[SEQUENCER|HALT] Setting ACK event to signal reset is complete.", file=sys.stderr)
                sequencer_reset_ack_event.set()

            time.sleep(0.05)
            continue 
        
        # --- WORKING STATE ---
        if sequencer_reset_ack_event.is_set():
             print("[SEQUENCER|WORK] Reset signal CLEARED. Clearing ACK event and resuming work.", file=sys.stderr)
             sequencer_reset_ack_event.clear()

        try:
            job_package = tts_to_musetalk_queue.get(timeout=0.1)
            
            uid = job_package.get('uid', 'UNKNOWN_UID')
            audio_path = job_package.get('audio_path')
            pcm_data = job_package.get('pcm')
            sr = job_package.get('sr')
            
            if audio_path is None: 
                break

            frames_in_this_chunk, librosa_len = 0, 0
            
            try:
                list_of_feature_tensors, librosa_len_calc = audio_processor_g.get_audio_feature(audio_path, weight_dtype=weight_dtype)
                librosa_len = librosa_len_calc
                if list_of_feature_tensors and all(isinstance(t, torch.Tensor) for t in list_of_feature_tensors):
                    frames_in_this_chunk = math.floor((librosa_len / 16000) * int(args_g.fps))
            except Exception as e:
                print(f"[SEQUENCER|ERROR] Frame pre-calculation failed for {uid}: {e}", file=sys.stderr)
            
            segment_start_cycle_idx = (master_cycle_tracker_idx + 1) % avatar_g.cycle_len
            master_cycle_tracker_idx = (master_cycle_tracker_idx + frames_in_this_chunk) % avatar_g.cycle_len

            # Add sequencing info to job package
            job_package.update({ 
                "start_index": segment_start_cycle_idx, 
                "librosa_len": librosa_len,
                "sequence_id": job_sequence_number
            })
            
            # Pass the complete job package to MuseTalk worker (including audio data)
            completed_segment_queue.put(job_package)
            print(f"[SEQUENCER|WORK] Queued job. Sequence ID: {job_sequence_number}, UID: {uid}, Frames: {frames_in_this_chunk}", file=sys.stderr)
            job_sequence_number += 1
            tts_to_musetalk_queue.task_done()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"[SEQUENCER|ERROR] Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            
    print("[SEQUENCER|INFO] Sequencer Worker: Exiting", file=sys.stderr)

# --- MuseTalk Worker ---
def musetalk_worker(worker_id: int):
    global avatar_g, audio_processor_g, whisper_model_g, device, weight_dtype, pe, unet, timesteps, args_g, gpu_lock
    global completed_segment_queue, frame_playback_queue, render_worker_state, stop_accepting_new_jobs_event, active_jobs, active_jobs_lock
    
    worker_tag = f"[MUSETALK-{worker_id}]"
    print(f"{worker_tag} Worker started.", file=sys.stderr)
    
    while not render_worker_state["shutdown_event"].is_set():
        if stop_accepting_new_jobs_event.is_set():
            time.sleep(0.1)
            continue
            
        try:
            job_package = completed_segment_queue.get(timeout=1)
            uid = job_package.get('uid', 'UNKNOWN_UID')
            seq_id = job_package.get('sequence_id', -1)
            
            with active_jobs_lock:
                active_jobs[seq_id] = worker_id
            
            try:
                print(f"{worker_tag} PICKED UP job! UID: {uid}, SeqID: {seq_id}", file=sys.stderr)

                audio_path = job_package["audio_path"]
                librosa_len = job_package["librosa_len"]
                segment_start_cycle_idx = job_package["start_index"]
                
                list_of_feature_tensors, _ = audio_processor_g.get_audio_feature(audio_path, weight_dtype=weight_dtype)

                if not list_of_feature_tensors or not all(isinstance(t, torch.Tensor) for t in list_of_feature_tensors):
                    generated_frames_for_chunk = [np.array([], dtype=np.uint8)]
                else:
                    generated_frames_for_chunk = []
                    
                    if isinstance(avatar_g.input_latent_list_cycle, torch.Tensor):
                        rotated_latent_list = torch.cat((avatar_g.input_latent_list_cycle[segment_start_cycle_idx:], avatar_g.input_latent_list_cycle[:segment_start_cycle_idx]))
                    else:
                        rotated_latent_list = avatar_g.input_latent_list_cycle[segment_start_cycle_idx:] + avatar_g.input_latent_list_cycle[:segment_start_cycle_idx]
                    
                    whisper_chunks = audio_processor_g.get_whisper_chunk(list_of_feature_tensors, device, weight_dtype, whisper_model_g, librosa_len, fps=float(args_g.fps))
                    frames_expected = len(whisper_chunks)
                    
                    if frames_expected > 0:
                        datagen_for_frames = datagen(whisper_chunks, rotated_latent_list, args_g.batch_size)
                        print(f"{worker_tag} UID:{uid} -> Generating {frames_expected} frames...", file=sys.stderr)
                        
                        for i_batch, (whisper_batch, latent_batch) in enumerate(datagen_for_frames):
                            if render_worker_state["shutdown_event"].is_set(): break
                            
                            with gpu_lock:
                                audio_feat = pe(whisper_batch.to(device))
                                lat_b = latent_batch.to(device=device, dtype=unet.model.dtype)
                                pred_lat = unet.model(lat_b, timesteps, encoder_hidden_states=audio_feat).sample
                                recon_frames = vae.decode_latents(pred_lat.to(vae.vae.dtype))
                            
                            for frame_idx_in_batch, vae_out_tensor in enumerate(recon_frames):
                                curr_frame_idx_chunk = (i_batch * args_g.batch_size) + frame_idx_in_batch
                                if curr_frame_idx_chunk >= frames_expected: break
                                
                                eff_cycle_idx = (segment_start_cycle_idx + curr_frame_idx_chunk) % avatar_g.cycle_len
                                bbox = avatar_g.coord_list_cycle[eff_cycle_idx]
                                ori_frame = copy.deepcopy(avatar_g.frame_list_cycle[eff_cycle_idx])
                                lip_mask = avatar_g.mask_list_cycle[eff_cycle_idx]
                                mask_crop_box = avatar_g.mask_coords_list_cycle[eff_cycle_idx]
                                x1,y1,x2,y2 = map(int,bbox)
                                w,h = x2-x1, y2-y1
                                
                                resized_vae = cv2.resize(vae_out_tensor.astype(np.uint8), (w,h)) if w > 0 and h > 0 else None
                                output_frame = get_image_blending(ori_frame, resized_vae, bbox, lip_mask, mask_crop_box) if resized_vae is not None else ori_frame
                                generated_frames_for_chunk.append(output_frame.copy())
                
                if not generated_frames_for_chunk:
                    generated_frames_for_chunk.append(np.array([], dtype=np.uint8))

                # Create synchronized package for playback
                chunk_id = job_package.get('chunk_id', seq_id)
                audio_data = job_package.get('audio_for_playback')
                
                # Package both audio and video together for synchronized playback
                sync_package = {
                    'frames': generated_frames_for_chunk,
                    'audio_data': audio_data,
                    'sample_rate': job_package.get('sr', 16000),
                    'chunk_id': chunk_id,
                    'timing_info': {
                        "generation_time": job_package.get('generation_time', time.time()),
                        "chunk_duration": len(audio_data)/job_package.get('sr', 16000) if audio_data is not None else 0,
                        "processing_time": time.time()
                    }
                }
                
                frame_playback_queue.put(sync_package)
                player_is_busy_event.set()
                
                print(f"{worker_tag} COMPLETED job! UID: {uid}, SeqID: {seq_id}. Generated {len(generated_frames_for_chunk)} frames with audio.", file=sys.stderr)
                
                gc.collect()
                torch.cuda.empty_cache()

            finally:
                with active_jobs_lock:
                    active_jobs.pop(seq_id, None)
                completed_segment_queue.task_done()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"{worker_tag} Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

# --- Audio Broadcasting Worker ---
def audio_broadcaster():
    global audio_playback_queue, socketio
    
    while not render_worker_state["shutdown_event"].is_set():
        try:
            audio_package = audio_playback_queue.get(timeout=1)
            if audio_package is None: break
                
            audio_data, sample_rate, chunk_id, timing_info = audio_package
            if audio_data is None: break
            
            wav_buffer = BytesIO()
            sf.write(wav_buffer, audio_data.astype(np.float32), sample_rate, format='WAV')
            wav_buffer.seek(0)
            audio_b64 = base64.b64encode(wav_buffer.read()).decode('utf-8')
            
            emit_data = {'audio': audio_b64, 'sample_rate': sample_rate, 'chunk_id': chunk_id, **timing_info}
            socketio.emit('audio_chunk', emit_data)
            audio_playback_queue.task_done()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"[AUDIO-BROADCASTER|ERROR] Error broadcasting audio: {e}", file=sys.stderr)

# --- Frame Player Worker ---
def frame_player_worker():
    state = render_worker_state
    global idle_frame_idx_g

    # Use perf_counter for high-precision monotonic time
    last_idle_frame_time = time.perf_counter()
    idle_frame_interval = 1.0 / IDLE_ANIMATION_FPS_g
    generated_frame_interval = 1.0 / args_g.fps

    while not state["shutdown_event"].is_set():
        try:
            sync_package = frame_playback_queue.get(timeout=0.01)
            
            if sync_package is None: # Shutdown signal
                continue
            
            # Handle both old format (just frames) and new format (sync package)
            if isinstance(sync_package, dict) and 'frames' in sync_package:
                frames_to_play = sync_package['frames']
                audio_data = sync_package.get('audio_data')
                sample_rate = sync_package.get('sample_rate', 16000)
                chunk_id = sync_package.get('chunk_id', 'unknown')
                timing_info = sync_package.get('timing_info', {})
                
                # Send audio first for synchronized playback
                if audio_data is not None:
                    audio_playback_queue.put((audio_data, sample_rate, chunk_id, timing_info))
                    print(f"[SYNC-PLAYER] Starting synchronized playback for chunk {chunk_id}", file=sys.stderr)
            else:
                # Old format - just frames
                frames_to_play = sync_package
                print(f"[SYNC-PLAYER] Playing frames without audio sync", file=sys.stderr)
            
            playback_start_time = time.perf_counter()
            for i, frame in enumerate(frames_to_play):
                if state["shutdown_event"].is_set(): break
                
                try:
                    resized_frame = cv2.resize(frame, (FIXED_WINDOW_WIDTH, FIXED_WINDOW_HEIGHT))
                    _, buffer = cv2.imencode('.jpg', resized_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    frame_b64 = base64.b64encode(buffer).decode('utf-8')
                    socketio.emit('video_frame', {'frame': frame_b64})
                except Exception as e:
                    print(f"[PLAYER-WORKER|ERROR] Error broadcasting frame: {e}", file=sys.stderr)

                target_time = playback_start_time + (i + 1) * generated_frame_interval
                sleep_duration = target_time - time.perf_counter()
                if sleep_duration > 0:
                    time.sleep(sleep_duration)
            
            frame_playback_queue.task_done()
            player_is_busy_event.clear()
            print("[PLAYER-WORKER|IDLE] Finished chunk, player is now IDLE.", file=sys.stderr)
            
            # Reset the idle timer to the current time after a chunk finishes
            last_idle_frame_time = time.perf_counter()

        except queue.Empty:
            if not player_is_busy_event.is_set():
                now = time.perf_counter()
                if now - last_idle_frame_time >= idle_frame_interval:
                    last_idle_frame_time += idle_frame_interval
                    if idle_frames_list_g:
                        try:
                            idle_frame = idle_frames_list_g[idle_frame_idx_g]
                            idle_frame_idx_g = (idle_frame_idx_g + 1) % len(idle_frames_list_g)
                            _, buffer = cv2.imencode('.jpg', idle_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                            frame_b64 = base64.b64encode(buffer).decode('utf-8')
                            socketio.emit('video_frame', {'frame': frame_b64})
                        except Exception as e:
                             print(f"[PLAYER-WORKER|ERROR] Error broadcasting idle frame: {e}", file=sys.stderr)

# --- Flask Server and Client ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'musetalk_tts_secret_!123'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

MINIMAL_HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>MuseTalk TTS Realtime (VAD-Free)</title>
  <style>
    body { font-family: sans-serif; background: #222; color: #eee; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; margin: 0; }
    #videoFrame { width: 512px; height: 512px; border: 2px solid #555; background: #000; }
    #controls, #status-logs, #text-controls { margin: 20px; text-align: center; }
    button { padding: 10px 20px; margin: 5px; font-size: 16px; cursor: pointer; }
    input, select { padding: 8px; margin: 5px; font-size: 14px; }
    #status, #logs { width: 600px; max-height: 150px; background: #333; border: 1px solid #555; overflow-y: scroll; padding: 10px; margin-top: 10px; font-family: monospace; text-align: left; }
    #audio-fix-element { display: none; }
    .settings-group { background: #333; padding: 15px; margin: 10px; border-radius: 5px; }
    .settings-group h4 { margin-top: 0; }
    label { display: inline-block; width: 150px; text-align: right; margin-right: 10px; }
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.2/socket.io.min.js"></script>
</head>
<body>
  <h1>MuseTalk TTS Realtime (VAD-Free)</h1>
  <img id="videoFrame" alt="Avatar Stream" />
  <audio id="audio-fix-element" autoplay muted></audio>
  
  <div class="settings-group">
    <h4>Text Chunking Settings</h4>
    <label for="chunkSizeWords">Max Words per Chunk:</label>
    <input type="number" id="chunkSizeWords" value="25" min="5" max="100">
    <br>
    <label for="chunkSizeChars">Max Characters per Chunk:</label>
    <input type="number" id="chunkSizeChars" value="200" min="50" max="500">
    <br>
    <label for="overlapWords">Overlap Words:</label>
    <input type="number" id="overlapWords" value="2" min="0" max="10">
  </div>
  
  <div id="controls">
    <button id="startButton">Start Conversation</button>
    <button id="stopButton" disabled>Stop Conversation</button>
  </div>
  <div id="status-logs">
    <h3>Status</h3><div id="status">Idle</div>
    <h3>Logs</h3><div id="logs"></div>
  </div>
  <script>
    const socket = io();
    let pc, micStream, ephemeralKey, audioContext;
    const startButton = document.getElementById('startButton'), stopButton = document.getElementById('stopButton');
    const statusDiv = document.getElementById('status'), logsDiv = document.getElementById('logs');
    let fullTranscript = "";
    let isProcessingText = false;
    
    function log(message) {
      console.log(message);
      logsDiv.innerHTML += `<div>[${new Date().toLocaleTimeString()}] ${message}</div>`;
      logsDiv.scrollTop = logsDiv.scrollHeight;
    }
    
    function chunkText(text, maxWords, maxChars, overlapWords) {
      if (!text.trim()) return [];
      
      // Split by sentences first
      const sentences = text.split(/[.!?]+/).filter(s => s.trim());
      const chunks = [];
      let currentChunk = "";
      
      for (const sentence of sentences) {
        const trimmedSentence = sentence.trim();
        if (!trimmedSentence) continue;
        
        const potentialChunk = currentChunk ? currentChunk + " " + trimmedSentence : trimmedSentence;
        const wordCount = potentialChunk.split(/\\s+/).length;
        const charCount = potentialChunk.length;
        
        if ((maxWords && wordCount > maxWords) || (maxChars && charCount > maxChars)) {
          if (currentChunk) {
            chunks.push(currentChunk.trim());
            currentChunk = trimmedSentence;
          } else {
            chunks.push(trimmedSentence);
            currentChunk = "";
          }
        } else {
          currentChunk = potentialChunk;
        }
      }
      
      if (currentChunk.trim()) {
        chunks.push(currentChunk.trim());
      }
      
      return chunks;
    }
    
    function processFullTranscript() {
      if (!fullTranscript.trim() || isProcessingText) return;
      
      isProcessingText = true;
      log(`🎯 Processing complete transcript: "${fullTranscript.substring(0, 100)}..."`);
      
      const maxWords = parseInt(document.getElementById('chunkSizeWords').value);
      const maxChars = parseInt(document.getElementById('chunkSizeChars').value);
      const overlapWords = parseInt(document.getElementById('overlapWords').value);
      
      const chunks = chunkText(fullTranscript, maxWords, maxChars, overlapWords);
      log(`📝 Split into ${chunks.length} chunks`);
      
      // Send chunks to server for TTS processing
      chunks.forEach((chunk, index) => {
        log(`📤 Sending chunk ${index + 1}: "${chunk.substring(0, 50)}..."`);
        socket.emit('text_chunk', { chunk_id: index, text: chunk });
      });
      
      fullTranscript = "";
      isProcessingText = false;
    }
    
    async function startSession() {
      startButton.disabled = true; stopButton.disabled = false; statusDiv.textContent = 'Starting...';
      try {
        log('Fetching OpenAI session key...');
        const res = await fetch("/session");
        if (!res.ok) throw new Error('Failed to get session: ' + await res.text());
        const session = await res.json();
        ephemeralKey = session.client_secret.value;
        log('OpenAI session key acquired.');
        
        audioContext = new AudioContext();
        pc = new RTCPeerConnection();
        
        pc.ontrack = e => {
          log("Received remote audio track from OpenAI.");
          const audioEl = document.getElementById('audio-fix-element');
          audioEl.srcObject = e.streams[0];
          log("Playing OpenAI audio directly to user.");
        };
        
        log('Getting microphone access...');
        micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        micStream.getTracks().forEach(track => pc.addTrack(track, micStream));
        
        const dc = pc.createDataChannel("oai-events");
        dc.onmessage = (e) => {
          const data = JSON.parse(e.data);
          if (data.type === "response.audio_transcript.delta") { 
            statusDiv.textContent = "Assistant: " + data.delta;
            fullTranscript += data.delta;
          } 
          else if (data.type === "response.audio_transcript.done") { 
            log("Assistant transcript complete: " + data.transcript);
            fullTranscript = data.transcript; // Use final transcript
            // Process the complete transcript for TTS
            setTimeout(processFullTranscript, 500); // Small delay to ensure completion
          }
        };
        
        log('Creating WebRTC offer...');
        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);
        const sdpRes = await fetch("https://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview-2024-12-17", {
          method: "POST", body: offer.sdp, headers: { "Authorization": "Bearer " + ephemeralKey, "Content-Type": "application/sdp" },
        });
        const answerSdp = await sdpRes.text();
        await pc.setRemoteDescription({ type: "answer", sdp: answerSdp });
        statusDiv.textContent = 'Conversation started! Speak now.';
        log("✅ Realtime session with OpenAI started.");
      } catch (error) {
        log('❌ Error starting session: ' + error);
        stopSession();
      }
    }
    
    function stopSession() {
      if (pc) pc.close();
      if (micStream) micStream.getTracks().forEach(track => track.stop());
      if (audioContext) audioContext.close();
      startButton.disabled = false; stopButton.disabled = true;
      statusDiv.textContent = 'Idle';
      fullTranscript = "";
      isProcessingText = false;
      log('Session stopped and cleaned up.');
    }
    
    startButton.addEventListener('click', startSession);
    stopButton.addEventListener('click', stopSession);
    window.addEventListener('beforeunload', stopSession);
    socket.on('connect', () => log('Connected to backend server.'));
    socket.on('disconnect', () => log('Disconnected from backend server.'));
    socket.on('video_frame', data => { if (data.frame) document.getElementById('videoFrame').src = 'data:image/jpeg;base64,' + data.frame; });
    
    let playerAudioContext;
    socket.on('audio_chunk', data => {
      try {
        if (!playerAudioContext || playerAudioContext.state === 'closed') {
          playerAudioContext = new (window.AudioContext || window.webkitAudioContext)();
        }
        const binaryString = atob(data.audio);
        const bytes = new Uint8Array(binaryString.length);
        for (let i = 0; i < binaryString.length; i++) bytes[i] = binaryString.charCodeAt(i);
        playerAudioContext.decodeAudioData(bytes.buffer, (buffer) => {
          const source = playerAudioContext.createBufferSource();
          source.buffer = buffer;
          source.connect(playerAudioContext.destination);
          source.start(0);
          log(`🔊 Playing TTS audio chunk ${data.chunk_id}`);
        });
      } catch (e) { log('Error playing audio chunk: ' + e); }
    });
  </script>
</body>
</html>
'''

@app.route("/")
def index():
    return render_template_string(MINIMAL_HTML_TEMPLATE)
    
@app.route("/session", methods=["GET"])
def get_openai_session():
    openai_api_key = args_g.openai_api_key
    if not openai_api_key or "YOUR_OPENAI_API_KEY" in openai_api_key:
        return jsonify({"error": "OpenAI API Key not configured on the server."}), 500
    headers = {"Authorization": f"Bearer {openai_api_key}"}
    payload = {"model": "gpt-4o-realtime-preview-2024-12-17", "voice": "alloy"}
    try:
        response = requests.post("https://api.openai.com/v1/realtime/sessions", headers=headers, json=payload, timeout=15)
        response.raise_for_status()
        return jsonify(response.json())
    except requests.exceptions.RequestException as e:
        return jsonify({"error": "Failed to communicate with OpenAI API", "details": str(e)}), 502

@socketio.on('text_chunk')
def handle_text_chunk(data):
    """Handle incoming text chunks from client for TTS processing."""
    chunk_id = data.get('chunk_id', 0)
    text = data.get('text', '').strip()
    
    if not text:
        logger.warning(f"Empty text chunk received (ID: {chunk_id})")
        return
    
    logger.info(f"📝 Received text chunk {chunk_id}: '{text[:50]}{'...' if len(text) > 50 else ''}'")
    
    try:
        # Add to text chunk queue for TTS processing
        text_chunk_queue.put({
            'chunk_id': chunk_id,
            'text': text,
            'timestamp': time.time()
        }, timeout=1.0)
        logger.info(f"✅ Text chunk {chunk_id} queued for TTS processing")
    except queue.Full:
        logger.error(f"❌ Text chunk queue full, dropping chunk {chunk_id}")

@socketio.on('connect')
def handle_connect():
    print(f"[SOCKET] Client connected: {request.sid}", file=sys.stderr)

@socketio.on('disconnect')
def handle_disconnect():
    print(f"[SOCKET] Client disconnected: {request.sid}", file=sys.stderr)

# --- Main Application Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--avatar_id", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--idle-animation-path", type=str, default=None, help="Path to the idle animation video file.")
    parser.add_argument("--version", type=str, default="v15")
    parser.add_argument("--config", type=str, default="configs/inference/realtime.yaml")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper")
    parser.add_argument("--http-port", type=int, default=8080, help="Port for Flask/SocketIO server")
    parser.add_argument("--openai-api-key", type=str, default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--tts_voice", type=str, default="alloy", help="OpenAI TTS voice to use (alloy, echo, fable, onyx, nova, shimmer)")
    parser.add_argument("--tts_model", type=str, default="tts-1", help="OpenAI TTS model to use (tts-1, tts-1-hd)")
    
    args_g = parser.parse_args()
    IDLE_ANIMATION_FPS_g = args_g.fps # Sync idle FPS with generated FPS
    
    # Initial Setup and Model Loading
    os.makedirs(TTS_TEMP_AUDIO_DIR, exist_ok=True)
    if not args_g.openai_api_key:
        print("\nERROR: OpenAI API Key is missing. Please provide it via --openai-api-key or OPENAI_API_KEY env var.\n", file=sys.stderr)
        sys.exit(1)

    print("[SETUP] --- Initializing Models ---", file=sys.stderr)
    device = torch.device(f"cuda:{args_g.gpu_id}" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if "cuda" in device.type else torch.float32
    
    unet_path = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "unet.pth")
    unet_cfg = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "musetalk.json")
    vae, unet, pe = load_all_model(unet_path, "sd-vae", unet_cfg, device)
    timesteps = torch.tensor([0], device=device)
    
    pe = pe.to(device, dtype=weight_dtype).eval()
    unet.model = unet.model.to(device, dtype=weight_dtype).eval()
    vae.vae = vae.vae.to(device, dtype=weight_dtype).eval() if hasattr(vae,'vae') else vae.to(device, dtype=weight_dtype).eval()
    
    whisper_dir_abs = os.path.join(musetalk_root_dir, args_g.whisper_dir)
    audio_processor_g = AudioProcessor(whisper_dir_abs)
    whisper_model_g = WhisperModel.from_pretrained(whisper_dir_abs).to(device, dtype=weight_dtype).eval()
    
    cfg = OmegaConf.load(os.path.join(musetalk_root_dir, args_g.config))
    avatar_g = Avatar(args_g.avatar_id, cfg[args_g.avatar_id]["video_path"], args_g)

    # Load idle animation
    if args_g.idle_animation_path and os.path.exists(args_g.idle_animation_path):
        cap = cv2.VideoCapture(args_g.idle_animation_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            idle_frames_list_g.append(cv2.resize(frame, (FIXED_WINDOW_WIDTH, FIXED_WINDOW_HEIGHT)))
        cap.release()
        print(f"[SETUP] Loaded {len(idle_frames_list_g)} idle frames from video. Idle FPS set to {IDLE_ANIMATION_FPS_g}.", file=sys.stderr)
    else:
        fallback_frame = avatar_g.frame_list_cycle[0]
        resized_fallback = cv2.resize(fallback_frame, (FIXED_WINDOW_WIDTH, FIXED_WINDOW_HEIGHT))
        idle_frames_list_g.append(resized_fallback)
        print("[SETUP] No idle animation provided. Using first avatar frame as static idle image.", file=sys.stderr)

    # --- Start Worker Threads ---
    print("[SETUP] --- Starting Worker Threads ---", file=sys.stderr)
    
    # Start TTS processing worker
    print("[SETUP] Starting TTS processing worker...", file=sys.stderr)
    threading.Thread(target=tts_processing_worker, daemon=True).start()
    
    # Start simplified sequencer
    threading.Thread(target=sequencer_worker, daemon=True).start()
    
    # Start MuseTalk workers
    for i in range(3):
        threading.Thread(target=musetalk_worker, args=(i+1,), daemon=True).start()
    
    # Start audio broadcaster
    threading.Thread(target=audio_broadcaster, daemon=True).start()
    
    # Start frame player
    threading.Thread(target=frame_player_worker, daemon=True).start()
    
    # Start Flask server
    threading.Thread(
        target=lambda: socketio.run(app, host='0.0.0.0', port=args_g.http_port, debug=False, allow_unsafe_werkzeug=True),
        daemon=True
    ).start()

    print(f"[SETUP] --- Flask/SocketIO server ready at http://0.0.0.0:{args_g.http_port} ---", file=sys.stderr)

    # Simple main loop - just keep the main thread alive
    try:
        while not render_worker_state["shutdown_event"].is_set():
            time.sleep(1)
    except (KeyboardInterrupt, SystemExit):
        print("\n[SYSTEM] Shutdown signal received.", file=sys.stderr)
    finally:
        print("[SYSTEM] --- Main loop ended. Initiating shutdown... ---", file=sys.stderr)
        render_worker_state["shutdown_event"].set()
        
        # Clean up audio files
        for f in glob.glob(os.path.join(TTS_TEMP_AUDIO_DIR, "*.wav")):
            try: 
                os.remove(f)
            except OSError as e: 
                pass
        
        print("[SYSTEM] Cleanup complete. Exiting.", file=sys.stderr)
