import sys
import os

# --- Add MuseTalk project root to Python path ---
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
import pickle
import glob
import gc
import uuid
import json
import asyncio
import base64
from io import BytesIO
from collections import deque
import math

# --- Third-party Imports ---
import torch
import torchaudio
import numpy as np
import requests
import soundfile as sf
import cv2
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
raw_audio_in_queue = queue.Queue(maxsize=200)
audio_segment_pending_queue = queue.Queue(maxsize=100)
tts_to_musetalk_queue = queue.Queue(maxsize=10)
completed_segment_queue = queue.Queue(maxsize=10)
audio_playback_queue = queue.Queue(maxsize=10)
frame_playback_queue = queue.Queue(maxsize=20) # Queue for video frames

# --- Shutdown & Control Events ---
render_worker_state = { "shutdown_event": threading.Event() }
vad_active_event = threading.Event()
# *** THE KEY FIX, PART 1: New events for robust control ***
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

# --- Global VAD Model ---
vad_model_g: any = None
VADIterator_g: any = None
VAD_TEMP_AUDIO_DIR = "/tmp/musetalk_vad_audio"

# --- Fixed Window & Idle Animation ---
FIXED_WINDOW_WIDTH = 512
FIXED_WINDOW_HEIGHT = 512 # Adjusted for square output, common for avatars
idle_frames_list_g = []
idle_frame_idx_g = 0
IDLE_ANIMATION_FPS_g = 25.0 # Set idle FPS to match generated FPS

# --- WebRTC Frame Broadcasting ---
current_frame_for_webrtc = None
frame_lock = threading.Lock()


# --- Avatar Class (Unchanged) ---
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

# --- VAD Processing Worker with Audio Accumulation ---
def vad_processing_worker():
    global vad_model_g, VADIterator_g, args_g, audio_segment_pending_queue
    print(f"[VAD] VAD Processing Worker created. Waiting for activation.", file=sys.stderr)
    print(f"[VAD] Config: threshold={args_g.vad_threshold}, silence_ms={args_g.vad_min_silence_duration_ms}, pad_ms={args_g.vad_speech_pad_ms}", file=sys.stderr)
    print(f"[VAD] Accumulation: timeout={args_g.audio_accumulation_timeout}s, max_segments={args_g.max_accumulated_segments}", file=sys.stderr)

    TARGET_SAMPLE_RATE = 16000
    VAD_CHUNK_SIZE = 512
    
    # Audio accumulation settings
    ACCUMULATION_TIMEOUT = args_g.audio_accumulation_timeout  # Use configurable timeout
    MAX_ACCUMULATED_SEGMENTS = args_g.max_accumulated_segments  # Use configurable max segments

    try:
        while not render_worker_state["shutdown_event"].is_set():
            vad_active_event.wait()
            if render_worker_state["shutdown_event"].is_set(): break

            print(f"[VAD] === VAD ACTIVATED ===", file=sys.stderr)
            vad_iterator = VADIterator_g(
                vad_model_g,
                threshold=args_g.vad_threshold,
                min_silence_duration_ms=args_g.vad_min_silence_duration_ms,
                speech_pad_ms=args_g.vad_speech_pad_ms
            )
            audio_buffer = torch.tensor([])
            is_speaking = False
            speech_buffer = []
            history_buffer = deque(maxlen=int((args_g.vad_speech_pad_ms / 1000) * TARGET_SAMPLE_RATE / VAD_CHUNK_SIZE) + 1)
            
            # Audio accumulation variables
            accumulated_segments = []
            last_segment_time = time.time()
            accumulation_active = False

            while vad_active_event.is_set():
                try:
                    raw_audio_bytes = raw_audio_in_queue.get(timeout=0.1)
                    audio_chunk_np = np.frombuffer(raw_audio_bytes, dtype=np.float32).copy()
                    audio_buffer = torch.cat([audio_buffer, torch.from_numpy(audio_chunk_np)])
                    raw_audio_in_queue.task_done()
                except queue.Empty:
                    pass

                while len(audio_buffer) >= VAD_CHUNK_SIZE:
                    chunk_to_process = audio_buffer[:VAD_CHUNK_SIZE]
                    audio_buffer = audio_buffer[VAD_CHUNK_SIZE:]
                    
                    history_buffer.append(chunk_to_process)
                    speech_dict = vad_iterator(chunk_to_process, return_seconds=False)

                    if speech_dict and 'start' in speech_dict and not is_speaking:
                        print(f"[VAD] --- SPEECH START ---", file=sys.stderr)
                        is_speaking = True
                        speech_buffer.extend(list(history_buffer))

                    if is_speaking:
                        if not (speech_dict and 'start' in speech_dict):
                            speech_buffer.append(chunk_to_process)

                    if speech_dict and 'end' in speech_dict and is_speaking:
                        print(f"[VAD] --- SPEECH END ---", file=sys.stderr)
                        is_speaking = False
                        
                        if speech_buffer:
                            utterance_tensor = torch.cat(speech_buffer)
                            duration_s = len(utterance_tensor) / TARGET_SAMPLE_RATE
                            
                            if duration_s > 0.2:
                                # Add to accumulation buffer instead of immediately processing
                                accumulated_segments.append(utterance_tensor)
                                last_segment_time = time.time()
                                accumulation_active = True
                                print(f"[VAD] Accumulated segment {len(accumulated_segments)} ({duration_s:.2f}s)", file=sys.stderr)
                            else:
                                print(f"[VAD] Ignoring very short utterance ({duration_s:.2f}s).", file=sys.stderr)

                        speech_buffer.clear()
                        history_buffer.clear()
                        vad_iterator.reset_states()
                
                # Check if we should flush accumulated segments
                if accumulation_active and accumulated_segments:
                    time_since_last = time.time() - last_segment_time
                    should_flush = (
                        time_since_last > ACCUMULATION_TIMEOUT or 
                        len(accumulated_segments) >= MAX_ACCUMULATED_SEGMENTS
                    )
                    
                    if should_flush:
                        # Concatenate all accumulated segments
                        full_utterance = torch.cat(accumulated_segments)
                        total_duration_s = len(full_utterance) / TARGET_SAMPLE_RATE
                        
                        unique_id = f"vad_acc_{uuid.uuid4().hex[:8]}"
                        filename = os.path.join(VAD_TEMP_AUDIO_DIR, f"{unique_id}.wav")
                        torchaudio.save(filename, full_utterance.unsqueeze(0), TARGET_SAMPLE_RATE, encoding="PCM_S", bits_per_sample=16)
                        utterance_numpy = full_utterance.numpy()
                        
                        # Queue the accumulated audio
                        audio_segment_pending_queue.put(("webrtc_session", unique_id, filename, utterance_numpy, TARGET_SAMPLE_RATE))
                        
                        flush_reason = f"timeout ({time_since_last:.1f}s)" if time_since_last > ACCUMULATION_TIMEOUT else f"max segments ({len(accumulated_segments)})"
                        print(f"[VAD] Flushed accumulated audio: {total_duration_s:.2f}s total, {len(accumulated_segments)} segments, reason: {flush_reason}", file=sys.stderr)
                        
                        # Reset accumulation
                        accumulated_segments.clear()
                        accumulation_active = False

            # Flush any remaining accumulated segments on deactivation
            if accumulated_segments:
                print("[VAD] Flushing remaining accumulated segments on deactivation...", file=sys.stderr)
                full_utterance = torch.cat(accumulated_segments)
                total_duration_s = len(full_utterance) / TARGET_SAMPLE_RATE
                
                if total_duration_s > 0.2:
                    unique_id = f"vad_final_{uuid.uuid4().hex[:8]}"
                    filename = os.path.join(VAD_TEMP_AUDIO_DIR, f"{unique_id}.wav")
                    torchaudio.save(filename, full_utterance.unsqueeze(0), TARGET_SAMPLE_RATE, encoding="PCM_S", bits_per_sample=16)
                    utterance_numpy = full_utterance.numpy()
                    audio_segment_pending_queue.put(("webrtc_session", unique_id, filename, utterance_numpy, TARGET_SAMPLE_RATE))
                    print(f"[VAD] Final flush: {total_duration_s:.2f}s from {len(accumulated_segments)} segments.", file=sys.stderr)
                
                accumulated_segments.clear()

            # Also flush any remaining single speech buffer
            if speech_buffer:
                print("[VAD] Flushing remaining single speech buffer on deactivation...", file=sys.stderr)
                utterance_tensor = torch.cat(speech_buffer)
                duration_s = len(utterance_tensor) / TARGET_SAMPLE_RATE
                
                if duration_s > 0.2:
                    unique_id = f"vad_single_{uuid.uuid4().hex[:8]}"
                    filename = os.path.join(VAD_TEMP_AUDIO_DIR, f"{unique_id}.wav")
                    torchaudio.save(filename, utterance_tensor.unsqueeze(0), TARGET_SAMPLE_RATE, encoding="PCM_S", bits_per_sample=16)
                    utterance_numpy = utterance_tensor.numpy()
                    audio_segment_pending_queue.put(("webrtc_session", unique_id, filename, utterance_numpy, TARGET_SAMPLE_RATE))
                    print(f"[VAD] Single buffer flush: {duration_s:.2f}s segment.", file=sys.stderr)
                
                speech_buffer.clear()
                history_buffer.clear()

            print(f"[VAD] === VAD DEACTIVATED ===", file=sys.stderr)
            while not raw_audio_in_queue.empty():
                try:
                    raw_audio_in_queue.get_nowait()
                except queue.Empty:
                    break

    except Exception as e:
        print(f"[VAD] ERROR: VAD Worker failed: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)

# --- [MODIFIED AND INSTRUMENTED] Sequencer Worker ---
def sequencer_worker():
    global audio_segment_pending_queue, tts_to_musetalk_queue, audio_processor_g, avatar_g, args_g, weight_dtype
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
                sequencer_reset_ack_event.set() # *** THE KEY FIX, PART 2a: Acknowledge halt ***

            time.sleep(0.05) # Stay in halted state, polling
            continue 
        
        # --- WORKING STATE ---
        if sequencer_reset_ack_event.is_set():
             print("[SEQUENCER|WORK] Reset signal CLEARED. Clearing ACK event and resuming work.", file=sys.stderr)
             sequencer_reset_ack_event.clear()

        try:
            _sid, unique_chunk_id, audio_path, pcm_data, sr = audio_segment_pending_queue.get(timeout=0.1)
            
            if audio_path is None: break

            frames_in_this_chunk, librosa_len = 0, 0
            
            try:
                list_of_feature_tensors, librosa_len_calc = audio_processor_g.get_audio_feature(audio_path, weight_dtype=weight_dtype)
                librosa_len = librosa_len_calc
                if list_of_feature_tensors and all(isinstance(t, torch.Tensor) for t in list_of_feature_tensors):
                    frames_in_this_chunk = math.floor((librosa_len / 16000) * int(args_g.fps))
            except Exception as e:
                print(f"[SEQUENCER|ERROR] Frame pre-calculation failed for {unique_chunk_id}: {e}", file=sys.stderr)
            
            segment_start_cycle_idx = (master_cycle_tracker_idx + 1) % avatar_g.cycle_len
            master_cycle_tracker_idx = (master_cycle_tracker_idx + frames_in_this_chunk) % avatar_g.cycle_len

            job_package = { 
                "uid": unique_chunk_id, "audio_path": audio_path, "pcm": pcm_data, "sr": sr, 
                "start_index": segment_start_cycle_idx, "librosa_len": librosa_len,
                "sequence_id": job_sequence_number
            }
            tts_to_musetalk_queue.put(job_package)
            print(f"[SEQUENCER|WORK] Queued job. Sequence ID: {job_sequence_number}, UID: {unique_chunk_id}, Frames: {frames_in_this_chunk}", file=sys.stderr)
            job_sequence_number += 1
            audio_segment_pending_queue.task_done()

        except queue.Empty:
            continue
        except Exception as e:
            print(f"[SEQUENCER|ERROR] Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            
    print("[SEQUENCER|INFO] Sequencer Worker: Exiting", file=sys.stderr)

# --- [MODIFIED AND INSTRUMENTED] MuseTalk Worker ---
def musetalk_worker(worker_id: int):
    global avatar_g, audio_processor_g, whisper_model_g, device, weight_dtype, pe, unet, timesteps, args_g, gpu_lock
    global tts_to_musetalk_queue, completed_segment_queue, render_worker_state, stop_accepting_new_jobs_event, active_jobs, active_jobs_lock
    
    worker_tag = f"[MUSETALK-{worker_id}]"
    print(f"{worker_tag} Worker started.", file=sys.stderr)
    
    while not render_worker_state["shutdown_event"].is_set():
        if stop_accepting_new_jobs_event.is_set():
            time.sleep(0.1)
            continue
            
        try:
            job_package = tts_to_musetalk_queue.get(timeout=1)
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
                    generated_frames_for_chunk = [(np.array([], dtype=np.uint8), "0.0_EMPTY")]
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

                job_package["frames"] = generated_frames_for_chunk
                completed_segment_queue.put(job_package)
                tts_to_musetalk_queue.task_done()
                print(f"{worker_tag} COMPLETED job! UID: {uid}, SeqID: {seq_id}. Generated {len(generated_frames_for_chunk)} frames.", file=sys.stderr)
                
                gc.collect()
                torch.cuda.empty_cache()

            finally:
                with active_jobs_lock:
                    active_jobs.pop(seq_id, None)

        except queue.Empty:
            continue
        except Exception as e:
            print(f"{worker_tag} Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

# --- Broadcasting Workers (Unchanged from original) ---
def webrtc_audio_broadcaster():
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
            pass

# --- [FINAL CORRECTED VERSION] frame_player_worker ---
def frame_player_worker():
    state = render_worker_state
    global idle_frame_idx_g

    # Use perf_counter for high-precision monotonic time
    last_idle_frame_time = time.perf_counter()
    idle_frame_interval = 1.0 / IDLE_ANIMATION_FPS_g
    generated_frame_interval = 1.0 / args_g.fps

    while not state["shutdown_event"].is_set():
        try:
            frames_to_play = frame_playback_queue.get(timeout=0.01)
            
            if frames_to_play is None: # Shutdown signal
                continue
            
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
            
            # *** THE FIX: Reset the idle timer to the current time after a chunk finishes. ***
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

# --- Flask Server and Client (Unchanged) ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'musetalk_vad_secret_!123'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')
MINIMAL_HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>MuseTalk VAD Realtime Test</title>
  <style>
    body { font-family: sans-serif; background: #222; color: #eee; display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 100vh; margin: 0; }
    #videoFrame { width: 512px; height: 512px; border: 2px solid #555; background: #000; }
    #controls, #status-logs { margin: 20px; text-align: center; }
    button { padding: 10px 20px; margin: 5px; font-size: 16px; cursor: pointer; }
    #status, #logs { width: 600px; max-height: 150px; background: #333; border: 1px solid #555; overflow-y: scroll; padding: 10px; margin-top: 10px; font-family: monospace; text-align: left; }
    #audio-fix-element { display: none; }
  </style>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.7.2/socket.io.min.js"></script>
</head>
<body>
  <h1>MuseTalk VAD Realtime Test</h1>
  <img id="videoFrame" alt="Avatar Stream" />
  <audio id="audio-fix-element" autoplay muted></audio>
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
    let pc, micStream, ephemeralKey, audioContext, workletNode;
    const startButton = document.getElementById('startButton'), stopButton = document.getElementById('stopButton');
    const statusDiv = document.getElementById('status'), logsDiv = document.getElementById('logs');
    let analyserNode, debugAnimationId;
    function calculateRMS(audioData) {
        let sumOfSquares = 0;
        for (let i = 0; i < audioData.length; i++) { sumOfSquares += audioData[i] * audioData[i]; }
        return Math.sqrt(sumOfSquares / audioData.length);
    }
    function startAudioLevelDebugger() {
        if (!analyserNode) return;
        const bufferLength = analyserNode.frequencyBinCount;
        const dataArray = new Float32Array(bufferLength);
        function debugLoop() {
            analyserNode.getFloatTimeDomainData(dataArray);
            const rms = calculateRMS(dataArray);
            const peak = Math.max(...dataArray.map(Math.abs));
            const rmsBar = '#'.repeat(Math.min(50, Math.ceil(rms * 500)));
            console.log(`[Audio DEBUG] RMS: ${rms.toFixed(5)} | Peak: ${peak.toFixed(5)} | ${rmsBar}`);
            debugAnimationId = requestAnimationFrame(debugLoop);
        }
        debugLoop();
    }
    function stopAudioLevelDebugger() {
        if (debugAnimationId) {
            cancelAnimationFrame(debugAnimationId);
            debugAnimationId = null;
            analyserNode = null;
        }
    }
    function log(message) {
      console.log(message);
      logsDiv.innerHTML += `<div>[${new Date().toLocaleTimeString()}] ${message}</div>`;
      logsDiv.scrollTop = logsDiv.scrollHeight;
    }
    async function setupVadForwarding() {
      log('Setting up audio forwarding pipeline...');
      try {
        audioContext = new AudioContext({ sampleRate: 16000 });
        const workletCode = `
          class VadProcessor extends AudioWorkletProcessor {
            constructor() {
              super();
              this.inResponse = false;
              this.silenceCounter = 0;
              this.SILENCE_THRESHOLD_CHUNKS = 30; 
              this.VOICE_THRESHOLD = 0.003; 
            }
            isSilent(audioData) {
              for (let i = 0; i < audioData.length; i++) {
                if (Math.abs(audioData[i]) > this.VOICE_THRESHOLD) return false;
              }
              return true;
            }
            process(inputs) {
              const inputChannel = inputs[0]?.[0];
              if (!inputChannel) return true;
              const isSilent = this.isSilent(inputChannel);
              if (!this.inResponse && !isSilent) {
                this.inResponse = true;
                this.silenceCounter = 0;
                this.port.postMessage({ type: 'response_start' });
              }
              if (this.inResponse) {
                if (isSilent) {
                  this.silenceCounter++;
                  if (this.silenceCounter >= this.SILENCE_THRESHOLD_CHUNKS) {
                    this.inResponse = false;
                    this.port.postMessage({ type: 'response_end' });
                    return true;
                  }
                } else { this.silenceCounter = 0; }
                const audioDataCopy = new Float32Array(inputChannel);
                this.port.postMessage({ type: 'audio_data', buffer: audioDataCopy.buffer }, [audioDataCopy.buffer]);
              }
              return true;
            }
          }
          registerProcessor('vad-processor', VadProcessor);
        `;
        const workletBlob = new Blob([workletCode], { type: 'application/javascript' });
        const workletUrl = URL.createObjectURL(workletBlob);
        await audioContext.audioWorklet.addModule(workletUrl);
        workletNode = new AudioWorkletNode(audioContext, 'vad-processor');
        workletNode.port.onmessage = (event) => {
          if (!socket.connected) return;
          const msg = event.data;
          if (msg.type === 'response_start') {
            log('🎵 Client detected AI response START. Activating server VAD.');
            socket.emit('response_start');
          } else if (msg.type === 'response_end') {
            log('🔇 Client detected AI response END. Deactivating server VAD.');
            socket.emit('response_end');
          } else if (msg.type === 'audio_data') {
            socket.emit('audio_in', msg.buffer);
          }
        };
        log('✅ Audio forwarding pipeline is ready.');
      } catch (error) {
        log('❌ Failed to set up AudioWorklet: ' + error);
        throw error;
      }
    }
    async function startSession() {
      startButton.disabled = true; stopButton.disabled = false; statusDiv.textContent = 'Starting...';
      try {
        await setupVadForwarding();
        log('Fetching OpenAI session key...');
        const res = await fetch("/session");
        if (!res.ok) throw new Error('Failed to get session: ' + await res.text());
        const session = await res.json();
        ephemeralKey = session.client_secret.value;
        log('OpenAI session key acquired.');
        pc = new RTCPeerConnection();
        pc.ontrack = e => {
          log("Received remote audio track from OpenAI.");
          const openAiAudioSource = audioContext.createMediaStreamSource(e.streams[0]);
          const audioEl = document.getElementById('audio-fix-element');
          audioEl.srcObject = e.streams[0];
          log("Attached stream to hidden audio element to activate data flow.");
          analyserNode = audioContext.createAnalyser();
          analyserNode.fftSize = 256; 
          openAiAudioSource.connect(analyserNode);
          analyserNode.connect(workletNode);
          log("Connected OpenAI audio to Analyser and VAD forwarding pipeline.");
          startAudioLevelDebugger();
        };
        log('Getting microphone access...');
        micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        micStream.getTracks().forEach(track => pc.addTrack(track, micStream));
        const dc = pc.createDataChannel("oai-events");
        dc.onmessage = (e) => {
            const data = JSON.parse(e.data);
            if (data.type === "response.audio_transcript.delta") { statusDiv.textContent = "Assistant: " + data.delta; } 
            else if (data.type === "response.audio_transcript.done") { log("Assistant (final): " + data.transcript); }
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
      stopAudioLevelDebugger();
      if (pc) pc.close();
      if (micStream) micStream.getTracks().forEach(track => track.stop());
      if (audioContext) audioContext.close();
      if (socket.connected) socket.emit('response_end');
      startButton.disabled = false; stopButton.disabled = true;
      statusDiv.textContent = 'Idle';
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

@socketio.on('connect')
def handle_connect():
    print(f"[SOCKET] Client connected: {request.sid}", file=sys.stderr)

@socketio.on('disconnect')
def handle_disconnect():
    print(f"[SOCKET] Client disconnected: {request.sid}", file=sys.stderr)
    vad_active_event.clear()

@socketio.on('response_start')
def handle_response_start():
    print("[CONTROL] Client signaled OpenAI response START. Activating VAD worker.", file=sys.stderr)
    vad_active_event.set()

@socketio.on('response_end')
def handle_response_end():
    print("[CONTROL] Client signaled OpenAI response END. Deactivating VAD worker and triggering stream reset.", file=sys.stderr)
    vad_active_event.clear()

@socketio.on('audio_in')
def handle_audio_in(data):
    if vad_active_event.is_set() and isinstance(data, bytes):
        try:
            raw_audio_in_queue.put_nowait(data)
        except queue.Full:
            pass # Silently drop if the queue is full to avoid blocking the network thread

# --- Main Application Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # (Argument parsing remains the same...)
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
    parser.add_argument("--vad_threshold", type=float, default=0.5, help="VAD speech detection threshold")
    parser.add_argument("--vad_min_silence_duration_ms", type=int, default=75, help="Min silence duration to trigger speech end")
    parser.add_argument("--vad_speech_pad_ms", type=int, default=75, help="Padding before and after detected speech")
    parser.add_argument("--audio_accumulation_timeout", type=float, default=1.5, help="Timeout in seconds to wait for more audio segments before processing")
    parser.add_argument("--max_accumulated_segments", type=int, default=3, help="Maximum number of audio segments to accumulate before processing")
    
    args_g = parser.parse_args()
    IDLE_ANIMATION_FPS_g = args_g.fps # Sync idle FPS with generated FPS
    
    # (Initial Setup and Model Loading remains the same...)
    os.makedirs(VAD_TEMP_AUDIO_DIR, exist_ok=True)
    if not args_g.openai_api_key:
        print("\nERROR: OpenAI API Key is missing. Please provide it via --openai-api-key or OPENAI_API_KEY env var.\n", file=sys.stderr)
        sys.exit(1)

    print("[SETUP] --- Initializing Models ---", file=sys.stderr)
    vad_model_g, vad_utils_tuple = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', force_reload=False)
    (get_speech_timestamps, _, read_audio, VADIterator_g, _) = vad_utils_tuple
    device = torch.device(f"cuda:{args_g.gpu_id}" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if "cuda" in device.type else torch.float32
    unet_path = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "unet.pth")
    unet_cfg = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "musetalk.json")
    vae, unet, pe = load_all_model(unet_path, "sd-vae", unet_cfg, device)
    timesteps = torch.tensor([0], device=device)
    pe=pe.to(device,dtype=weight_dtype).eval()
    unet.model=unet.model.to(device,dtype=weight_dtype).eval()
    vae.vae=vae.vae.to(device,dtype=weight_dtype).eval() if hasattr(vae,'vae') else vae.to(device,dtype=weight_dtype).eval()
    whisper_dir_abs = os.path.join(musetalk_root_dir, args_g.whisper_dir)
    audio_processor_g = AudioProcessor(whisper_dir_abs)
    whisper_model_g = WhisperModel.from_pretrained(whisper_dir_abs).to(device,dtype=weight_dtype).eval()
    cfg = OmegaConf.load(os.path.join(musetalk_root_dir, args_g.config))
    avatar_g = Avatar(args_g.avatar_id, cfg[args_g.avatar_id]["video_path"], args_g)

    if args_g.idle_animation_path and os.path.exists(args_g.idle_animation_path):
        cap = cv2.VideoCapture(args_g.idle_animation_path)
        # IDLE_ANIMATION_FPS_g is set from args_g.fps now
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
    threading.Thread(target=vad_processing_worker, daemon=True).start()
    threading.Thread(target=sequencer_worker, daemon=True).start()
    for i in range(3): # Start 3 MuseTalk workers
        threading.Thread(target=musetalk_worker, args=(i+1,), daemon=True).start()
    
    threading.Thread(target=webrtc_audio_broadcaster, daemon=True).start()
    threading.Thread(target=frame_player_worker, daemon=True).start() # <-- Our new, stable player
    
    threading.Thread(
        target=lambda: socketio.run(app, host='0.0.0.0', port=args_g.http_port, debug=False, allow_unsafe_werkzeug=True),
        daemon=True
    ).start()

    print(f"[SETUP] --- Flask/SocketIO server ready at http://0.0.0.0:{args_g.http_port} ---", file=sys.stderr)

    # =========================================================================
    # >>> [FINAL-CORRECTED] RENDER LOOP WITH EVENT-BASED PACING <<<
    # =========================================================================
    state = render_worker_state
    resequence_buffer = {}
    next_expected_sequence_id = 0
    current_render_mode = 'IDLE' 
    playback_buffer = []
    buffered_duration_s = 0.0
    MIN_BUFFER_S = 0.5 # Lowered for faster startup, as the pipeline is more stable
    MIN_BUFFER_CHUNKS = 2 # Wait for at least 2 chunks before starting playback
    
    try:
        while not state["shutdown_event"].is_set():
            # Pull completed jobs into the resequencing buffer
            try:
                completed_package = completed_segment_queue.get_nowait()
                seq_id = completed_package.get('sequence_id', -1)
                if seq_id != -1:
                    print(f"[RENDER|RESEQUENCE] Received completed chunk for sequence ID {seq_id}", file=sys.stderr)
                    resequence_buffer[seq_id] = completed_package
                completed_segment_queue.task_done()
            except queue.Empty:
                pass
    
            # --- State Machine Logic ---
            if current_render_mode == 'IDLE':
                if next_expected_sequence_id in resequence_buffer:
                    print(f"[RENDER|IDLE->BUFFERING] First chunk ({next_expected_sequence_id}) detected. Switching state.", file=sys.stderr)
                    current_render_mode = 'BUFFERING'
                else:
                    time.sleep(0.01) # Main loop just waits, player handles idle frames.
    
            elif current_render_mode == 'BUFFERING':
                if next_expected_sequence_id in resequence_buffer:
                    package_to_buffer = resequence_buffer.pop(next_expected_sequence_id)
                    playback_buffer.append(package_to_buffer)
                    pcm_duration = len(package_to_buffer['pcm']) / package_to_buffer['sr']
                    buffered_duration_s += pcm_duration
                    print(f"[RENDER|BUFFERING] Buffered chunk {next_expected_sequence_id}. Total buffered: {len(playback_buffer)} chunks, {buffered_duration_s:.2f}s", file=sys.stderr)
                    next_expected_sequence_id += 1

                buffer_has_min_chunks = len(playback_buffer) >= MIN_BUFFER_CHUNKS
                buffer_is_full = buffered_duration_s >= MIN_BUFFER_S
                with active_jobs_lock:
                    are_workers_busy = len(active_jobs) > 0
                stream_has_ended_early = not are_workers_busy and not resequence_buffer and not vad_active_event.is_set()
                
                if playback_buffer and (buffer_has_min_chunks or buffer_is_full or stream_has_ended_early):
                    if buffer_has_min_chunks:
                        transition_reason = f"Min chunks reached ({len(playback_buffer)} >= {MIN_BUFFER_CHUNKS})"
                    elif buffer_is_full:
                        transition_reason = "Buffer full"
                    else:
                        transition_reason = "Stream ended early"
                    print(f"[RENDER|BUFFERING->PLAYING] {transition_reason}. Switching state.", file=sys.stderr)
                    current_render_mode = 'PLAYING_GENERATED'
                else:
                    time.sleep(0.02)
    
            elif current_render_mode == 'PLAYING_GENERATED':
                # *** THE KEY FIX, PART 4: Event-based pacing logic ***
                if not player_is_busy_event.is_set():
                    # Refill from resequence buffer if needed
                    if not playback_buffer and next_expected_sequence_id in resequence_buffer:
                        package_to_buffer = resequence_buffer.pop(next_expected_sequence_id)
                        playback_buffer.append(package_to_buffer)
                        next_expected_sequence_id += 1
    
                    if playback_buffer:
                        package_to_play = playback_buffer.pop(0)
                        seq_id = package_to_play['sequence_id']
                        print(f"[RENDER|PLAYING] Player is free. Dispatching seq {seq_id}.", file=sys.stderr)
                        
                        player_is_busy_event.set() # Mark player as busy BEFORE giving it work
                        
                        frames_for_chunk = package_to_play['frames']
                        valid_frames = [d for d in frames_for_chunk if d.size > 0]
                        
                        if valid_frames:
                            timing_info = { "start_time": time.time(), "sequence_id": seq_id }
                            audio_playback_queue.put((package_to_play['pcm'], package_to_play['sr'], package_to_play['uid'], timing_info))
                            frame_playback_queue.put(valid_frames)
                        else:
                            player_is_busy_event.clear() # No frames to play, so player is free again
                            print(f"[RENDER|PLAYING] WARNING: Seq {seq_id} had no valid frames. Skipping.", file=sys.stderr)

                    else:
                        with active_jobs_lock:
                            are_workers_busy = len(active_jobs) > 0
                        # If VAD is off, workers are idle, and no more chunks are waiting, the stream is over.
                        if not are_workers_busy and not resequence_buffer and not vad_active_event.is_set():
                            print(f"[RENDER|PLAYING->RESET] Work complete and VAD is off. Switching to reset state.", file=sys.stderr)
                            current_render_mode = 'SHUTTING_DOWN_STREAM'
                        else:
                            time.sleep(0.01) # Waiting for more chunks to arrive
                else:
                    time.sleep(0.01) # Player is busy, so we wait. The buffer keeps the stream smooth.


            elif current_render_mode == 'SHUTTING_DOWN_STREAM':
                print(f"[RENDER|RESET] === STREAM RESET SEQUENCE INITIATED ===", file=sys.stderr)
                print(f"[RENDER|RESET] 1. Setting HALT signal for sequencer.", file=sys.stderr)
                stop_accepting_new_jobs_event.set()

                # *** THE KEY FIX, PART 2b: Wait for explicit acknowledgement ***
                print("[RENDER|RESET] 2. Waiting for sequencer to acknowledge reset...", file=sys.stderr)
                ack_received = sequencer_reset_ack_event.wait(timeout=2.0)
                if ack_received:
                    print("[RENDER|RESET] 2a. Sequencer ACK received.", file=sys.stderr)
                else:
                    print("[RENDER|RESET] 2a. WARNING: Timed out waiting for sequencer ACK!", file=sys.stderr)

                print("[RENDER|RESET] 3. Waiting for active jobs to complete...", file=sys.stderr)
                while True:
                    with active_jobs_lock:
                        if not active_jobs:
                            print("[RENDER|RESET] 3a. All active jobs have completed.", file=sys.stderr)
                            break
                        else:
                            print(f"[RENDER|RESET]    - Waiting for jobs: {list(active_jobs.keys())}", file=sys.stderr)
                    time.sleep(0.2)
                
                print("[RENDER|RESET] 4. Purging all work queues.", file=sys.stderr)
                for q_name, q in [("audio_pending", audio_segment_pending_queue), ("tts_to_musetalk", tts_to_musetalk_queue), ("completed_segments", completed_segment_queue), ("frame_playback", frame_playback_queue), ("audio_playback", audio_playback_queue)]:
                    count = 0
                    while not q.empty():
                        try: 
                            q.get_nowait()
                            count += 1
                        except queue.Empty: break
                    if count > 0:
                        print(f"[RENDER|RESET]    - Purged {count} items from '{q_name}' queue.", file=sys.stderr)

                print("[RENDER|RESET] 5. Resetting render loop state variables.", file=sys.stderr)
                resequence_buffer.clear()
                playback_buffer.clear()
                buffered_duration_s = 0.0
                print(f"[RENDER|RESET]    - next_expected_sequence_id reset from {next_expected_sequence_id} to 0.", file=sys.stderr)
                next_expected_sequence_id = 0
                
                print("[RENDER|RESET] 6. Clearing HALT signal. Resuming normal operation.", file=sys.stderr)
                stop_accepting_new_jobs_event.clear()
                
                print("[RENDER|RESET->IDLE] === RESET COMPLETE ===. Switching to IDLE state.", file=sys.stderr)
                current_render_mode = 'IDLE'

    except (KeyboardInterrupt, SystemExit):
        print("\n[SYSTEM] Shutdown signal received.", file=sys.stderr)
    finally:
        # (Shutdown logic remains the same)
        print("[SYSTEM] --- Main loop ended. Initiating shutdown... ---", file=sys.stderr)
        state["shutdown_event"].set()
        vad_active_event.set()
        stop_accepting_new_jobs_event.set()
        
        # Send a shutdown signal to all worker queues
        for q in [raw_audio_in_queue, audio_segment_pending_queue, tts_to_musetalk_queue, completed_segment_queue, audio_playback_queue, frame_playback_queue]:
            try: q.put_nowait(None) 
            except queue.Full: pass
        
        for f in glob.glob(os.path.join(VAD_TEMP_AUDIO_DIR, "*.wav")):
            try: os.remove(f)
            except OSError as e: print(f"[SYSTEM] Error deleting temp file {f}: {e}", file=sys.stderr)
        
        print("[SYSTEM] Cleanup complete. Exiting.", file=sys.stderr)