# /path/to/your/project/realtime_inference_local.py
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
import math
import gc
import tempfile
import subprocess
import uuid

import soundfile as sf
import cv2
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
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
# raw_text_input_queue is now for Flask -> TTS Worker
raw_text_input_queue = queue.Queue(maxsize=50)
# audio_segment_pending_queue is for TTS Worker -> Sequencer
audio_segment_pending_queue = queue.Queue(maxsize=50)

# tts_input_control_queue is GONE. Sequencer gets audio info directly.

completed_chunk_ids_queue = queue.Queue(maxsize=10)  # Render Worker -> Sequencer

tts_to_musetalk_queue = queue.Queue(maxsize=5)       # Sequencer -> MuseTalk Worker
tts_to_render_queue = queue.Queue(maxsize=5)         # Sequencer -> Render Worker (Audio for Playback)
frame_queue = queue.Queue(maxsize=100)               # MuseTalk Worker -> Render Worker (Video Frames)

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

FIXED_WINDOW_WIDTH = 800
FIXED_WINDOW_HEIGHT = 1024

idle_frames_list_g = []
IDLE_ANIMATION_FPS_g = 25.0
IDLE_GRACE_PERIOD_S_g = 0.5 # <<< REDUCED GRACE PERIOD
IDLE_CROSSFADE_FRAMES_g = 2

render_worker_state = {
    "shutdown_event": threading.Event(),
    "current_audio_play_thread": None,
    "expected_unique_chunk_id_for_frames": None,
    "audio_playback_start_time": None,
    "pending_frames_buffer": [],
    "is_idle_animation_active": True,
    "idle_frame_idx": 0,
    "last_idle_frame_time": 0.0,
    "idle_frame_duration": 1.0 / IDLE_ANIMATION_FPS_g,
    "potential_idle_start_time": None,
    "active_display_mode": "PLAYING_IDLE",
    "next_generated_segment_package": None,
    "last_displayed_frame_time": 0.0,
    "current_generated_segment_frames": [],
    "is_ready_for_next_segment": True, # New flag for render worker
}

FFPLAY_TEMP_AUDIO_DIR = "/tmp/musetalk_ffplay_audio"
os.makedirs(FFPLAY_TEMP_AUDIO_DIR, exist_ok=True)


# --- Avatar Class ---
@torch.no_grad()
class Avatar:
    def __init__(self, avatar_id, video_path, bbox_shift, batch_size, args_ref):
        self.avatar_id = avatar_id
        self.args = args_ref
        if self.args.version == "v15":
            self.base_path_rel = f"results/{self.args.version}/avatars/{avatar_id}"
        else:
            self.base_path_rel = f"results/avatars/{avatar_id}"
        self.base_path = os.path.join(musetalk_root_dir, self.base_path_rel)
        self.avatar_path = self.base_path
        self.full_imgs_path = os.path.join(self.avatar_path, "full_imgs")
        self.coords_path = os.path.join(self.avatar_path, "coords.pkl")
        self.latents_out_path = os.path.join(self.avatar_path, "latents.pt")
        self.mask_out_path = os.path.join(self.avatar_path, "mask")
        self.mask_coords_path = os.path.join(self.avatar_path, "mask_coords.pkl")
        self.face_oval_imgs_path = os.path.join(self.avatar_path, "face_oval") # Not used, but path defined

        self.batch_size = batch_size
        self.input_latent_list_cycle = None
        self.coord_list_cycle = None
        self.frame_list_cycle = None
        self.mask_list_cycle = None
        self.mask_coords_list_cycle = None
        
        self.current_cycle_tracker_idx = -1
        self.cycle_len = 0
        self.init_avatar_materials()

    def init_avatar_materials(self):
        print(f"--- Avatar '{self.avatar_id}' loading materials from {self.avatar_path} ---", file=sys.stderr)
        required_paths = {
            "avatar_path": self.avatar_path, "latents_out_path": self.latents_out_path,
            "coords_path": self.coords_path, "mask_coords_path": self.mask_coords_path,
            "full_imgs_path": self.full_imgs_path, "mask_out_path": self.mask_out_path,
        }
        if not os.path.exists(self.face_oval_imgs_path):
             print(f"Warning: Face oval mask directory not found at {self.face_oval_imgs_path}, but it's okay as we are not using them.", file=sys.stderr)

        for name, path in required_paths.items():
            if not os.path.exists(path):
                print(f"FATAL: Avatar '{self.avatar_id}' missing {name} at {path}.", file=sys.stderr)
                sys.exit(1)
        try:
            self.input_latent_list_cycle = torch.load(self.latents_out_path, map_location='cpu')
            with open(self.coords_path, 'rb') as f:
                self.coord_list_cycle = pickle.load(f)
            with open(self.mask_coords_path, 'rb') as f:
                self.mask_coords_list_cycle = pickle.load(f)
            self.cycle_len = len(self.coord_list_cycle)
            if self.cycle_len == 0:
                raise ValueError(f"Empty coord cycle list for '{self.avatar_id}'.")
            img_paths = sorted(glob.glob(os.path.join(self.full_imgs_path, '*.[jpJP][pnPN]*[gG]')), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
            if not img_paths:
                raise FileNotFoundError(f"No images in {self.full_imgs_path}")
            self.frame_list_cycle = read_imgs(img_paths)
            mask_paths = sorted(glob.glob(os.path.join(self.mask_out_path, "*.png")), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
            if not mask_paths or len(mask_paths) != self.cycle_len:
                raise FileNotFoundError(f"Lip masks mismatch. Expected {self.cycle_len}, found {len(mask_paths)} in {self.mask_out_path}")
            self.mask_list_cycle = read_imgs(mask_paths)
            if not (len(self.frame_list_cycle) == self.cycle_len and len(self.input_latent_list_cycle) == self.cycle_len and len(self.mask_coords_list_cycle) == self.cycle_len):
                raise ValueError("Material list length mismatch.")
            print(f"--- Successfully loaded materials for {self.avatar_id}. Cycle length: {self.cycle_len} ---", file=sys.stderr)
        except Exception as e:
            print(f"FATAL loading avatar materials for {self.avatar_id}: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            sys.exit(1)

# --- TTS Worker (Reads from raw_text_input_queue, Puts to audio_segment_pending_queue) ---
def tts_worker(tts_pipe_path, tts_output_dir_abs_arg):
    global raw_text_input_queue, audio_segment_pending_queue, render_worker_state

    print(f"TTS Worker (monitoring dir: {tts_output_dir_abs_arg}): Started", file=sys.stderr)
    os.makedirs(tts_output_dir_abs_arg, exist_ok=True)

    while not render_worker_state["shutdown_event"].is_set():
        current_unique_chunk_id_for_log = "Initial_TTS_Log_ID"
        try:
            original_sid, text_content, unique_chunk_id = raw_text_input_queue.get(timeout=1)
            current_unique_chunk_id_for_log = unique_chunk_id

            if text_content == "__SHUTDOWN_TTS_SENTINEL__":
                print(f"TTS Worker ({current_unique_chunk_id_for_log}): Received __SHUTDOWN_TTS_SENTINEL__. Exiting.", file=sys.stderr)
                # Signal downstream (Sequencer needs to know if TTS is shutting down unexpectedly)
                audio_segment_pending_queue.put((None, "__SHUTDOWN_FROM_TTS__", None, None, 0))
                raw_text_input_queue.task_done()
                break

            if "_END_SESSION" in unique_chunk_id:
                print(f"TTS Worker ({current_unique_chunk_id_for_log}): Processing END_SESSION marker for OrigSID {original_sid}. Forwarding empty audio segment.", file=sys.stderr)
                audio_segment_pending_queue.put((original_sid, unique_chunk_id, f"__EMPTY_FOR_END_SESSION_{unique_chunk_id}__", np.array([], dtype=np.float32), 0))
                raw_text_input_queue.task_done()
                continue

            print(f"TTS Worker (ChunkID: {unique_chunk_id}, OrigSID: {original_sid}): Received text: '{text_content[:30]}...'", file=sys.stderr)
            existing_wav_files = set(glob.glob(os.path.join(tts_output_dir_abs_arg, "*.wav")))

            with open(tts_pipe_path, 'w', encoding='utf-8') as tts_out_f:
                tts_out_f.write(text_content.strip() + "\n") # F5-TTS expects newline
                tts_out_f.flush()
            print(f"TTS Worker (ChunkID: {unique_chunk_id}): Sent text to F5-TTS via {tts_pipe_path}.", file=sys.stderr)

            poll_start_time = time.monotonic()
            new_audio_file_path = None
            TTS_PROCESSING_TIMEOUT_S = 100

            while not render_worker_state["shutdown_event"].is_set():
                if time.monotonic() - poll_start_time > TTS_PROCESSING_TIMEOUT_S:
                    print(f"TTS Worker (ChunkID: {unique_chunk_id}): Timeout waiting for F5-TTS output.", file=sys.stderr)
                    break
                current_wav_files = glob.glob(os.path.join(tts_output_dir_abs_arg, "*.wav"))
                potential_new_files = sorted(
                    [f for f in current_wav_files if f not in existing_wav_files],
                    key=os.path.getctime, reverse=True)
                if potential_new_files:
                    new_audio_file_path = potential_new_files[0]
                    print(f"TTS Worker (ChunkID: {unique_chunk_id}): Detected new F5-TTS output: {new_audio_file_path}", file=sys.stderr)
                    break
                time.sleep(0.1)

            if render_worker_state["shutdown_event"].is_set():
                break

            if not new_audio_file_path:
                print(f"TTS Worker (ChunkID: {unique_chunk_id}): F5-TTS failed to produce audio. Sending empty audio segment.", file=sys.stderr)
                audio_segment_pending_queue.put((original_sid, unique_chunk_id, f"__TTS_FAILED_{unique_chunk_id}__", np.array([], dtype=np.float32), 0))
                raw_text_input_queue.task_done()
                continue

            try:
                time.sleep(0.2) # Allow file to fully write
                pcm_data, sr = sf.read(new_audio_file_path, dtype="float32")
                audio_segment_pending_queue.put((original_sid, unique_chunk_id, new_audio_file_path, pcm_data, sr))
                print(f"TTS Worker (ChunkID: {unique_chunk_id}): Queued audio data from {new_audio_file_path} to audio_segment_pending_queue.", file=sys.stderr)
            except Exception as e_read:
                print(f"TTS Worker (ChunkID: {unique_chunk_id}): Failed to read {new_audio_file_path}: {e_read}. Sending empty audio segment.", file=sys.stderr)
                audio_segment_pending_queue.put((original_sid, unique_chunk_id, f"__TTS_READ_ERROR_{unique_chunk_id}__", np.array([], dtype=np.float32), 0))
            
            raw_text_input_queue.task_done()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"TTS Worker (ChunkID: {current_unique_chunk_id_for_log}): Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            if 'unique_chunk_id' in locals() and unique_chunk_id:
                audio_segment_pending_queue.put((original_sid if 'original_sid' in locals() else "unknown_sid", unique_chunk_id, f"__TTS_UNHANDLED_ERROR_{unique_chunk_id}__", np.array([], dtype=np.float32), 0))
            if 'unique_chunk_id' in locals(): raw_text_input_queue.task_done()
    print("TTS Worker: Exiting", file=sys.stderr)


# --- Sequencer Worker (Reads from audio_segment_pending_queue, Puts to tts_to_musetalk & tts_to_render) ---
def sequencer_worker():
    global audio_segment_pending_queue, tts_to_musetalk_queue, tts_to_render_queue, completed_chunk_ids_queue
    global sequencer_shutdown_event, render_worker_state

    print("Sequencer Worker: Started (Audio Segment Mode)", file=sys.stderr)
    active_processing_chunk_id = None 

    while not sequencer_shutdown_event.is_set() and not render_worker_state["shutdown_event"].is_set():
        try:
            if active_processing_chunk_id is not None:
                try:
                    completed_id = completed_chunk_ids_queue.get_nowait()
                    if completed_id == active_processing_chunk_id:
                        print(f"Sequencer Worker: Confirmed completion of chunk_id: {active_processing_chunk_id}", file=sys.stderr)
                        active_processing_chunk_id = None 
                    elif completed_id == "__SHUTDOWN_RENDERER__":
                        print("Sequencer Worker: Received shutdown signal from renderer. Exiting.", file=sys.stderr)
                        sequencer_shutdown_event.set()
                        render_worker_state["shutdown_event"].set()
                        try:
                            tts_to_musetalk_queue.put_nowait(("sequencer_shutdown", None, 0, "__SHUTDOWN__"))
                        except queue.Full:
                            pass
                        break
                    else:
                        print(f"Sequencer Worker: WARNING - Unexpected completed_id: {completed_id} (expected {active_processing_chunk_id}). Re-queuing.", file=sys.stderr)
                        completed_chunk_ids_queue.put(completed_id)
                    completed_chunk_ids_queue.task_done()
                except queue.Empty:
                    pass 

            if active_processing_chunk_id is None: 
                # Check render_worker_state["is_ready_for_next_segment"]
                # Default to False if not set, to be conservative. Render worker must explicitly set it to True.
                if render_worker_state.get("is_ready_for_next_segment", False): 
                    if not audio_segment_pending_queue.empty():
                        original_sid, unique_chunk_id, audio_path, pcm_data, sr = audio_segment_pending_queue.get()

                        if unique_chunk_id == "__SHUTDOWN_FROM_TTS__":
                            print("Sequencer Worker: Received __SHUTDOWN_FROM_TTS__. Relaying and exiting.", file=sys.stderr)
                            sequencer_shutdown_event.set()
                            render_worker_state["shutdown_event"].set()
                            try:
                                tts_to_musetalk_queue.put_nowait((unique_chunk_id, None, 0, "__SHUTDOWN__"))
                            except queue.Full:
                                pass
                            try:
                                tts_to_render_queue.put_nowait((unique_chunk_id, None, 0, "__SHUTDOWN__"))
                            except queue.Full:
                                pass
                            audio_segment_pending_queue.task_done()
                            break
                        
                        print(f"Sequencer Worker: Dispatching audio_chunk_id: {unique_chunk_id} (OrigSID: {original_sid}, Path: {audio_path})", file=sys.stderr)
                        # print(f"DEBUG_SEQUENCER: Render worker is_ready_for_next_segment = {render_worker_state.get('is_ready_for_next_segment')}", file=sys.stderr)
                        
                        tts_to_musetalk_queue.put((unique_chunk_id, pcm_data, sr, audio_path))
                        tts_to_render_queue.put((unique_chunk_id, pcm_data, sr, audio_path))
                        # print(f"DEBUG_SEQUENCER: Put {unique_chunk_id} to tts_to_render_queue. Queue size approx: {tts_to_render_queue.qsize()}", file=sys.stderr)
                        
                        active_processing_chunk_id = unique_chunk_id
                        # CRITICAL CHANGE: Sequencer NO LONGER sets render_worker_state["is_ready_for_next_segment"] = False
                        audio_segment_pending_queue.task_done()
                    else: 
                        time.sleep(0.05) 
                else: 
                    time.sleep(0.1) 
            else: 
                time.sleep(0.1)

        except queue.Empty: 
            time.sleep(0.05)
            continue
        except Exception as e:
            print(f"Sequencer Worker: Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            active_processing_chunk_id = None 
            time.sleep(1)

    print("Sequencer Worker: Exiting", file=sys.stderr)

# --- MuseTalk Worker ---
def musetalk_worker():
    global avatar_g, audio_processor_g, whisper_model_g, device, weight_dtype, pe, unet, timesteps, args_g
    global tts_to_musetalk_queue, frame_queue, render_worker_state
    print("MuseTalk Worker: Started", file=sys.stderr)
    
    while avatar_g is None and not render_worker_state["shutdown_event"].is_set(): time.sleep(0.1)
    if render_worker_state["shutdown_event"].is_set() or (avatar_g and avatar_g.cycle_len == 0):
        print("MuseTalk Worker: Shutdown or avatar issue. Exiting.", file=sys.stderr)
        return

    os.makedirs("/tmp/musetalk_intermediate_audio", exist_ok=True) # Should be created by TTS now
    temp_audio_files_to_clean = [] # Keep track of files created by this worker if any

    while not render_worker_state["shutdown_event"].is_set():
        current_unique_chunk_id_for_log = "Initial_MuseTalk_Log_ID"
        audio_path_for_processing = None # Path received from Sequencer
        try:
            # Sequencer now sends (unique_chunk_id, pcm_data, sr, audio_path)
            # MuseTalk's AudioProcessor is designed to take a file path.
            unique_chunk_id, _pcm_buffer, _sr, audio_path_for_processing = tts_to_musetalk_queue.get(timeout=1)
            current_unique_chunk_id_for_log = unique_chunk_id

            if audio_path_for_processing == "__SHUTDOWN__":
                print(f"MuseTalk Worker ({current_unique_chunk_id_for_log}): Received __SHUTDOWN__. Relaying and exiting.", file=sys.stderr)
                frame_queue.put((unique_chunk_id, None, "__SHUTDOWN__"))
                tts_to_musetalk_queue.task_done()
                break

            is_special_marker = any(marker in audio_path_for_processing for marker in [
                "__EMPTY_FOR_END_SESSION_", "__TTS_FAILED_", 
                "__TTS_READ_ERROR_", "__TTS_UNHANDLED_ERROR_"
            ]) or (_pcm_buffer is not None and _pcm_buffer.size == 0 and _sr == 0)


            if is_special_marker:
                print(f"MuseTalk Worker (ChunkID: {unique_chunk_id}): Received empty/error marker path '{audio_path_for_processing}'. Forwarding empty frame.", file=sys.stderr)
                frame_queue.put((unique_chunk_id, np.array([], dtype=np.uint8), "0.0_EMPTY"))
                tts_to_musetalk_queue.task_done()
                continue

            print(f"MuseTalk Worker (ChunkID: {unique_chunk_id}): Processing audio from path: {audio_path_for_processing}", file=sys.stderr)
            
            # AudioProcessor.get_audio_feature takes a path
            whisper_features, librosa_audio_length = audio_processor_g.get_audio_feature(audio_path_for_processing, weight_dtype=weight_dtype)

            if librosa_audio_length is None or librosa_audio_length == 0:
                print(f"MuseTalk Worker (ChunkID: {unique_chunk_id}): Audio feature extraction failed for {audio_path_for_processing}. Sending empty frame.", file=sys.stderr)
                frame_queue.put((unique_chunk_id, np.array([], dtype=np.uint8), "0.0_EMPTY"))
                tts_to_musetalk_queue.task_done()
                continue
            
            whisper_chunks = audio_processor_g.get_whisper_chunk(whisper_features, device, weight_dtype, whisper_model_g, librosa_audio_length,
                fps=float(args_g.fps), audio_padding_length_left=args_g.audio_padding_length_left, audio_padding_length_right=args_g.audio_padding_length_right)
            frames_expected = len(whisper_chunks)

            if frames_expected == 0:
                print(f"MuseTalk Worker (ChunkID: {unique_chunk_id}): No audio features from chunk for {audio_path_for_processing}. Sending empty frame.", file=sys.stderr)
                frame_queue.put((unique_chunk_id, np.array([], dtype=np.uint8), "0.0_EMPTY"))
                tts_to_musetalk_queue.task_done()
                continue

            segment_start_cycle_idx = (avatar_g.current_cycle_tracker_idx + 1) % avatar_g.cycle_len
            rotated_latent_list = torch.cat((avatar_g.input_latent_list_cycle[segment_start_cycle_idx:], avatar_g.input_latent_list_cycle[:segment_start_cycle_idx])) \
                                  if isinstance(avatar_g.input_latent_list_cycle, torch.Tensor) \
                                  else avatar_g.input_latent_list_cycle[segment_start_cycle_idx:] + avatar_g.input_latent_list_cycle[:segment_start_cycle_idx]
            datagen_for_frames = datagen(whisper_chunks, rotated_latent_list, args_g.batch_size)
            last_effective_cycle_idx_this_segment = -1
            frames_sent_for_this_chunk = 0

            for i_batch, (whisper_batch, latent_batch) in enumerate(tqdm(datagen_for_frames, total=int(np.ceil(float(frames_expected)/args_g.batch_size)), desc=f"UNet (ChunkID: {unique_chunk_id})", leave=False)):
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
                    effective_cycle_idx = (segment_start_cycle_idx + curr_frame_idx_chunk) % avatar_g.cycle_len
                    bbox = avatar_g.coord_list_cycle[effective_cycle_idx]
                    ori_frame = copy.deepcopy(avatar_g.frame_list_cycle[effective_cycle_idx])
                    lip_mask = avatar_g.mask_list_cycle[effective_cycle_idx]
                    mask_crop_box = avatar_g.mask_coords_list_cycle[effective_cycle_idx]
                    last_effective_cycle_idx_this_segment = effective_cycle_idx
                    output_frame = ori_frame
                    if bbox != (0.0, 0.0, 0.0, 0.0):
                        x1,y1,x2,y2 = map(int,bbox)
                        w,h = x2-x1, y2-y1
                        if w > 0 and h > 0:
                            try:
                                resized_vae = cv2.resize(vae_out_tensor.astype(np.uint8), (w,h))
                                output_frame = get_image_blending(ori_frame, resized_vae, bbox, lip_mask, mask_crop_box)
                            except cv2.error as e_cv:
                                print(f"MuseTalk Worker ({unique_chunk_id}): OpenCV error: {e_cv}. Using original.", file=sys.stderr)
                    final_frame = output_frame
                    frame_pts_val = (curr_frame_idx_chunk / float(args_g.fps))
                    frame_queue.put((unique_chunk_id, final_frame.copy(), f"{frame_pts_val:.3f}"))
                    frames_sent_for_this_chunk += 1
                if render_worker_state["shutdown_event"].is_set():
                    break

            if last_effective_cycle_idx_this_segment != -1:
                avatar_g.current_cycle_tracker_idx = last_effective_cycle_idx_this_segment
            if frames_expected > 0 and frames_sent_for_this_chunk == 0 and not render_worker_state["shutdown_event"].is_set():
                print(f"MuseTalk Worker (ChunkID: {unique_chunk_id}): Expected {frames_expected} sent {frames_sent_for_this_chunk}. Sending empty marker.", file=sys.stderr)
                frame_queue.put((unique_chunk_id, np.array([], dtype=np.uint8), "0.0_EMPTY"))
            tts_to_musetalk_queue.task_done()
            # TTS worker saves audio to its output dir; MuseTalk worker reads from there.
            # No need for MuseTalk worker to manage /tmp/musetalk_intermediate_audio itself.
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"MuseTalk Worker (ChunkID: {current_unique_chunk_id_for_log}): Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            if 'unique_chunk_id' in locals() and unique_chunk_id:
                try:
                    frame_queue.put_nowait((unique_chunk_id, np.array([], dtype=np.uint8), "__ERROR_MUSESALK__"))
                except queue.Full:
                    print(f"MuseTalk Worker ({unique_chunk_id}): Frame queue full during error.", file=sys.stderr)
            if 'unique_chunk_id' in locals():
                tts_to_musetalk_queue.task_done()
    print("MuseTalk Worker: Exiting", file=sys.stderr)


# --- Helper function for audio playback ---
def play_audio_with_logging_and_wait_ffplay(pcm_data, sample_rate, current_chunk_id, shutdown_event_ref):
    os.makedirs(FFPLAY_TEMP_AUDIO_DIR, exist_ok=True)
    temp_wav_file_path = None
    ffplay_process = None
    try:
        if shutdown_event_ref.is_set():
            print(f"AudioPlay ({current_chunk_id}): Shutdown. Exiting.", file=sys.stderr)
            return
        if pcm_data is None or pcm_data.size == 0:
            print(f"AudioPlay ({current_chunk_id}): PCM empty. Skipping.", file=sys.stderr)
            return
        if pcm_data.dtype != np.float32:
            pcm_data = pcm_data.astype(np.float32)
        if pcm_data.ndim > 2:
            print(f"AudioPlay ({current_chunk_id}): PCM dims {pcm_data.ndim}. Skipping.", file=sys.stderr)
            return
        temp_wav_filename = f"playback_{current_chunk_id}_{int(time.time()*1000000)}.wav"
        temp_wav_file_path = os.path.join(FFPLAY_TEMP_AUDIO_DIR, temp_wav_filename)
        sf.write(temp_wav_file_path, pcm_data, sample_rate, format='WAV', subtype='PCM_16')
        ffplay_command = ['ffplay', '-nodisp', '-autoexit', '-loglevel', 'warning', temp_wav_file_path]
        ffplay_process = subprocess.Popen(ffplay_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        while ffplay_process.poll() is None:
            if shutdown_event_ref.is_set():
                print(f"AudioPlay ({current_chunk_id}): Shutdown. Terminating ffplay.", file=sys.stderr)
                ffplay_process.terminate()
                try:
                    ffplay_process.communicate(timeout=0.5)
                except subprocess.TimeoutExpired:
                    ffplay_process.kill()
                    ffplay_process.communicate(timeout=0.5)
                break
            time.sleep(0.05)
        if not shutdown_event_ref.is_set():
            rc = ffplay_process.returncode
            out_bytes, err_bytes = ffplay_process.communicate()
            if rc == 0:
                print(f"AudioPlay ({current_chunk_id}): ffplay finished successfully.", file=sys.stderr)
            else:
                print(f"AudioPlay ({current_chunk_id}): ffplay exited {rc}. Stdout: {out_bytes.decode(errors='replace')}, Stderr: {err_bytes.decode(errors='replace')}", file=sys.stderr)
        else:
            print(f"AudioPlay ({current_chunk_id}): ffplay interrupted by shutdown.", file=sys.stderr)
    except FileNotFoundError:
        print(f"AudioPlay ({current_chunk_id}): CRITICAL - 'ffplay' not found.", file=sys.stderr)
    except subprocess.TimeoutExpired:
        print(f"AudioPlay ({current_chunk_id}): Timeout on ffplay cleanup.", file=sys.stderr)
    except Exception as e:
        print(f"AudioPlay ({current_chunk_id}): UNEXPECTED ERROR: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
    finally:
        if temp_wav_file_path and os.path.exists(temp_wav_file_path):
            try:
                os.remove(temp_wav_file_path)
            except Exception as e_clean:
                print(f"AudioPlay ({current_chunk_id}): Error cleaning {temp_wav_file_path}: {e_clean}", file=sys.stderr)

# --- Render Worker (Modified to reduce grace period and use is_ready_for_next_segment) ---
def render_worker():
    global args_g, idle_frames_list_g, IDLE_ANIMATION_FPS_g
    global tts_to_render_queue, frame_queue, completed_chunk_ids_queue, render_worker_state

    print("Render Worker: Started (Audio Segment Mode, Reduced Grace)", file=sys.stderr)
    cv2.namedWindow("MuseTalk Stream", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("MuseTalk Stream", FIXED_WINDOW_WIDTH, FIXED_WINDOW_HEIGHT)

    state = render_worker_state
    state["active_display_mode"] = "PLAYING_IDLE"
    state["next_generated_segment_package"] = None
    state["last_displayed_frame_time"] = time.perf_counter()
    state["current_generated_segment_frames"] = []
    state["idle_frame_idx"] = 0
    state["idle_frame_duration"] = 1.0 / IDLE_ANIMATION_FPS_g if idle_frames_list_g else 0.04
    state["expected_unique_chunk_id_for_frames"] = None
    state["audio_playback_start_time"] = None
    state["current_audio_play_thread"] = None
    state["pending_frames_buffer"] = [] 
    state["is_ready_for_next_segment"] = True # INITIALIZED BY RENDER WORKER

    idle_transition_grace_period_timer = None
    IDLE_GRACE_S = IDLE_GRACE_PERIOD_S_g

    try:
        # loop_count = 0 # DEBUG
        while not state["shutdown_event"].is_set():
            current_loop_time = time.perf_counter()
            # DEBUG: Print at the start of every loop iteration
            # print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER LOOP START ({loop_count}): Mode: {state['active_display_mode']}, NextPkg: {'Set' if state['next_generated_segment_package'] else 'None'}, ReadyForNext: {state['is_ready_for_next_segment']}", file=sys.stderr)
            # loop_count += 1

            frame_to_display_this_iteration = None
            target_next_frame_time_abs = state["last_displayed_frame_time"] + state["idle_frame_duration"]

            # 1. Ingest new audio segment info (from Sequencer)
            # print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: Check audio condition: next_pkg_is_none={state['next_generated_segment_package'] is None}, is_ready={state['is_ready_for_next_segment']}", file=sys.stderr)
            if state["next_generated_segment_package"] is None and state["is_ready_for_next_segment"]:
                # print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: Attempting to get audio from tts_to_render_queue.", file=sys.stderr)
                try:
                    unique_chunk_id, pcm, sr, wav_path = tts_to_render_queue.get_nowait()
                    # This log should now appear for the warmup chunk
                    print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: Audio for ChunkID '{unique_chunk_id}' (Path: {wav_path}) received. Setting as next_generated_segment_package.", file=sys.stderr)
                    
                    is_empty_or_error_audio = any(m in wav_path for m in ["EMPTY","FAILED","ERROR"]) or (pcm is not None and pcm.size==0 and sr==0)
                    
                    state["next_generated_segment_package"] = {
                        "chunk_id": unique_chunk_id, "audio_pcm": pcm, "audio_sr": sr,
                        "first_frame_data": None, "first_frame_pts": None,
                        "buffered_subsequent_frames": [], 
                        "is_empty_or_error_segment": is_empty_or_error_audio
                    }
                    state["is_ready_for_next_segment"] = False # RENDER WORKER SETS ITSELF TO NOT READY
                    tts_to_render_queue.task_done()

                    newly_pending_pkg = state["next_generated_segment_package"]
                    temp_remaining_global_pending_frames = []
                    frames_moved_to_pkg_buffer = 0
                    
                    # Iterate over a copy if modifying list in place, or build a new list
                    processed_indices = []
                    for idx, (pf_chunk_id, pf_frame_data, pf_pts_float) in enumerate(state["pending_frames_buffer"]):
                        if pf_chunk_id == newly_pending_pkg["chunk_id"]:
                            newly_pending_pkg["buffered_subsequent_frames"].append((pf_frame_data, pf_pts_float))
                            frames_moved_to_pkg_buffer += 1
                            processed_indices.append(idx)
                        # else: # This else was incorrect, frames not matching should remain
                        #    temp_remaining_global_pending_frames.append((pf_chunk_id, pf_frame_data, pf_pts_float))
                    
                    # Rebuild pending_frames_buffer excluding moved items
                    state["pending_frames_buffer"] = [item for idx, item in enumerate(state["pending_frames_buffer"]) if idx not in processed_indices]

                    if frames_moved_to_pkg_buffer > 0:
                        # state["pending_frames_buffer"] = temp_remaining_global_pending_frames # Already updated above
                        newly_pending_pkg["buffered_subsequent_frames"].sort(key=lambda x: x[1])
                        print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: Moved {frames_moved_to_pkg_buffer} frames from global pending_frames_buffer to package '{newly_pending_pkg['chunk_id']}'.", file=sys.stderr)

                        if newly_pending_pkg["first_frame_data"] is None and newly_pending_pkg["buffered_subsequent_frames"]:
                            potential_first_data, potential_first_pts = newly_pending_pkg["buffered_subsequent_frames"][0]
                            if abs(potential_first_pts - 0.0) < 0.01:
                                newly_pending_pkg["first_frame_data"] = potential_first_data
                                newly_pending_pkg["first_frame_pts"] = potential_first_pts
                                newly_pending_pkg["buffered_subsequent_frames"].pop(0)
                                print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: First frame for PENDING ChunkID '{newly_pending_pkg['chunk_id']}' (PTS: {potential_first_pts:.3f}) set from pre-buffered frames.", file=sys.stderr)
                except queue.Empty:
                    pass

            # 2. Ingest new frames from frame_queue (logic remains same as your last provided version)
            try:
                f_chunk_id, frame_data, frame_pts_str = frame_queue.get_nowait()
                if frame_pts_str == "__SHUTDOWN__":
                    print(f"Render Worker ({f_chunk_id}): Received __SHUTDOWN__ (frame). Exiting.", file=sys.stderr)
                    state["shutdown_event"].set()
                    completed_chunk_ids_queue.put("__SHUTDOWN_RENDERER__")
                    frame_queue.task_done()
                    break
                
                is_err_marker = frame_pts_str == "__ERROR_MUSESALK__"
                is_empty_marker = frame_pts_str == "0.0_EMPTY"
                pts_float = 0.0
                if not (is_err_marker or is_empty_marker):
                    try:
                        pts_float = float(frame_pts_str)
                    except ValueError:
                        print(f"Render Worker ({f_chunk_id}): ERROR parsing PTS '{frame_pts_str}'. Marking as error.", file=sys.stderr)
                        is_err_marker = True
                
                pkg = state["next_generated_segment_package"]

                if pkg and pkg["chunk_id"] == f_chunk_id:
                    if is_err_marker or is_empty_marker:
                        print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: Error/empty frame for PENDING ChunkID '{f_chunk_id}'. Processing as such.", file=sys.stderr)
                        if pkg["first_frame_data"] is None: 
                             pkg["first_frame_data"] = np.zeros((FIXED_WINDOW_HEIGHT, FIXED_WINDOW_WIDTH, 3), dtype=np.uint8)
                             pkg["first_frame_pts"] = 0.0
                        pkg["is_empty_or_error_segment"] = True
                    else: 
                        if pkg["first_frame_data"] is None:
                            if abs(pts_float - 0.0) < 0.01: 
                                pkg["first_frame_data"] = frame_data
                                pkg["first_frame_pts"] = pts_float
                                print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: First frame for PENDING ChunkID '{f_chunk_id}' (PTS: {pts_float:.3f}) directly set.", file=sys.stderr)
                            else: 
                                pkg["buffered_subsequent_frames"].append((frame_data, pts_float))
                                pkg["buffered_subsequent_frames"].sort(key=lambda x: x[1])
                        else: 
                            pkg["buffered_subsequent_frames"].append((frame_data, pts_float))
                            pkg["buffered_subsequent_frames"].sort(key=lambda x: x[1])
                
                elif state["active_display_mode"] == "PLAYING_GENERATED" and state["expected_unique_chunk_id_for_frames"] == f_chunk_id:
                    if not (is_err_marker or is_empty_marker): 
                        state["current_generated_segment_frames"].append((frame_data, pts_float))
                        state["current_generated_segment_frames"].sort(key=lambda x: x[1])
                
                elif not (is_err_marker or is_empty_marker): 
                    if len(state["pending_frames_buffer"]) < int(args_g.fps * 2): 
                         state["pending_frames_buffer"].append((f_chunk_id, frame_data, pts_float))
                         state["pending_frames_buffer"].sort(key=lambda x: x[2]) 
                    else:
                        print(f"Render Worker ({f_chunk_id}): Global pending_frames_buffer full. Discarding frame.", file=sys.stderr)
                
                frame_queue.task_done()
            except queue.Empty:
                pass


            # 3. Main Display Logic
            playing_cid = state.get('expected_unique_chunk_id_for_frames')
            if state["active_display_mode"] == "PLAYING_IDLE":
                idle_transition_grace_period_timer = None
                pkg_to_play = state["next_generated_segment_package"]
                is_pkg_ready = pkg_to_play and \
                               pkg_to_play.get("audio_pcm") is not None and \
                               pkg_to_play.get("first_frame_data") is not None
                
                if is_pkg_ready:
                    playing_cid = pkg_to_play['chunk_id']
                    print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: Transitioning IDLE->GENERATED for ChunkID '{playing_cid}'. (Idle frame idx was {state['idle_frame_idx']})", file=sys.stderr)
                    state["active_display_mode"] = "PLAYING_GENERATED"
                    state["expected_unique_chunk_id_for_frames"] = playing_cid
                    state["current_generated_segment_frames"] = list(pkg_to_play["buffered_subsequent_frames"]) 
                    state["current_generated_segment_frames"].sort(key=lambda x:x[1]) 
                    
                    frame_to_display_this_iteration = cv2.resize(pkg_to_play["first_frame_data"], (FIXED_WINDOW_WIDTH,FIXED_WINDOW_HEIGHT))
                    state[f"is_error_empty_{playing_cid}"] = pkg_to_play.get("is_empty_or_error_segment", False)

                    if state[f"is_error_empty_{playing_cid}"]:
                        print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: ChunkID '{playing_cid}' is error/empty. No audio playback.", file=sys.stderr)
                        state["audio_playback_start_time"]=time.perf_counter() 
                        state["current_audio_play_thread"]=None
                    else:
                        state["audio_playback_start_time"]=time.perf_counter() - pkg_to_play.get("first_frame_pts", 0.0)
                        print(f"DEBUG_SYNC [{time.perf_counter():.4f}] RENDER (ChunkID: {playing_cid}): Starting audio playback.", file=sys.stderr)
                        state["current_audio_play_thread"]=threading.Thread(target=play_audio_with_logging_and_wait_ffplay,args=(pkg_to_play["audio_pcm"],pkg_to_play["audio_sr"],playing_cid,state["shutdown_event"]),daemon=True)
                        state["current_audio_play_thread"].start()
                    
                    cv2.imshow("MuseTalk Stream",frame_to_display_this_iteration)
                    cv2.waitKey(1) 
                    state["last_displayed_frame_time"]=time.perf_counter()

                    if state[f"is_error_empty_{playing_cid}"]: 
                        target_next_frame_time_abs = state["last_displayed_frame_time"] + 0.05 
                    elif state["current_generated_segment_frames"]: 
                        target_next_frame_time_abs = state["audio_playback_start_time"] + state["current_generated_segment_frames"][0][1]
                    else: 
                        target_next_frame_time_abs = state["last_displayed_frame_time"] + (1.0/args_g.fps) 

                    state["next_generated_segment_package"] = None 
                else: 
                    if idle_frames_list_g:
                        if current_loop_time >= state["last_displayed_frame_time"] + state["idle_frame_duration"] - 0.002 :
                            idx_to_show = state["idle_frame_idx"]
                            raw_idle_frame = idle_frames_list_g[idx_to_show]
                            frame_to_display_this_iteration = raw_idle_frame
                            state["idle_frame_idx"] = (idx_to_show + 1) % len(idle_frames_list_g)
                            state["last_displayed_frame_time"] = current_loop_time
                            target_next_frame_time_abs = state["last_displayed_frame_time"] + state["idle_frame_duration"]
                    else: 
                        frame_to_display_this_iteration=np.zeros((FIXED_WINDOW_HEIGHT,FIXED_WINDOW_WIDTH,3),dtype=np.uint8)
                        state["last_displayed_frame_time"]=current_loop_time
                        target_next_frame_time_abs=state["last_displayed_frame_time"]+0.04

            elif state["active_display_mode"] == "PLAYING_GENERATED":
                is_curr_err_empty = state.get(f"is_error_empty_{playing_cid}", False)
                seg_finished = False
                if is_curr_err_empty:
                     if state.get("audio_playback_start_time") and (current_loop_time - state.get("audio_playback_start_time") > 0.045): 
                        seg_finished = True
                else: 
                    audio_done = not (state["current_audio_play_thread"] and state["current_audio_play_thread"].is_alive())
                    if audio_done and not state["current_generated_segment_frames"]: 
                        seg_finished = True

                if seg_finished:
                    if idle_transition_grace_period_timer is None:
                        print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: Gen segment '{playing_cid}' ended. Starting idle grace ({IDLE_GRACE_S}s).", file=sys.stderr)
                        idle_transition_grace_period_timer=current_loop_time
                    
                    if (current_loop_time - idle_transition_grace_period_timer) >= IDLE_GRACE_S:
                        print(f"DEBUG_SYNC [{current_loop_time:.4f}] RENDER: Grace over. Transitioning GENERATED->IDLE. ChunkID '{playing_cid}' done.", file=sys.stderr)
                        if not completed_chunk_ids_queue.full():
                            completed_chunk_ids_queue.put(playing_cid)
                            print(f"Render Worker: Signalled completion of ChunkID: {playing_cid} to Sequencer.", file=sys.stderr)
                        else:
                            print(f"Render Worker: ERROR - completed_chunk_ids_queue full when trying to signal completion for {playing_cid}.", file=sys.stderr)
                        
                        state["active_display_mode"]="PLAYING_IDLE"
                        state["expected_unique_chunk_id_for_frames"]=None
                        if f"is_error_empty_{playing_cid}" in state: 
                            del state[f"is_error_empty_{playing_cid}"]
                        state["current_audio_play_thread"]=None
                        state["audio_playback_start_time"]=None
                        state["current_generated_segment_frames"] = [] 
                        
                        state["idle_frame_idx"]=0 
                        state["last_displayed_frame_time"]=current_loop_time 
                        target_next_frame_time_abs = current_loop_time + state["idle_frame_duration"]
                        
                        state["is_ready_for_next_segment"] = True # RENDER WORKER SETS ITSELF TO READY
                        idle_transition_grace_period_timer=None
                
                elif not is_curr_err_empty: 
                    frame_found_this_loop = False
                    if state["current_generated_segment_frames"]:
                        next_f_data, next_f_pts = state["current_generated_segment_frames"][0]
                        frame_due_at = state["audio_playback_start_time"] + next_f_pts
                        
                        if current_loop_time >= frame_due_at - 0.002: 
                            frame_to_display_this_iteration=cv2.resize(next_f_data,(FIXED_WINDOW_WIDTH,FIXED_WINDOW_HEIGHT))
                            state["last_displayed_frame_time"]=current_loop_time
                            state["current_generated_segment_frames"].pop(0)
                            frame_found_this_loop=True
                            
                            if state["current_generated_segment_frames"]: 
                                target_next_frame_time_abs = state["audio_playback_start_time"] + state["current_generated_segment_frames"][0][1]
                            else: 
                                target_next_frame_time_abs = state["last_displayed_frame_time"] + (1.0/args_g.fps) 
                        else: 
                            target_next_frame_time_abs = frame_due_at 
                    
                    if not frame_found_this_loop:
                        if not state["current_generated_segment_frames"]: 
                            target_next_frame_time_abs = current_loop_time + 0.010 
                        
            if frame_to_display_this_iteration is not None:
                cv2.imshow("MuseTalk Stream", frame_to_display_this_iteration)
            
            sleep_time = target_next_frame_time_abs - time.perf_counter()
            if sleep_time > 0.0005: 
                time.sleep(sleep_time)
            
            key = cv2.waitKey(1) & 0xFF 
            if key == ord('q'):
                print("Render Worker: 'q' pressed, initiating shutdown.", file=sys.stderr)
                state["shutdown_event"].set()
                if not completed_chunk_ids_queue.full():
                    completed_chunk_ids_queue.put("__SHUTDOWN_RENDERER__")
                break
    except Exception as e:
        print(f"Render Worker: Unhandled exception: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
    finally:
        print("Render Worker: Finalizing...", file=sys.stderr)
        if cv2.getWindowProperty("MuseTalk Stream",cv2.WND_PROP_VISIBLE)>=1:
            cv2.destroyAllWindows()
        state["shutdown_event"].set() 
        if not completed_chunk_ids_queue.full():
            try:
                completed_chunk_ids_queue.put_nowait("__SHUTDOWN_RENDERER__")
            except queue.Full:
                pass 
        print("Render Worker: Exiting", file=sys.stderr)

# --- Flask HTTP Server ---
app = Flask(__name__)
CORS(app)
FLASK_TTS_OUTPUT_DIR = None

@app.route("/api/receive-chunk", methods=["POST"])
def receive_chunk_route():
    global raw_text_input_queue # Flask now sends to raw_text_input_queue for TTS worker
    try:
        data = request.get_json()
        original_sid = data.get("session_id", "default_sid")
        text_chunk_content = data.get("chunk")
        if text_chunk_content is None:
            return jsonify({"error": "Chunk field required."}), 400
        unique_chunk_id = f"{original_sid}_{uuid.uuid4().hex[:8]}"
        if text_chunk_content == "__END_SESSION__":
            print(f"Flask (OrigSID: {original_sid}): Received __END_SESSION__, as {unique_chunk_id}_END_SESSION", file=sys.stderr)
            raw_text_input_queue.put((original_sid, "__END_SESSION_MARKER_TEXT__", f"{unique_chunk_id}_END_SESSION"))
            return jsonify({"message": "__END_SESSION__ ack"}), 200
        print(f"Flask (OrigSID: {original_sid}): Received chunk, unique_id: {unique_chunk_id}", file=sys.stderr)
        raw_text_input_queue.put((original_sid, text_chunk_content, unique_chunk_id))
        return jsonify({"message": f"Chunk (id: {unique_chunk_id}) received for TTS."}), 200
    except Exception as e:
        print(f"Flask Error: /api/receive-chunk: {e}", file=sys.stderr)
        return jsonify({"error":str(e)}),500

@app.route('/serve_audio/<path:filename>')
def serve_audio_file_route(filename):
    global FLASK_TTS_OUTPUT_DIR
    if not FLASK_TTS_OUTPUT_DIR or not os.path.isdir(FLASK_TTS_OUTPUT_DIR):
        return "TTS audio dir not configured", 404
    try:
        safe_filename = os.path.basename(filename)
        if safe_filename != filename:
            return "Forbidden", 403
        return send_from_directory(FLASK_TTS_OUTPUT_DIR, safe_filename)
    except FileNotFoundError:
        return "Audio not found", 404
    except Exception as e:
        print(f"Flask Error: /serve_audio: {e}", file=sys.stderr)
        return "Error serving audio", 500

# --- Main Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local MuseTalk Inference Server (Audio Segment Queue Mode)")
    parser.add_argument("--tts-pipe", required=True)
    parser.add_argument("--tts-output-dir", required=True)
    parser.add_argument("--http-port", type=int, default=5000)
    parser.add_argument("--version", type=str, default="v15")
    parser.add_argument("--config", type=str, default="configs/inference/realtime.yaml")
    parser.add_argument("--avatar_id", type=str, required=True)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--bbox_shift", type=int, default=0)
    parser.add_argument("--extra_margin",type=int, default=10)
    parser.add_argument("--parsing_mode",default='jaw')
    parser.add_argument("--audio_padding_length_left",type=int,default=0)
    parser.add_argument("--audio_padding_length_right",type=int,default=0)
    parser.add_argument("--unet_config", type=str, default=None)
    parser.add_argument("--unet_model_path", type=str, default=None)
    parser.add_argument("--vae_type",type=str,default="sd-vae")
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper")
    parser.add_argument("--idle-animation-path", type=str, default=None)
    
    args_g = parser.parse_args()
    FLASK_TTS_OUTPUT_DIR = args_g.tts_output_dir

    # --- Idle Animation Loading ---
    if args_g.idle_animation_path:
        idle_video_path_resolved = args_g.idle_animation_path
        if not os.path.isabs(idle_video_path_resolved):
            idle_video_path_resolved = os.path.join(musetalk_root_dir, idle_video_path_resolved)
        if os.path.exists(idle_video_path_resolved):
            print(f"--- Loading Idle Animation: {idle_video_path_resolved} ---", file=sys.stderr)
            cap = cv2.VideoCapture(idle_video_path_resolved)
            loaded_fps = cap.get(cv2.CAP_PROP_FPS)
            if loaded_fps > 0:
                IDLE_ANIMATION_FPS_g = loaded_fps
            render_worker_state["idle_frame_duration"] = 1.0 / IDLE_ANIMATION_FPS_g
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                idle_frames_list_g.append(cv2.resize(frame, (FIXED_WINDOW_WIDTH,FIXED_WINDOW_HEIGHT)))
            cap.release()
            if idle_frames_list_g:
                print(f"--- Idle animation: {len(idle_frames_list_g)} frames at {IDLE_ANIMATION_FPS_g:.2f} FPS. ---", file=sys.stderr)
            else:
                print(f"Warning: Idle animation video empty: {idle_video_path_resolved}", file=sys.stderr)
        else:
            print(f"Warning: Idle animation not found: {idle_video_path_resolved}", file=sys.stderr)
    else:
        print("--- No idle animation. Disabled. ---", file=sys.stderr)
        render_worker_state["idle_frame_duration"] = 1.0 / IDLE_ANIMATION_FPS_g

    # --- Model and Avatar Loading ---
    print("--- Initializing MuseTalk Models & Avatar ---", file=sys.stderr)
    device = torch.device(f"cuda:{args_g.gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    weight_dtype = torch.float16 if device.type != "cpu" else torch.float32
    print(f"Using device: {device}, Weight dtype: {weight_dtype}", file=sys.stderr)
    config_path_abs = os.path.join(musetalk_root_dir, args_g.config)
    whisper_dir_abs = os.path.join(musetalk_root_dir, args_g.whisper_dir)
    unet_model_p_default = os.path.join(musetalk_root_dir,"models",f"musetalk{args_g.version.upper()}","unet.pth" if args_g.version=="v15" else "pytorch_model.bin")
    unet_cfg_p_default = os.path.join(musetalk_root_dir,"models",f"musetalk{args_g.version.upper()}","musetalk.json")
    unet_model_p = args_g.unet_model_path if args_g.unet_model_path else unet_model_p_default
    unet_cfg_p = args_g.unet_config if args_g.unet_config else unet_cfg_p_default
    try:
        vae, unet, pe = load_all_model(unet_model_p, args_g.vae_type, unet_cfg_p, device)
        timesteps = torch.tensor([0], device=device)
        pe=pe.to(device,dtype=weight_dtype).eval()
        if hasattr(vae,'vae'):
            vae.vae=vae.vae.to(device,dtype=weight_dtype).eval()
        else:
            vae=vae.to(device,dtype=weight_dtype).eval()
        unet.model=unet.model.to(device,dtype=weight_dtype).eval()
        audio_processor_g = AudioProcessor(feature_extractor_path=whisper_dir_abs)
        whisper_model_g = WhisperModel.from_pretrained(whisper_dir_abs).to(device,dtype=weight_dtype).eval()
        whisper_model_g.requires_grad_(False)
        print("--- Core MuseTalk Models loaded. ---", file=sys.stderr)
    except Exception as e:
        print(f"FATAL: Model load: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    try:
        cfg = OmegaConf.load(config_path_abs)
        avatar_cfg_yaml = cfg[args_g.avatar_id]
        if not avatar_cfg_yaml or not avatar_cfg_yaml.get("video_path"):
            raise ValueError(f"Invalid avatar config for {args_g.avatar_id}")
        avatar_g = Avatar(avatar_id=args_g.avatar_id, video_path=avatar_cfg_yaml["video_path"], bbox_shift=args_g.bbox_shift, batch_size=args_g.batch_size, args_ref=args_g)
        print(f"--- Avatar '{args_g.avatar_id}' initialized. ---", file=sys.stderr)
    except Exception as e:
        print(f"FATAL: Avatar init: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

    print("--- Starting Worker Threads (Audio Segment Queue Mode) ---", file=sys.stderr)
    render_worker_state["shutdown_event"].clear()
    sequencer_shutdown_event.clear()

    # TTS worker now reads from raw_text_input_queue
    tts_thread = threading.Thread(target=tts_worker, args=(args_g.tts_pipe, args_g.tts_output_dir), daemon=True)
    # Sequencer worker reads from audio_segment_pending_queue
    sequencer_thread = threading.Thread(target=sequencer_worker, daemon=True)
    musetalk_thread = threading.Thread(target=musetalk_worker, daemon=True)
    render_thread = threading.Thread(target=render_worker, daemon=False)

    tts_thread.start()       # Flask -> TTS -> audio_segment_pending_queue
    sequencer_thread.start() # audio_segment_pending_queue -> Sequencer -> tts_to_musetalk & tts_to_render
    musetalk_thread.start()  # tts_to_musetalk -> MuseTalk -> frame_queue
    render_thread.start()    # tts_to_render (audio) & frame_queue (video) -> Render

    print("--- Sending warm-up text 'Begin' to TTS ---", file=sys.stderr)
    time.sleep(2)
    warmup_unique_chunk_id = f"warmup_sid_{uuid.uuid4().hex[:8]}"
    raw_text_input_queue.put(("warmup_sid", "Begin", warmup_unique_chunk_id)) # Flask puts here

    print(f"--- Starting Flask HTTP Server on port {args_g.http_port} ---", file=sys.stderr)
    flask_thread = threading.Thread(target=lambda: app.run(host='0.0.0.0', port=args_g.http_port, debug=False, use_reloader=False), daemon=True)
    flask_thread.start()
    print(f"--- POST to http://localhost:{args_g.http_port}/api/receive-chunk ---", file=sys.stderr)
    print("--- Press 'q' in OpenCV window or Ctrl+C in console to quit. ---", file=sys.stderr)

    try:
        while render_thread.is_alive() and flask_thread.is_alive():
            if render_worker_state["shutdown_event"].is_set():
                if not sequencer_shutdown_event.is_set():
                    print("Main: Global shutdown, signaling sequencer...", file=sys.stderr)
                    sequencer_shutdown_event.set()
                    # Sequencer waits on audio_segment_pending_queue, so send sentinel there too if TTS is part of shutdown
                    try:
                        audio_segment_pending_queue.put_nowait((None, "__SHUTDOWN_FROM_TTS__", None, None, 0)) # To unblock sequencer
                    except queue.Full:
                        print("Main: audio_segment_pending_queue full for sequencer shutdown sentinel.", file=sys.stderr)
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nMain: KeyboardInterrupt. Shutting down...", file=sys.stderr)
        render_worker_state["shutdown_event"].set()
        sequencer_shutdown_event.set()
        try:
            raw_text_input_queue.put_nowait(("", "__SHUTDOWN_TTS_SENTINEL__", "MAIN_SHUTDOWN_SIGNAL_RAW_TEXT")) # For TTS
        except queue.Full:
            pass
        try:
            audio_segment_pending_queue.put_nowait((None, "__SHUTDOWN_FROM_TTS__", None, None, 0)) # For Sequencer
        except queue.Full:
            pass
    finally:
        print("Main: Shutdown initiated. Joining threads...", file=sys.stderr)
        render_worker_state["shutdown_event"].set()
        sequencer_shutdown_event.set()

        threads_to_join = [
            (tts_thread, "TTS", raw_text_input_queue, ("", "__SHUTDOWN_TTS_SENTINEL__", "MAIN_SHUTDOWN_SIGNAL_RAW_TEXT")),
            (sequencer_thread, "Sequencer", audio_segment_pending_queue, (None, "__SHUTDOWN_FROM_TTS__", None, None, 0)),
            (musetalk_thread, "MuseTalk", tts_to_musetalk_queue, ("main_shutdown", None, 0, "__SHUTDOWN__")),
            (render_thread, "Render", None, None)
        ]

        for thread, name, q, sentinel in threads_to_join:
            if thread.is_alive():
                print(f"Main: Joining {name} worker...", file=sys.stderr)
                if q and sentinel:
                    try:
                        q.put_nowait(sentinel)
                    except queue.Full:
                        print(f"Main: {name}'s input queue full during shutdown.", file=sys.stderr)
                timeout = 7 if name == "Render" else 5
                thread.join(timeout=timeout)
                if thread.is_alive():
                    print(f"Main: {name} worker did not join.", file=sys.stderr)
        
        print("Main: All worker threads joined or timed out.", file=sys.stderr)
        try:
            if os.path.exists(FFPLAY_TEMP_AUDIO_DIR):
                shutil.rmtree(FFPLAY_TEMP_AUDIO_DIR)
                print(f"Main: Cleaned up {FFPLAY_TEMP_AUDIO_DIR}", file=sys.stderr)
        except Exception as e_clean:
            print(f"Main: Error cleaning {FFPLAY_TEMP_AUDIO_DIR}: {e_clean}", file=sys.stderr)

        print("Main: Cleanup finished. Exiting.", file=sys.stderr)
