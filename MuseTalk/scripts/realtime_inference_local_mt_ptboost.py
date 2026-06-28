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
import gc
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
raw_text_input_queue = queue.Queue(maxsize=100)
audio_segment_pending_queue = queue.Queue(maxsize=100)
tts_to_musetalk_queue = queue.Queue(maxsize=10) # Input for MuseTalk workers

# --- NEW: Bounded buffer for completed segments ---
# This is the key to decoupling the renderer from the inference workers.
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

FIXED_WINDOW_WIDTH = 256
FIXED_WINDOW_HEIGHT = 512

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

FFPLAY_TEMP_AUDIO_DIR = "/tmp/musetalk_ffplay_audio"
os.makedirs(FFPLAY_TEMP_AUDIO_DIR, exist_ok=True)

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

# --- TTS Worker (Unchanged) ---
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

# --- Sequencer Worker (Unchanged) ---
import math
def sequencer_worker():
    global audio_segment_pending_queue, tts_to_musetalk_queue, completed_segment_queue
    global sequencer_shutdown_event, render_worker_state, audio_processor_g, avatar_g, args_g, weight_dtype

    print("Sequencer Worker: Started (True Parallel Mode)", file=sys.stderr)
    master_cycle_tracker_idx = -1
    job_sequence_number = 0

    while not sequencer_shutdown_event.is_set() and not render_worker_state["shutdown_event"].is_set():
        try:
            if not completed_segment_queue.full():
                print(f"DEBUG_SEQUENCER: Waiting for audio from TTS worker... (completed_segment_queue size: {completed_segment_queue.qsize()})", file=sys.stderr)
                original_sid, unique_chunk_id, audio_path, pcm_data, sr = audio_segment_pending_queue.get(timeout=1)
                print(f"DEBUG_SEQUENCER: Got audio for chunk '{unique_chunk_id}'.", file=sys.stderr)
                
                if unique_chunk_id == "__SHUTDOWN_FROM_TTS__":
                    sequencer_shutdown_event.set()
                    break
                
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
                            print(f"DEBUG_SEQUENCER: Pre-calculated {frames_in_this_chunk} frames for '{unique_chunk_id}' from librosa_len {librosa_len}.", file=sys.stderr)
                        else:
                            print(f"DEBUG_SEQUENCER: Invalid features returned for '{unique_chunk_id}'. Setting frame count to 0.", file=sys.stderr)
                            frames_in_this_chunk = 0
                    except Exception as e:
                        print(f"Sequencer: Frame pre-calc failed for {unique_chunk_id}: {e}", file=sys.stderr)
                        frames_in_this_chunk = 0
                
                segment_start_cycle_idx = (master_cycle_tracker_idx + 1) % avatar_g.cycle_len
                master_cycle_tracker_idx = (master_cycle_tracker_idx + frames_in_this_chunk) % avatar_g.cycle_len
                
                print(f"Sequencer: Dispatching '{unique_chunk_id}' to MuseTalk workers. Expected Frames: {frames_in_this_chunk}, Start Index: {segment_start_cycle_idx}", file=sys.stderr)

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
                print(f"DEBUG_SEQUENCER: Backpressure applied. Completed segment buffer is full ({completed_segment_queue.qsize()}). Waiting...", file=sys.stderr)
                time.sleep(0.2)
        except queue.Empty:
            continue
        except Exception as e:
            print(f"Sequencer Unhandled error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            time.sleep(1)
    print("Sequencer Worker: Exiting", file=sys.stderr)
    
# --- MuseTalk Worker (Unchanged) ---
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
            print(f"DEBUG_WORKER-{worker_id}: Picked up job '{unique_chunk_id}'.", file=sys.stderr)
            
            generated_frames_for_chunk = []
            is_special = any(m in audio_path for m in ["EMPTY", "FAILED", "ERROR"]) or (job_package["pcm"].size == 0 and job_package["sr"] == 0)
            
            if is_special:
                print(f"DEBUG_WORKER-{worker_id}:'{unique_chunk_id}' is a special empty marker.", file=sys.stderr)
                generated_frames_for_chunk.append((np.array([], dtype=np.uint8), "0.0_EMPTY"))
            else:
                list_of_feature_tensors, _ = audio_processor_g.get_audio_feature(audio_path, weight_dtype=weight_dtype)

                if not list_of_feature_tensors or not all(isinstance(t, torch.Tensor) for t in list_of_feature_tensors):
                    print(f"MuseTalk Worker-{worker_id}: Invalid audio features for '{unique_chunk_id}'. Skipping inference.", file=sys.stderr)
                    generated_frames_for_chunk.append((np.array([], dtype=np.uint8), "0.0_EMPTY"))
                else:
                    print(f"DEBUG_WORKER-{worker_id}: Generating whisper chunks for '{unique_chunk_id}'.", file=sys.stderr)
                    whisper_chunks = audio_processor_g.get_whisper_chunk(
                        list_of_feature_tensors, device, weight_dtype, whisper_model_g, 
                        librosa_len, fps=float(args_g.fps), 
                        audio_padding_length_left=args_g.audio_padding_length_left, 
                        audio_padding_length_right=args_g.audio_padding_length_right
                    )
                    
                    frames_expected = len(whisper_chunks)
                    print(f"DEBUG_WORKER-{worker_id}: Starting UNet inference for {frames_expected} frames for '{unique_chunk_id}'.", file=sys.stderr)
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
            print(f"DEBUG_WORKER-{worker_id}: Finished processing '{unique_chunk_id}'. Placing on completed queue.", file=sys.stderr)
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

# --- Helper function for audio playback (Unchanged) ---
def play_audio_with_logging_and_wait_ffplay(pcm_data, sample_rate, current_chunk_id, shutdown_event_ref):
    if shutdown_event_ref.is_set() or pcm_data.size == 0:
        return
    temp_wav_file_path = os.path.join(FFPLAY_TEMP_AUDIO_DIR, f"playback_{current_chunk_id}.wav")
    sf.write(temp_wav_file_path, pcm_data.astype(np.float32), sample_rate)
    ffplay_process = subprocess.Popen(['ffplay', '-nodisp', '-autoexit', '-loglevel', 'warning', temp_wav_file_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    while ffplay_process.poll() is None:
        if shutdown_event_ref.is_set():
            ffplay_process.terminate()
            break
        time.sleep(0.05)
    if os.path.exists(temp_wav_file_path):
        os.remove(temp_wav_file_path)

# --- Flask HTTP Server (Unchanged) ---
app = Flask(__name__)
CORS(app)
FLASK_TTS_OUTPUT_DIR = None
@app.route("/api/receive-chunk", methods=["POST"])
def receive_chunk_route():
    data = request.get_json()
    text_chunk = data.get("chunk")
    sid = data.get("session_id", "local")
    if not text_chunk:
        return jsonify({"error": "Chunk field required."}), 400
    uid = f"{sid}_{uuid.uuid4().hex[:8]}"
    raw_text_input_queue.put((sid, text_chunk, uid))
    return jsonify({"id": uid}), 200

# --- Main Execution (Render Loop on Main Thread with NEW LOGIC) ---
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
    parser.add_argument("--http-port", type=int, default=5000)
    parser.add_argument("--audio_padding_length_left",type=int,default=0)
    parser.add_argument("--audio_padding_length_right",type=int,default=0)
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper")
    args_g = parser.parse_args()
    FLASK_TTS_OUTPUT_DIR = args_g.tts_output_dir

    if args_g.idle_animation_path and os.path.exists(args_g.idle_animation_path):
        cap = cv2.VideoCapture(args_g.idle_animation_path)
        IDLE_ANIMATION_FPS_g = cap.get(cv2.CAP_PROP_FPS) or 25.0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            idle_frames_list_g.append(cv2.resize(frame, (FIXED_WINDOW_WIDTH,FIXED_WINDOW_HEIGHT)))
        cap.release()
        print(f"--- Loaded {len(idle_frames_list_g)} idle frames. ---", file=sys.stderr)
    
    idle_frame_duration = 1.0 / IDLE_ANIMATION_FPS_g

# --- Model Loading and Compilation ---
    print("--- Initializing MuseTalk Models & Avatar ---", file=sys.stderr)
    device = torch.device(f"cuda:{args_g.gpu_id}" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if "cuda" in device.type else torch.float32

    # Load models from disk
    unet_path = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "unet.pth" if args_g.version=="v15" else "pytorch_model.bin")
    unet_cfg = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "musetalk.json")
    vae, unet, pe = load_all_model(unet_path, "sd-vae", unet_cfg, device)
    timesteps = torch.tensor([0], device=device)

    # Move models to the correct device and data type, and set to evaluation mode
    pe = pe.to(device, dtype=weight_dtype).eval()
    unet.model = unet.model.to(device, dtype=weight_dtype).eval()
    if hasattr(vae, 'vae'):
        vae.vae = vae.vae.to(device, dtype=weight_dtype).eval()
    else:
        vae = vae.to(device, dtype=weight_dtype).eval()

    # --- NEW: COMPILE HEAVY MODELS FOR MAXIMUM PERFORMANCE ---
    # This will add a one-time delay on the first launch as PyTorch optimizes the model,
    # but will result in significantly faster inference for all subsequent operations.
    print("--- Compiling models for speed (this may take a minute on first run)... ---", file=sys.stderr)
    try:
        # We use 'max-autotune' for the best possible runtime performance.
        unet.model = torch.compile(unet.model, mode="max-autotune")

        # Compile the VAE's decoder, which is the most intensive part of turning latents into images.
        # This is safer than compiling the entire VAE object.
        if hasattr(vae, 'vae') and hasattr(vae.vae, 'decoder'):
            print("--- Compiling VAE decoder ---", file=sys.stderr)
            vae.vae.decoder = torch.compile(vae.vae.decoder, mode="max-autotune")
        elif hasattr(vae, 'decoder'):
            print("--- Compiling VAE decoder ---", file=sys.stderr)
            vae.decoder = torch.compile(vae.decoder, mode="max-autotune")

        print("--- Models successfully compiled! ---", file=sys.stderr)
    except Exception as e:
        print(f"--- Model compilation failed: {e}. Running in standard eager mode. ---", file=sys.stderr)
        print("--- To enable compilation, you may need PyTorch 2.0 or newer. ---", file=sys.stderr)
    # --- END OF NEW COMPILATION LOGIC ---

    # Load other components
    whisper_dir_abs = os.path.join(musetalk_root_dir, args_g.whisper_dir)
    audio_processor_g = AudioProcessor(whisper_dir_abs)
    whisper_model_g = WhisperModel.from_pretrained(whisper_dir_abs).to(device, dtype=weight_dtype).eval()
    
        # --- NEW: Compile the Whisper model as well ---
    print("--- Compiling Whisper model... ---", file=sys.stderr)
    try:
        whisper_model_g = torch.compile(whisper_model_g, mode="max-autotune")
        print("--- Whisper model successfully compiled! ---", file=sys.stderr)
    except Exception as e:
        print(f"--- Whisper compilation failed: {e}. Running in standard eager mode. ---", file=sys.stderr)
    # --- END OF NEW WHISPER LOGIC ---
    cfg = OmegaConf.load(os.path.join(musetalk_root_dir, args_g.config))
    avatar_cfg = cfg[args_g.avatar_id]
    avatar_g = Avatar(args_g.avatar_id, avatar_cfg["video_path"], args_g)

    # (Worker startup logic remains the same)
    print(f"--- Starting Worker Threads (Parallel MuseTalk: {NUM_MUSESALK_WORKERS} workers) ---", file=sys.stderr)
    threading.Thread(target=tts_worker, args=(args_g.tts_pipe, args_g.tts_output_dir), daemon=True).start()
    threading.Thread(target=sequencer_worker, daemon=True).start()
    for i in range(NUM_MUSESALK_WORKERS):
        threading.Thread(target=musetalk_worker, args=(i+1,), daemon=True).start()
    threading.Thread(target=lambda: app.run(host='0.0.0.0', port=args_g.http_port, debug=False, use_reloader=False), daemon=True).start()
    time.sleep(2)
    raw_text_input_queue.put(("", "Begin", "warmup_id"))
    print(f"--- Server ready. POST to http://localhost:{args_g.http_port}/api/receive-chunk ---", file=sys.stderr)
    
    cv2.namedWindow("MuseTalk Stream", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("MuseTalk Stream", FIXED_WINDOW_WIDTH, FIXED_WINDOW_HEIGHT)
    state = render_worker_state
    state["last_displayed_frame_time"] = time.perf_counter()
    
    # --- NEW: Buffering logic state variables ---
    BUFFERING_THRESHOLD = 1
    IDLE_RESET_THRESHOLD_S = 2.0
    is_in_conversation_burst = False
    last_playback_finish_time = 0.0
    resequence_buffer = {}
    next_expected_sequence_id = 0

    try:
        while not state["shutdown_event"].is_set():
            now = time.perf_counter()
            frame_to_show = None
            next_frame_time = state["last_displayed_frame_time"] + idle_frame_duration

            # --- Step 1: Always try to pull from the completed queue to fill the resequence buffer ---
            try:
                completed_package = completed_segment_queue.get_nowait()
                if completed_package and 'sequence_id' in completed_package and completed_package['sequence_id'] != -1:
                    seq_id = completed_package['sequence_id']
                    if seq_id >= next_expected_sequence_id:
                        print(f"--- RENDERER: Buffered chunk seq={seq_id}. Buffer size: {len(resequence_buffer)+1} ---", file=sys.stderr)
                        resequence_buffer[seq_id] = completed_package
                completed_segment_queue.task_done()
            except queue.Empty:
                pass # It's normal for the queue to be empty

            # --- Step 2: Main state machine for rendering ---
            if state["active_display_mode"] == "PLAYING_IDLE":
                
                # --- NEW: Logic to reset conversation burst after an idle period ---
                if is_in_conversation_burst and last_playback_finish_time > 0 and (now - last_playback_finish_time > IDLE_RESET_THRESHOLD_S):
                    if not resequence_buffer: # Only reset if the buffer is truly empty
                        print(f"--- RENDERER: Idle timeout. Resetting conversation burst. Next burst will buffer {BUFFERING_THRESHOLD} chunks. ---", file=sys.stderr)
                        is_in_conversation_burst = False
                        last_playback_finish_time = 0.0

                final_package_for_render = None
                can_start_playback = False

                if is_in_conversation_burst:
                    # If we're mid-burst, we only need the very next chunk to continue
                    if next_expected_sequence_id in resequence_buffer:
                        can_start_playback = True
                else:
                    # If we are not in a burst, check if we have buffered enough to start
                    is_buffered_enough = True
                    if len(resequence_buffer) < BUFFERING_THRESHOLD:
                        is_buffered_enough = False
                    else:
                        # Check for CONTIGUOUS chunks from the start
                        for i in range(BUFFERING_THRESHOLD):
                            if (next_expected_sequence_id + i) not in resequence_buffer:
                                is_buffered_enough = False
                                break
                    
                    if is_buffered_enough:
                        print(f"--- RENDERER: Buffer threshold of {BUFFERING_THRESHOLD} met. Starting playback burst. ---", file=sys.stderr)
                        is_in_conversation_burst = True
                        can_start_playback = True
                
                if can_start_playback:
                    final_package_for_render = resequence_buffer.pop(next_expected_sequence_id)
                    print(f"--- RENDERER: De-queueing chunk seq={final_package_for_render['sequence_id']} for playback. ---", file=sys.stderr)
                    next_expected_sequence_id += 1
                    last_playback_finish_time = 0.0 # Invalidate timer as we are now active
                
                # --- This block processes the chosen package for rendering ---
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
                        is_err = True
                    else:
                        (first_frame, first_pts), *remaining = resized_frames_with_pts
                    
                    state["active_display_mode"] = "PLAYING_GENERATED"
                    state["expected_unique_chunk_id_for_frames"] = playing_cid
                    state["current_generated_segment_frames"] = remaining
                    frame_to_show = first_frame
                    state[f"is_error_{playing_cid}"] = is_err
                    
                    if not is_err:
                        state["audio_playback_start_time"] = now - first_pts
                        state["current_audio_play_thread"] = threading.Thread(target=play_audio_with_logging_and_wait_ffplay, args=(final_package_for_render["pcm"], final_package_for_render["sr"], playing_cid, state["shutdown_event"]), daemon=True)
                        state["current_audio_play_thread"].start()
                    else:
                        state["audio_playback_start_time"] = now
                    
                    if state["current_generated_segment_frames"]:
                        next_frame_time = state["audio_playback_start_time"] + state["current_generated_segment_frames"][0][1]
                else:
                    # If we can't start playback yet, show an idle frame
                    if idle_frames_list_g and now >= next_frame_time - 0.002:
                        frame_to_show = idle_frames_list_g[state["idle_frame_idx"]]
                        state["idle_frame_idx"] = (state["idle_frame_idx"] + 1) % len(idle_frames_list_g)

            elif state["active_display_mode"] == "PLAYING_GENERATED":
                playing_cid = state["expected_unique_chunk_id_for_frames"]
                is_err = state.get(f"is_error_{playing_cid}", False)
                seg_finished = False
                
                if is_err:
                    seg_finished = now - state.get("audio_playback_start_time", now) > 0.05
                else:
                    seg_finished = not (state["current_audio_play_thread"] and state["current_audio_play_thread"].is_alive()) and not state["current_generated_segment_frames"]
                
                if seg_finished:
                    del state[f"is_error_{playing_cid}"]
                    state["active_display_mode"] = "PLAYING_IDLE"
                    last_playback_finish_time = time.perf_counter() # NEW: Set timer when segment finishes
                    
                elif not is_err and state["current_generated_segment_frames"]:
                    next_f_data, next_f_pts = state["current_generated_segment_frames"][0]
                    frame_due_at = state["audio_playback_start_time"] + next_f_pts
                    if now >= frame_due_at - 0.002:
                        frame_to_show, _ = state["current_generated_segment_frames"].pop(0)
                    next_frame_time = frame_due_at

            # --- Frame Display and Timing ---
            if frame_to_show is not None:
                cv2.imshow("MuseTalk Stream", frame_to_show)
                state["last_displayed_frame_time"] = now
            
            sleep_time = next_frame_time - time.perf_counter()
            if sleep_time > 0.001:
                time.sleep(sleep_time)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except (KeyboardInterrupt, SystemExit):
        print("\nShutdown signal received.", file=sys.stderr)
    finally:
        # (Shutdown/cleanup logic remains the same)
        print("--- Main loop ended. Initiating shutdown... ---", file=sys.stderr)
        state["shutdown_event"].set()
        sequencer_shutdown_event.set()
        try:
             raw_text_input_queue.put_nowait(("", "__SHUTDOWN_TTS_SENTINEL__", "")) 
        except queue.Full:
             pass
        try: audio_segment_pending_queue.put_nowait(("", "__SHUTDOWN_FROM_TTS__", "", None, 0))
        except queue.Full:
             pass
        try: tts_to_musetalk_queue.put_nowait({"audio_path": "__SHUTDOWN__"})
        except queue.Full:
             pass
        try: completed_segment_queue.put_nowait({'sequence_id': -1})
        except queue.Full:
             pass
        time.sleep(2)
        if os.path.exists(FFPLAY_TEMP_AUDIO_DIR):
            shutil.rmtree(FFPLAY_TEMP_AUDIO_DIR)
        cv2.destroyAllWindows()
        print("--- Cleanup complete. Exiting. ---", file=sys.stderr)
