# main.py

import asyncio
import websockets
import torch
import numpy as np
import torchaudio
import os
from collections import deque
from datetime import datetime
from pydub import AudioSegment

# --- 1. VAD Model & Setup ---
print("Loading Silero VAD model...")
model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', force_reload=False)
(get_speech_timestamps, _, read_audio, VADIterator, collect_chunks) = utils

# --- REMOVED Resampler ---
# We now assume the client sends audio at our target sample rate.
TARGET_SAMPLE_RATE = 16000
# The VAD model expects chunks of 512 samples for 16kHz audio.
VAD_CHUNK_SIZE = 512

OUTPUT_DIR = "recorded_chunks"
MERGED_DIR = "merged_sessions"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MERGED_DIR, exist_ok=True)

print("Model loaded. Ready for 16kHz audio.")


# --- 2. WebSocket Server Logic ---
async def audio_handler(websocket):
    chunk_counter = 0
    print(f"\n[INFO] Client connected from {websocket.remote_address}. Session started.")
    vad_iterator = VADIterator(model)
    history_buffer = deque(maxlen=10)
    speech_buffer = []
    is_speaking = False
    session_chunks = []
    try:
        async for message in websocket:
            if isinstance(message, bytes):
                audio_chunk_np = np.frombuffer(message, dtype=np.float32).copy()
                if audio_chunk_np.size == 0: continue

                # The incoming audio is now a tensor at 16kHz
                audio_tensor = torch.from_numpy(audio_chunk_np)

                # --- SIMPLIFIED LOGIC ---
                # No resampling needed. Process the incoming tensor directly.
                num_samples = audio_tensor.shape[0]
                offset = 0
                while offset < num_samples:
                    end_offset = offset + VAD_CHUNK_SIZE
                    if end_offset > num_samples: break

                    sub_chunk = audio_tensor[offset:end_offset]
                    history_buffer.append(sub_chunk)
                    speech_dict = vad_iterator(sub_chunk)

                    if speech_dict and 'start' in speech_dict and not is_speaking:
                        print(f"[VAD] --- SPEECH START ---")
                        is_speaking = True
                        speech_buffer.extend(list(history_buffer))

                    elif speech_dict and 'end' in speech_dict and is_speaking:
                        print(f"[VAD] --- SPEECH END ---")
                        is_speaking = False
                        chunk_counter, new_chunk_path = save_current_buffer(speech_buffer, "VAD_END", chunk_counter)
                        if new_chunk_path: session_chunks.append(new_chunk_path)
                        speech_buffer.clear()

                    if is_speaking:
                        speech_buffer.append(sub_chunk)

                    offset = end_offset

    except websockets.exceptions.ConnectionClosed as e:
        print(f"[INFO] Connection closed: {e.reason} (Code: {e.code})")
    finally:
        print("[INFO] Cleaning up connection...")
        if speech_buffer:
            print("[INFO] Saving remaining audio in buffer from unexpected disconnect.")
            _, new_chunk_path = save_current_buffer(speech_buffer, "CONN_CLOSE", chunk_counter)
            if new_chunk_path: session_chunks.append(new_chunk_path)

        merge_and_cleanup_chunks(session_chunks)
        print(f"[INFO] Client disconnected. Session finished.")


def save_current_buffer(buffer, reason, current_chunk_counter):
    if not buffer:
        return current_chunk_counter, None

    utterance_tensor = torch.cat(buffer)
    duration_s = len(utterance_tensor) / TARGET_SAMPLE_RATE
    print(f"[SAVE] Utterance captured. Reason: {reason}. Duration: {duration_s:.2f}s.")

    current_chunk_counter += 1
    filename = os.path.join(OUTPUT_DIR, f"session_chunk_{current_chunk_counter:03d}.wav")

    save_tensor = utterance_tensor.unsqueeze(0)
    torchaudio.save(
        filename,
        save_tensor,
        sample_rate=TARGET_SAMPLE_RATE,
        encoding="PCM_S",
        bits_per_sample=16
    )
    print(f"[SAVE] -> Saved temp chunk to {filename}\n")
    return current_chunk_counter, filename


def merge_and_cleanup_chunks(chunk_files):
    if not chunk_files:
        print("[MERGE] No chunks were recorded in this session.")
        return
    print(f"[MERGE] Found {len(chunk_files)} chunks to merge.")
    chunk_files.sort()
    try:
        combined = AudioSegment.from_wav(chunk_files[0])
        for chunk_file in chunk_files[1:]:
            combined += AudioSegment.from_wav(chunk_file)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        merged_filename = os.path.join(MERGED_DIR, f"session_{timestamp}.wav")
        combined.export(merged_filename, format="wav")
        print(f"[MERGE] -> Successfully merged session audio to {merged_filename}")
        # for chunk_file in chunk_files:
        #     try:
        #         os.remove(chunk_file)
        #     except OSError as e:
        #         print(f"[CLEANUP] Error deleting chunk file {chunk_file}: {e}")
        # print(f"[CLEANUP] -> Deleted {len(chunk_files)} temporary chunk files.")
    except Exception as e:
        print(f"[MERGE] An error occurred during merging/cleanup: {e}")


async def main():
    host = "localhost"
    port = 8765
    print(f"Starting WebSocket server on ws://{host}:{port}")
    async with websockets.serve(audio_handler, host, port):
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nServer shutting down.")