#!/bin/bash

# RunPod MuseTalk WebRTC Realtime Lip Sync Script
# This script is designed to run on RunPod with WebRTC streaming capabilities

# --- Core Configuration ---
SCRIPT_LOCATION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# !!! ------------------------------------------------------------------- !!!
# !!! USER ACTION REQUIRED: Verify and set these paths and names          !!!
# !!! ------------------------------------------------------------------- !!!

# 1. MuseTalk Project Root Directory
MUSE_TALK_PROJECT_ROOT_ABS="$SCRIPT_LOCATION_DIR/MuseTalk"

# 2. Python Script (relative to MUSE_TALK_PROJECT_ROOT_ABS)
PYTHON_SCRIPT_REL_PATH_IN_MUSETALK="scripts/realtime_inference_webrtc.py"

# 3. F5-TTS Reference Audio (you need to upload this to your RunPod)
TTS_REF_AUDIO_ABS_PATH="$SCRIPT_LOCATION_DIR/eng_voice.wav"

# 4. Idle Animation Video File (optional, upload to RunPod if desired)
IDLE_ANIMATION_ABS_PATH="$SCRIPT_LOCATION_DIR/robin_idle.mp4"

# 5. Target Avatar ID for MuseTalk
TARGET_AVATAR_ID="avator_1"

# 6. Python Executable
PYTHON_EXECUTABLE="python3"

# 7. WebRTC Server Port (this will be exposed)
WEBRTC_PORT="8080"

# !!! ------------------------------------------------------------------- !!!
# !!! End of User Action Required Section                                 !!!
# !!! ------------------------------------------------------------------- !!!

# --- Derived & Fixed Configuration ---
LOG_DIR="$SCRIPT_LOCATION_DIR"

# F5-TTS Model & Output Configuration
TTS_MODEL_NAME="F5TTS_v1_Base"
TEMP_AUDIO_DIR_ROOT="/tmp/musetalk_webrtc_audio"
CURRENT_RUN_AUDIO_SUBDIR="run_$$"
TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS="$TEMP_AUDIO_DIR_ROOT/$CURRENT_RUN_AUDIO_SUBDIR"
mkdir -p "$TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS"
F5_TTS_FIXED_OUTPUT_FILENAME="f5_tts_direct_output.wav"
F5_TTS_FULL_FIXED_OUTPUT_PATH="$TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS/$F5_TTS_FIXED_OUTPUT_FILENAME"

# MuseTalk Version & Configuration
MUSE_TALK_VERSION="v15"

# Named Pipe for Text Input to F5-TTS
PIPE_DIR_ROOT="/tmp/musetalk_webrtc_pipes"
CURRENT_RUN_PIPE_SUBDIR="run_$$"
PIPE_DIR="$PIPE_DIR_ROOT/$CURRENT_RUN_PIPE_SUBDIR"
mkdir -p "$PIPE_DIR"
TTS_PIPE="$PIPE_DIR/tts_text_input_pipe"

# MuseTalk script arguments
MUSETALK_CONFIG_ARG_REL_PATH="configs/inference/realtime.yaml"
MUSETALK_WHISPER_DIR_ARG_REL_PATH="./models/whisper"

# --- PIDs for cleanup ---
tts_pid=""
inference_pid=""
ORIGINAL_PWD_BEFORE_CD=""

cleanup() {
    echo "" >&2; echo "--- Running cleanup ---" >&2
    
    if [ -n "$inference_pid" ] && ps -p "$inference_pid" > /dev/null; then
        echo "Terminating Python WebRTC Script (PID: $inference_pid)..." >&2
        kill -INT "$inference_pid" 2>/dev/null;
        for _ in $(seq 1 40); do
            if ! ps -p "$inference_pid" > /dev/null; then break; fi
            sleep 0.1
        done
        if ps -p "$inference_pid" > /dev/null; then 
            echo "Python script did not terminate gracefully, sending SIGKILL to PID $inference_pid..." >&2
            kill -KILL "$inference_pid" 2>/dev/null; 
        fi
    fi

    if [ -n "$tts_pid" ] && ps -p "$tts_pid" > /dev/null; then
        echo "Terminating F5-TTS (PID: $tts_pid)..." >&2
        kill -TERM "$tts_pid" 2>/dev/null; sleep 1
        if ps -p "$tts_pid" > /dev/null; then 
            echo "F5-TTS did not terminate gracefully, sending SIGKILL to PID $tts_pid..." >&2
            kill -KILL "$tts_pid" 2>/dev/null; 
        fi
    fi

    echo "Removing pipe directory: $PIPE_DIR" >&2
    rm -rf "$PIPE_DIR"
    echo "Removing temporary audio directory: $TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS" >&2
    rm -rf "$TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS"
    
    if [ -n "$ORIGINAL_PWD_BEFORE_CD" ] && [ "$(pwd)" != "$ORIGINAL_PWD_BEFORE_CD" ]; then
        echo "Restoring original working directory to: $ORIGINAL_PWD_BEFORE_CD" >&2
        cd "$ORIGINAL_PWD_BEFORE_CD"
    fi

    echo "--- Cleanup finished ---" >&2
    stty sane
}
trap cleanup EXIT INT TERM

# --- Initial Setup for RunPod ---
echo "=== RunPod MuseTalk WebRTC Setup ==="
echo "Installing required Python packages..."

# Install additional packages needed for WebRTC
pip install flask-socketio flask-cors

echo "=== Setup Information ==="
echo "Script location: $SCRIPT_LOCATION_DIR"
echo "MuseTalk Project Root (target): $MUSE_TALK_PROJECT_ROOT_ABS"
echo "Reference Audio: $TTS_REF_AUDIO_ABS_PATH"
if [ -n "$IDLE_ANIMATION_ABS_PATH" ]; then
    echo "Idle Animation Video: $IDLE_ANIMATION_ABS_PATH"
else
    echo "Idle Animation Video: Not specified (disabled)"
fi
echo "Using Python executable: $PYTHON_EXECUTABLE"
echo "WebRTC Server will be available on port: $WEBRTC_PORT"
echo ""

# Create Named Pipe for F5-TTS text input
echo "Creating named pipe for F5-TTS text input: $TTS_PIPE..." >&2
rm -f "$TTS_PIPE"
mkfifo "$TTS_PIPE" || { echo "Error: Failed to create named pipe $TTS_PIPE" >&2; exit 1; }

# Check existence of critical paths
if [ ! -d "$MUSE_TALK_PROJECT_ROOT_ABS" ]; then
    echo "Error: MuseTalk project root directory not found: $MUSE_TALK_PROJECT_ROOT_ABS" >&2
    echo "Please verify MUSE_TALK_PROJECT_ROOT_ABS." >&2
    exit 1
fi
PYTHON_SCRIPT_ABS_PATH="$MUSE_TALK_PROJECT_ROOT_ABS/$PYTHON_SCRIPT_REL_PATH_IN_MUSETALK"
if [ ! -f "$PYTHON_SCRIPT_ABS_PATH" ]; then
    echo "Error: Python script not found at: $PYTHON_SCRIPT_ABS_PATH" >&2
    echo "Please verify PYTHON_SCRIPT_REL_PATH_IN_MUSETALK and ensure it's correct relative to $MUSE_TALK_PROJECT_ROOT_ABS." >&2
    exit 1
fi
if [ ! -f "$TTS_REF_AUDIO_ABS_PATH" ]; then
    echo "Warning: TTS Reference audio file not found: $TTS_REF_AUDIO_ABS_PATH" >&2
    echo "You may need to upload your reference audio file to RunPod." >&2
fi
if [ -n "$IDLE_ANIMATION_ABS_PATH" ] && [ ! -f "$IDLE_ANIMATION_ABS_PATH" ]; then
    echo "Warning: Idle Animation video file not found: $IDLE_ANIMATION_ABS_PATH" >&2
    echo "You may need to upload your idle animation file to RunPod or set it to an empty string to disable." >&2
fi
if ! command -v "$PYTHON_EXECUTABLE" &> /dev/null; then
    echo "Error: Python executable '$PYTHON_EXECUTABLE' not found. Please set PYTHON_EXECUTABLE correctly or ensure it's in your PATH." >&2
    exit 1
fi
if ! command -v f5-tts_infer-cli &> /dev/null; then
    echo "Error: f5-tts_infer-cli command not found. Ensure F5-TTS is installed and in your PATH." >&2
    exit 1
fi

# --- Change to MuseTalk Directory ---
ORIGINAL_PWD_BEFORE_CD=$(pwd)
echo "Changing working directory to MuseTalk project root: $MUSE_TALK_PROJECT_ROOT_ABS" >&2
cd "$MUSE_TALK_PROJECT_ROOT_ABS" || {
    echo "Error: Failed to cd into MuseTalk project root: $MUSE_TALK_PROJECT_ROOT_ABS." >&2
    cd "$ORIGINAL_PWD_BEFORE_CD"
    exit 1;
}
echo "Current working directory: $(pwd)" >&2

# --- Launch Services ---

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128"
echo "PYTORCH_CUDA_ALLOC_CONF set to: $PYTORCH_CUDA_ALLOC_CONF" >&2

# Launch F5-TTS
echo "Launching F5-TTS..." >&2
echo "  - Model: $TTS_MODEL_NAME" >&2
echo "  - Reading text from (absolute): $TTS_PIPE" >&2
echo "  - Reference audio (absolute): $TTS_REF_AUDIO_ABS_PATH" >&2
echo "  - Saving audio to (absolute): $F5_TTS_FULL_FIXED_OUTPUT_PATH" >&2
(
    f5-tts_infer-cli \
        --model "$TTS_MODEL_NAME" \
        --ref_audio "$TTS_REF_AUDIO_ABS_PATH" \
        --ref_text "" \
        --device cuda:0 \
        -o "$TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS" \
        -w "$F5_TTS_FIXED_OUTPUT_FILENAME" \
        --persistent \
        < "$TTS_PIPE" \
        > "$LOG_DIR/f5tts_process.log" 2>&1
) &
tts_pid=$!
echo "F5-TTS Process (PID: $tts_pid) launched. Log: $LOG_DIR/f5tts_process.log" >&2
echo "Waiting for F5-TTS to initialize (approx. 10 seconds)..." >&2
sleep 10

# Prepare Python arguments
PYTHON_ARGS=(
    -u "$PYTHON_SCRIPT_REL_PATH_IN_MUSETALK"
    --tts-pipe "$TTS_PIPE"
    --tts-output-dir "$TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS"
    --http-port "$WEBRTC_PORT"
    --avatar_id "$TARGET_AVATAR_ID"
    --version "$MUSE_TALK_VERSION"
    --config "$MUSETALK_CONFIG_ARG_REL_PATH"
    --whisper_dir "$MUSETALK_WHISPER_DIR_ARG_REL_PATH"
    --batch_size 8
    --fps 25
)

# Add idle animation path if specified
if [ -n "$IDLE_ANIMATION_ABS_PATH" ]; then
    PYTHON_ARGS+=(--idle-animation-path "$IDLE_ANIMATION_ABS_PATH")
fi

# Launch Python MuseTalk WebRTC Script
echo "Launching Python MuseTalk WebRTC Script ('$PYTHON_SCRIPT_REL_PATH_IN_MUSETALK' from '$(pwd)')..." >&2
"$PYTHON_EXECUTABLE" "${PYTHON_ARGS[@]}" \
    > "$LOG_DIR/musetalk_webrtc_process.log" 2>&1 &
inference_pid=$!
echo "Python WebRTC Script (PID: $inference_pid) launched. Log: $LOG_DIR/musetalk_webrtc_process.log" >&2
echo "Waiting for Python script to initialize (models, WebRTC server - approx. 30 seconds)..." >&2
sleep 30

# Check if processes started
processes_ok=true
if ! ps -p "$tts_pid" > /dev/null; then echo "Error: F5-TTS process (PID: $tts_pid) failed or exited. Check $LOG_DIR/f5tts_process.log" >&2; processes_ok=false; fi
if ! ps -p "$inference_pid" > /dev/null; then echo "Error: Python WebRTC Script (PID: $inference_pid) failed or exited. Check $LOG_DIR/musetalk_webrtc_process.log" >&2; processes_ok=false; fi

if [ "$processes_ok" = false ]; then
    echo "One or more critical processes failed to start. Initiating cleanup and exit." >&2
    exit 1
fi

echo ""
echo "=== 🎉 RunPod MuseTalk WebRTC Server Successfully Started! ==="
echo ""
echo "📍 IMPORTANT: Access your WebRTC stream at:"
echo "   🌐 https://YOUR_RUNPOD_ID-${WEBRTC_PORT}.proxy.runpod.net/"
echo ""
echo "📋 Server Details:"
echo "  🔗 WebRTC Server: Running on port $WEBRTC_PORT"
echo "  🎭 Avatar ID: $TARGET_AVATAR_ID"
echo "  🎬 MuseTalk Version: $MUSE_TALK_VERSION"
echo "  🎙️  F5-TTS: Active and listening"
if [ -n "$IDLE_ANIMATION_ABS_PATH" ]; then
    echo "  🎪 Idle Animation: Enabled"
else
    echo "  🎪 Idle Animation: Disabled"
fi
echo ""
echo "📡 API Endpoints:"
echo "  - Main Interface: https://YOUR_RUNPOD_ID-${WEBRTC_PORT}.proxy.runpod.net/"
echo "  - Text Input API: https://YOUR_RUNPOD_ID-${WEBRTC_PORT}.proxy.runpod.net/api/receive-chunk"
echo ""
echo "🔧 RunPod Configuration:"
echo "  ⚠️  REQUIRED: Expose HTTP Port $WEBRTC_PORT in your RunPod settings"
echo "  📊 Logs: $LOG_DIR/musetalk_webrtc_process.log"
echo "  📊 F5-TTS Logs: $LOG_DIR/f5tts_process.log"
echo ""
echo "💡 Usage:"
echo "  1. Open the URL above in your browser"
echo "  2. Type text in the input field"
echo "  3. Click 'Send' to see the avatar speak!"
echo "  4. Use demo buttons for quick testing"
echo ""
echo "🚨 To stop: Press Ctrl+C in this terminal"
echo "================================================================"
echo ""

wait -n $inference_pid $tts_pid
exit_status=$?

echo ""
echo "A background process (Python WebRTC or F5-TTS) exited with status $exit_status." >&2
echo "Initiating shutdown of other services..." >&2
exit $exit_status
