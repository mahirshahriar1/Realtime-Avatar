#!/bin/bash

# --- Core Configuration ---
SCRIPT_LOCATION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" # Directory where this .sh script is located (e.g., /workspace)

# !!! ------------------------------------------------------------------- !!!
# !!! USER ACTION REQUIRED: Verify and set these paths and names          !!!
# !!! ------------------------------------------------------------------- !!!

# 1. MuseTalk Project Root Directory
#    This is the ABSOLUTE path to your MuseTalk project folder.
#    Default assumes 'MuseTalk' is a subdirectory of where this script is located.
#    Example: If this script is in /workspace, it defaults to /workspace/MuseTalk.
MUSE_TALK_PROJECT_ROOT_ABS="$SCRIPT_LOCATION_DIR/MuseTalk" # <<< VERIFY. If your MuseTalk dir is elsewhere, change this.

# 2. Python Script (relative to MUSE_TALK_PROJECT_ROOT_ABS)
#    Path to your local inference script WITHIN the MuseTalk project.
#    Example: "scripts/realtime_inference_local.py"
PYTHON_SCRIPT_REL_PATH_IN_MUSETALK="scripts/realtime_inference_local_mt.py" # <<< Adjust if different name/path within MuseTalk

# 3. F5-TTS Reference Audio
#    ABSOLUTE path to your reference audio file for F5-TTS.
#    Default assumes 'robin.mp3' is in the same directory as this script.
#    Example: If this script is in /workspace, it defaults to /workspace/robin.mp3.
TTS_REF_AUDIO_ABS_PATH="$SCRIPT_LOCATION_DIR/eng_voice.wav" # <<< ADJUST if robin.mp3 is elsewhere or named differently.

# 4. Idle Animation Video File
#    ABSOLUTE path to your idle animation MP4 file (e.g., idle_animation.mp4).
#    Default assumes 'idle_animation.mp4' is in the same directory as this script.
#    Example: If this script is in /workspace, it defaults to /workspace/idle_animation.mp4.
#    If you don't want an idle animation, set this to an empty string: IDLE_ANIMATION_ABS_PATH=""
IDLE_ANIMATION_ABS_PATH="$SCRIPT_LOCATION_DIR/robin_idle.mp4" # <<< SET THE ABSOLUTE PATH to your idle animation.

# 5. Target Avatar ID for MuseTalk
TARGET_AVATAR_ID="avator_1" # <<< SET YOUR AVATAR ID

# 6. Python Executable (if not 'python3' or if it's in a specific venv not auto-activated)
#    Default is 'python3'. If you need a specific path (e.g., from a venv's bin), set it here.
#    Example: PYTHON_EXECUTABLE="/path/to/your/venv/bin/python"
PYTHON_EXECUTABLE="python3" # <<< ADJUST if needed

# !!! ------------------------------------------------------------------- !!!
# !!! End of User Action Required Section                                 !!!
# !!! ------------------------------------------------------------------- !!!

# --- Derived & Fixed Configuration ---
# Log files will be saved where this script is located (e.g., /workspace).
LOG_DIR="$SCRIPT_LOCATION_DIR"

# F5-TTS Model & Output Configuration
TTS_MODEL_NAME="F5TTS_v1_Base"
TEMP_AUDIO_DIR_ROOT="/tmp/musetalk_local_audio"
CURRENT_RUN_AUDIO_SUBDIR="run_$$"
TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS="$TEMP_AUDIO_DIR_ROOT/$CURRENT_RUN_AUDIO_SUBDIR"
mkdir -p "$TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS"
F5_TTS_FIXED_OUTPUT_FILENAME="f5_tts_direct_output.wav"
F5_TTS_FULL_FIXED_OUTPUT_PATH="$TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS/$F5_TTS_FIXED_OUTPUT_FILENAME"

# MuseTalk Version & Python Server Port
MUSE_TALK_VERSION="v15" # Or "v1"
PYTHON_HTTP_PORT="5000"

# Named Pipe for Text Input to F5-TTS
PIPE_DIR_ROOT="/tmp/musetalk_local_pipes"
CURRENT_RUN_PIPE_SUBDIR="run_$$"
PIPE_DIR="$PIPE_DIR_ROOT/$CURRENT_RUN_PIPE_SUBDIR"
mkdir -p "$PIPE_DIR"
TTS_PIPE="$PIPE_DIR/tts_text_input_pipe"

# MuseTalk script arguments (relative to MUSE_TALK_PROJECT_ROOT_ABS after cd)
MUSETALK_CONFIG_ARG_REL_PATH="configs/inference/realtime.yaml"
MUSETALK_WHISPER_DIR_ARG_REL_PATH="./models/whisper" # Or "models/whisper"

# --- PIDs for cleanup ---
tts_pid=""
inference_pid=""
ORIGINAL_PWD_BEFORE_CD=""

cleanup() {
    echo "" >&2; echo "--- Running cleanup ---" >&2
    
    if [ -n "$inference_pid" ] && ps -p "$inference_pid" > /dev/null; then
        echo "Terminating Python Inference Script (PID: $inference_pid)..." >&2
        kill -INT "$inference_pid" 2>/dev/null;
        for _ in $(seq 1 40); do # Wait up to 4 seconds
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

# --- Preparations ---
echo "Script location: $SCRIPT_LOCATION_DIR"
echo "MuseTalk Project Root (target): $MUSE_TALK_PROJECT_ROOT_ABS"
echo "Reference Audio: $TTS_REF_AUDIO_ABS_PATH"
if [ -n "$IDLE_ANIMATION_ABS_PATH" ]; then
    echo "Idle Animation Video: $IDLE_ANIMATION_ABS_PATH"
else
    echo "Idle Animation Video: Not specified (disabled)"
fi
echo "Using Python executable: $PYTHON_EXECUTABLE"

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
    echo "Error: TTS Reference audio file not found: $TTS_REF_AUDIO_ABS_PATH" >&2
    echo "Please verify TTS_REF_AUDIO_ABS_PATH." >&2
    exit 1
fi
if [ -n "$IDLE_ANIMATION_ABS_PATH" ] && [ ! -f "$IDLE_ANIMATION_ABS_PATH" ]; then
    echo "Error: Idle Animation video file not found: $IDLE_ANIMATION_ABS_PATH" >&2
    echo "Please verify IDLE_ANIMATION_ABS_PATH or set it to an empty string to disable." >&2
    exit 1
fi
if ! command -v "$PYTHON_EXECUTABLE" &> /dev/null; then
    echo "Error: Python executable '$PYTHON_EXECUTABLE' not found. Please set PYTHON_EXECUTABLE correctly or ensure it's in your PATH." >&2
    exit 1
fi
if ! command -v f5-tts_infer-cli &> /dev/null; then
    echo "Error: f5-tts_infer-cli command not found. Ensure F5-TTS is installed and in your PATH (or your Python environment is active)." >&2
    exit 1
fi


# --- Change to MuseTalk Directory ---
ORIGINAL_PWD_BEFORE_CD=$(pwd)
echo "Changing working directory to MuseTalk project root: $MUSE_TALK_PROJECT_ROOT_ABS" >&2
cd "$MUSE_TALK_PROJECT_ROOT_ABS" || {
    echo "Error: Failed to cd into MuseTalk project root: $MUSE_TALK_PROJECT_ROOT_ABS." >&2
    cd "$ORIGINAL_PWD_BEFORE_CD" # Attempt to go back
    exit 1;
}
echo "Current working directory: $(pwd)" >&2


# --- Launch Services ---

export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128" # Adjust as needed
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
    # --fixed-tts-output-path "$F5_TTS_FULL_FIXED_OUTPUT_PATH"
    --tts-output-dir "$TTS_OUTPUT_DIR_FOR_PYTHON_AND_F5TTS"
    --http-port "$PYTHON_HTTP_PORT"
    --avatar_id "$TARGET_AVATAR_ID"
    --version "$MUSE_TALK_VERSION"
    --config "$MUSETALK_CONFIG_ARG_REL_PATH"
    --whisper_dir "$MUSETALK_WHISPER_DIR_ARG_REL_PATH"
    --batch_size 8
    --fps 25
)

# Add idle animation path if specified
# The Python script resolves this: absolute paths are used as-is,
# relative paths are resolved relative to the MuseTalk project root.
if [ -n "$IDLE_ANIMATION_ABS_PATH" ]; then
    PYTHON_ARGS+=(--idle-animation-path "$IDLE_ANIMATION_ABS_PATH")
fi

# Launch Python MuseTalk Local Inference Script
echo "Launching Python Local MuseTalk Inference Script ('$PYTHON_SCRIPT_REL_PATH_IN_MUSETALK' from '$(pwd)')..." >&2
"$PYTHON_EXECUTABLE" "${PYTHON_ARGS[@]}" \
    > "$LOG_DIR/musetalk_inference_process.log" 2>&1 &
inference_pid=$!
echo "Python Inference Script (PID: $inference_pid) launched. Log: $LOG_DIR/musetalk_inference_process.log" >&2
echo "Waiting for Python script to initialize (models, Flask server - approx. 30 seconds)..." >&2
sleep 30

# Check if processes started
processes_ok=true
if ! ps -p "$tts_pid" > /dev/null; then echo "Error: F5-TTS process (PID: $tts_pid) failed or exited. Check $LOG_DIR/f5tts_process.log" >&2; processes_ok=false; fi
if ! ps -p "$inference_pid" > /dev/null; then echo "Error: Python Inference Script (PID: $inference_pid) failed or exited. Check $LOG_DIR/musetalk_inference_process.log" >&2; processes_ok=false; fi

if [ "$processes_ok" = false ]; then
    echo "One or more critical processes failed to start. Initiating cleanup and exit." >&2
    exit 1
fi

echo ""
echo "--- All services launched ---"
echo "  Script ran from: $SCRIPT_LOCATION_DIR"
echo "  MuseTalk Project Root used: $MUSE_TALK_PROJECT_ROOT_ABS"
echo "  Python Inference Server (MuseTalk) running from $(pwd)"
echo "    - Input via named pipe: $TTS_PIPE"
echo "    - HTTP endpoint for chunks (if Python script implements it): http://localhost:$PYTHON_HTTP_PORT/api/receive-chunk"
echo "  F5-TTS running, listening on the pipe."
if [ -n "$IDLE_ANIMATION_ABS_PATH" ]; then
    echo "  Idle animation: Enabled ($IDLE_ANIMATION_ABS_PATH)"
else
    echo "  Idle animation: Disabled"
fi
echo "  OpenCV window for MuseTalk stream should appear after 'Begin' text (or similar trigger) is processed."
echo "--- Logs are being saved in: $LOG_DIR ---"
echo "--- Press Ctrl+C in this terminal to stop all processes. ---"
echo ""

wait -n $inference_pid $tts_pid
exit_status=$?

echo ""
echo "A background process (Python Inference or F5-TTS) exited with status $exit_status." >&2
echo "Initiating shutdown of other services..." >&2
exit $exit_status
