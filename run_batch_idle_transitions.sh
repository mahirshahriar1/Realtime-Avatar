#!/bin/bash

# RunPod MuseTalk Script - BATCH MODE WITH IDLE TRANSITIONS

# --- Core Configuration ---
SCRIPT_LOCATION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# !!! ------------------------------------------------------------------- !!!
# !!! USER ACTION REQUIRED: Verify paths & set API keys/defaults below    !!!
# !!! ------------------------------------------------------------------- !!!

# 1. MuseTalk Project Root Directory
MUSE_TALK_PROJECT_ROOT_ABS="$SCRIPT_LOCATION_DIR/MuseTalk"

# 2. Python Script (relative to MUSE_TALK_PROJECT_ROOT_ABS)
PYTHON_SCRIPT_REL_PATH_IN_MUSETALK="scripts/batch_inference_idle_transitions.py" # Assuming this is your current file

# 3. OpenAI API Key (IMPORTANT!)
# It's highly recommended to set this as a RunPod environment variable or external secret.
# If not set as an env var, uncomment and paste your key here directly:
# export OPENAI_API_KEY="sk-proj-YOUR_OPENAI_API_KEY_HERE"
# Example (if set as a RunPod environment variable, or left empty if not provided):
OPENAI_API_KEY_VAR="" 

# 4. ElevenLabs API Key (IMPORTANT!)
# It's highly recommended to set this as a RunPod environment variable or external secret.
# If not set as an env var, uncomment and paste your key here directly:
# export ELEVENLABS_API_KEY="YOUR_ELEVENLABS_API_KEY_HERE"
# Example (if set as a RunPod environment variable, or left empty if not provided):
ELEVENLABS_API_KEY_VAR="" 

# 5. ElevenLabs Default Voice and Model IDs (can be overridden in UI)
# These are the defaults the frontend will show.
export ELEVENLABS_DEFAULT_VOICE_ID="bIHbv24MWmeRgasZH58o"  # Default to "Adam"
export ELEVENLABS_DEFAULT_TTS_MODEL="eleven_multilingual_v2" # Default multilingual model

# 6. Target Avatar ID for MuseTalk (This will be the *initial* default)
TARGET_AVATAR_ID="avator_robert_2" 

# 7. Python Executable
PYTHON_EXECUTABLE="python3"

# 8. Server Port (this will be exposed)
SERVER_PORT="8080"

# !!! ------------------------------------------------------------------- !!!
# !!! End of User Action Required Section                                 !!!
# !!! ------------------------------------------------------------------- !!!

# --- Automated Section ---

# --- API Key Checks & Export ---
# Check OpenAI Key
if [ -z "$OPENAI_API_KEY_VAR" ]; then
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
    echo "!!! WARNING: OpenAI API Key is not set. OpenAI TTS will not work. !!!" >&2
    echo "!!! Please set the 'OPENAI_API_KEY' environment variable.         !!!" >&2
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
else
    export OPENAI_API_KEY="$OPENAI_API_KEY_VAR"
    echo "--- OpenAI API Key is set. ---"
fi

# Check ElevenLabs Key
if [ -z "$ELEVENLABS_API_KEY_VAR" ]; then
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
    echo "!!! WARNING: ElevenLabs API Key is not set. ElevenLabs TTS will not work. !!!" >&2
    echo "!!! Please set the 'ELEVENLABS_API_KEY' environment variable.           !!!" >&2
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" >&2
else
    export ELEVENLABS_API_KEY="$ELEVENLABS_API_KEY_VAR"
    echo "--- ElevenLabs API Key is set. ---"
fi

echo "--- Running Pre-run Checks ---"
if [ ! -d "$MUSE_TALK_PROJECT_ROOT_ABS" ]; then echo "Error: MuseTalk project root not found: $MUSE_TALK_PROJECT_ROOT_ABS" >&2; exit 1; fi
PYTHON_SCRIPT_ABS_PATH="$MUSE_TALK_PROJECT_ROOT_ABS/$PYTHON_SCRIPT_REL_PATH_IN_MUSETALK"; if [ ! -f "$PYTHON_SCRIPT_ABS_PATH" ]; then echo "Error: Python script not found at: $PYTHON_SCRIPT_ABS_PATH" >&2; exit 1; fi
if ! command -v "$PYTHON_EXECUTABLE" &> /dev/null; then echo "Error: Python executable '$PYTHON_EXECUTABLE' not found." >&2; exit 1; fi
echo "--- Pre-run Checks Passed ---"

ORIGINAL_PWD_BEFORE_CD=$(pwd)
echo "Changing working directory to MuseTalk project root: $MUSE_TALK_PROJECT_ROOT_ABS" >&2
cd "$MUSE_TALK_PROJECT_ROOT_ABS" || { echo "Error: Failed to cd into MuseTalk project root." >&2; cd "$ORIGINAL_PWD_BEFORE_CD"; exit 1; }
echo "Current working directory: $(pwd)" >&2

echo "================================================="
echo "=== 🎬 Starting BATCH Mode with IDLE TRANSITIONS ==="
echo "================================================="

PYTHON_ARGS=(
    -u "$PYTHON_SCRIPT_REL_PATH_IN_MUSETALK"
    --http-port "$SERVER_PORT"
    --avatar_id "$TARGET_AVATAR_ID" # Pass the initial default avatar ID
    --version "v15"
    --config "configs/inference/realtime.yaml"
    --whisper_dir "./models/whisper"
    --batch_size 4
    --fps 25
    --gfpgan_blend_start_y_ratio 0.45 
    --gfpgan_blend_end_y_ratio 0.55
)

"$PYTHON_EXECUTABLE" "${PYTHON_ARGS[@]}"