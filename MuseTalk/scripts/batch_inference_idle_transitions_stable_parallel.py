import sys
import os
import threading
import subprocess
import requests 

# For secure_filename
from werkzeug.utils import secure_filename 

# --- Add MuseTalk project root to Python path ---
script_dir = os.path.dirname(os.path.abspath(__file__))
musetalk_root_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
if musetalk_root_dir not in sys.path:
    print(f"Adding project root {musetalk_root_dir} to sys.path", file=sys.stderr)
    sys.path.insert(0, musetalk_root_dir)

# --- All Imports ---
import traceback
import argparse
import shutil
import pickle
import glob
import gc
import uuid
import copy
import cv2
import numpy as np
import torch
from tqdm import tqdm
from omegaconf import OmegaConf
from transformers import WhisperModel
from flask import Flask, request, jsonify, render_template_string, send_file, after_this_request
import math
import time
from openai import OpenAI

from elevenlabs.client import ElevenLabs
from elevenlabs import VoiceSettings

# --- TTS Client Initialization ---
eleven_api_key = os.getenv("ELEVENLABS_API_KEY") 
if not eleven_api_key:
    print("WARNING: ELEVENLABS_API_KEY environment variable not set. ElevenLabs TTS will be unavailable.", file=sys.stderr)
    eleven_client = ElevenLabs(api_key="DUMMY_API_KEY_IF_NOT_SET") 
    eleven_api_key = "DUMMY_API_KEY_IF_NOT_SET"
else:
    eleven_client = ElevenLabs(api_key=eleven_api_key)

ELEVENLABS_DEFAULT_VOICE_ID = os.getenv("ELEVENLABS_DEFAULT_VOICE_ID", "bIHbv24MWmeRgasZH58o")
ELEVENLABS_DEFAULT_TTS_MODEL = os.getenv("ELEVENLABS_DEFAULT_TTS_MODEL", "eleven_multilingual_v2")
ELEVENLABS_OUTPUT_FORMAT = os.getenv("ELEVENLABS_OUTPUT_FORMAT", "mp3_44100_128")

OPENAI_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]
OPENAI_DEFAULT_VOICE = "echo"

# --- MuseTalk Imports ---
from musetalk.utils.utils import datagen
from musetalk.utils.preprocessing import read_imgs
from musetalk.utils.blending import get_image_blending
from musetalk.utils.utils import load_all_model
from musetalk.utils.audio_processor import AudioProcessor

# --- NEW: Idle Animation Configuration ---
IDLE_START_SECONDS = 2.0
IDLE_END_SECONDS = 2.0
TRANSITION_FRAMES = 5  # Number of frames for the blend

# --- Global Models & Variables ---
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
openai_client_g: OpenAI = None
openai_available_g: bool = False

# --- Job Management ---
job_queue = {}
job_lock = threading.Lock()

# --- GFPGAN Configuration ---
GFPGAN_PYTHON_PATH = "/workspace/anaconda3/envs/gfpgan/bin/python" # Ensure this path is correct for your environment
GFPGAN_SCRIPT_PATH = "/workspace/gfpgan_processor.py" # This is the script we just modified
ENABLE_GFPGAN_ENHANCEMENT = False # Set to True to enable by default, or control via checkbox
NUM_GFPGAN_PROCESSES = int(os.getenv("NUM_GFPGAN_PROCESSES", 8)) # Default to 4, can be overridden by env var

UPLOAD_FOLDER = '/tmp/flask_uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Define available avatars
AVATAR_OPTIONS = {
    "Robert 0": "avator_robert_0",
    "Robert 1": "avator_robert_1",
    "Robert 2": "avator_robert_2",
    "Robin": "avator_1"
}

# --- NEW: Avatar to Idle Animation Mapping ---
AVATAR_IDLE_MAP = {
    "avator_robert_2": "avator_robert_idle",
    # Add future mappings here, e.g., "avator_1": "avator_robin_idle"
}

avatar_lock = threading.Lock()

# In your new python script, this will be the value for the BATCH_MODE_HTML variable.
BATCH_MODE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Batch Generation</title>
    <style>
        :root {
            --bg-color: #121212;
            --panel-bg: #1e1e1e;
            --text-color: #e0e0e0;
            --accent-color: #bb86fc; /* Purple */
            --secondary-accent: #03dac6; /* Teal */
            --border-color: #333;
            --input-bg: #2c2c2c;
            --input-border: #444;
            --disabled-color: #444;
            --label-color: #a0a0a0;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            margin: 0;
            padding: 1rem;
            box-sizing: border-box; /* Include padding in element's total width and height */
        }

        .main-container {
            background-color: var(--panel-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            box-shadow: 0 8px 30px rgba(0,0,0,0.5);
            padding: 2rem;
            width: 100%;
            max-width: 1200px; /* Limit overall width on large screens */
            display: flex;
            flex-direction: column; /* Default to column for mobile */
            gap: 2rem; /* Spacing between panels */
            box-sizing: border-box;
        }

        h1, h2 {
            color: var(--accent-color);
            margin-bottom: 0.5rem;
            text-align: center;
        }

        p {
            color: #a0a0a0;
            margin-top: 0;
            margin-bottom: 2rem;
            text-align: center;
        }

        .controls-panel, .results-panel {
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            flex: 1; /* Allow panels to grow */
        }

        .controls-panel {
            order: 2; /* On mobile, controls panel below results initially */
        }
        .results-panel {
            order: 1; /* On mobile, results panel above controls initially */
        }

        /* --- Mode selection buttons (general for toggles) --- */
        .mode-selection {
            display: flex;
            gap: 1rem;
            margin-bottom: 1.5rem;
            justify-content: center; /* Center buttons on mobile */
            flex-wrap: wrap; /* Allow buttons to wrap on smaller screens */
        }
        .mode-button {
            flex-grow: 1; /* Allow buttons to expand */
            background: #3a3a3a;
            color: var(--text-color);
            border: 1px solid var(--input-border);
            padding: 0.75rem 1.5rem;
            border-radius: 8px;
            cursor: pointer;
            font-size: 1rem;
            transition: background-color 0.3s ease, border-color 0.3s ease;
            white-space: nowrap; /* Prevent text wrapping inside buttons */
        }
        .mode-button:hover:not(.active) {
            background-color: #4a4a4a;
            border-color: #666;
        }
        .mode-button.active {
            background: var(--accent-color);
            color: white;
            border-color: var(--accent-color);
            font-weight: bold;
            box-shadow: 0 2px 8px rgba(var(--accent-color), 0.3);
        }

        /* Group for labels and their controls */
        .input-group {
            margin-bottom: 1rem;
        }
        .input-group label {
            display: block;
            font-size: 0.9rem;
            color: var(--label-color);
            margin-bottom: 0.5rem;
        }
        .input-group input[type="text"],
        .input-group select { /* Apply select styling here too */
            width: 100%;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            border: 1px solid var(--input-border);
            background-color: var(--input-bg);
            color: var(--text-color);
            font-size: 1rem;
            box-sizing: border-box;
            transition: border-color 0.3s ease, box-shadow 0.3s ease;
            cursor: pointer; /* For select elements */
            -webkit-appearance: none; /* Remove default arrow for select */
            -moz-appearance: none;
            appearance: none;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24' fill='none' stroke='%23e0e0e0' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: right 1rem center;
            background-size: 1.2em;
        }
        .input-group input[type="text"]:focus,
        .input-group select:focus {
            outline: none;
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(187, 134, 252, 0.5);
        }

        /* --- Avatar Selection --- */
        .avatar-selection { 
            display: flex; 
            flex-direction: column; 
            align-items: center; 
            gap: 0.5rem;
            margin-bottom: 1rem;
        }
        .avatar-selection label { 
            font-size: 1rem; 
            color: var(--label-color); 
            margin-bottom: 0.5rem; 
        }
        .avatar-selection select {
            width: 100%;
            max-width: 250px; /* Slightly wider for better text fit */
            padding: 0.75rem 1rem;
            border-radius: 8px;
            border: 1px solid var(--input-border);
            background-color: var(--input-bg);
            color: var(--text-color);
            font-size: 1rem;
            cursor: pointer;
            -webkit-appearance: none;
            -moz-appearance: none;
            appearance: none;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='24' height='24' viewBox='0 0 24 24' fill='none' stroke='%23e0e0e0' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'%3E%3C/polyline%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: right 1rem center;
            background-size: 1.2em;
            transition: border-color 0.3s ease, box-shadow 0.3s ease;
        }
        .avatar-selection select:focus { 
            outline: none; 
            border-color: var(--accent-color); 
            box-shadow: 0 0 0 3px rgba(187, 134, 252, 0.5); 
        }
        #avatar-status { 
            font-size: 0.9rem; 
            color: var(--label-color); 
            min-height: 18px; 
            margin-top: 0.5rem; 
            text-align: center;
        }
        
        /* --- NEW: Idle Animation Checkbox --- */
        #idle-animation-group {
            background-color: rgba(0,0,0,0.2);
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid var(--border-color);
        }
        .checkbox-wrapper {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }
        .checkbox-wrapper input[type="checkbox"] {
            -webkit-appearance: none;
            appearance: none;
            background-color: var(--input-bg);
            margin: 0;
            font: inherit;
            color: currentColor;
            width: 1.25em;
            height: 1.25em;
            border: 1px solid var(--input-border);
            border-radius: 0.25em;
            transform: translateY(-0.075em);
            display: grid;
            place-content: center;
            cursor: pointer;
        }
        .checkbox-wrapper input[type="checkbox"]::before {
            content: "";
            width: 0.75em;
            height: 0.75em;
            transform: scale(0);
            transition: 120ms transform ease-in-out;
            box-shadow: inset 1em 1em var(--accent-color);
            transform-origin: bottom left;
            clip-path: polygon(14% 44%, 0 65%, 50% 100%, 100% 16%, 80% 0%, 43% 62%);
        }
        .checkbox-wrapper input[type="checkbox"]:checked::before {
            transform: scale(1);
        }
        .checkbox-wrapper input[type="checkbox"]:focus {
            outline: 2px solid var(--accent-color);
            outline-offset: 2px;
        }
        .checkbox-wrapper input[type="checkbox"]:disabled {
            background-color: #333;
            border-color: #555;
            cursor: not-allowed;
            opacity: 0.6;
        }
        .checkbox-wrapper label {
            font-size: 1rem;
            color: var(--text-color);
            cursor: pointer;
            margin: 0;
        }
        #idle-animation-group small {
            display: block;
            font-size: 0.8rem;
            color: var(--label-color);
            margin-top: 0.5rem;
            padding-left: 2rem; /* Align with label text */
        }
        
        textarea { 
            width: 100%; 
            height: 120px; /* Slightly smaller to fit better */
            background-color: var(--input-bg); 
            color: var(--text-color); 
            border: 1px solid var(--input-border); 
            border-radius: 8px; 
            padding: 1rem; 
            font-size: 1rem; 
            resize: vertical; 
            box-sizing: border-box; 
            transition: border-color 0.3s ease, box-shadow 0.3s ease;
        }
        textarea:focus {
            outline: none;
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(187, 134, 252, 0.5);
        }

        /* Audio input styling */
        input[type="file"] {
            width: 100%;
            padding: 0.75rem;
            border-radius: 8px;
            border: 1px solid var(--input-border);
            background-color: var(--input-bg);
            color: var(--text-color);
            font-size: 1rem;
            box-sizing: border-box;
            cursor: pointer;
            transition: border-color 0.3s ease, box-shadow 0.3s ease;
        }
        input[type="file"]::-webkit-file-upload-button {
            background-color: var(--accent-color);
            color: white;
            padding: 0.5rem 1rem;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            margin-right: 1rem;
            transition: background-color 0.3s ease;
        }
        input[type="file"]::-webkit-file-upload-button:hover {
            background-color: #8a2be2;
        }
        input[type="file"]:focus {
            outline: none;
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(187, 134, 252, 0.5);
        }

        button, .download-button { 
            background: linear-gradient(135deg, var(--accent-color), #8a2be2); /* Slightly darker purple for contrast */
            color: white; 
            border: none; 
            padding: 1rem 2rem; 
            font-size: 1.1rem; 
            font-weight: bold; 
            border-radius: 8px; 
            cursor: pointer; 
            margin-top: 1.5rem; 
            transition: all 0.3s ease; 
            display: inline-flex; 
            align-items: center; 
            justify-content: center; 
            gap: 0.5rem;
            text-decoration: none; /* For download button */
            width: 100%; /* Full width within its panel */
            box-sizing: border-box;
        }
        .download-button { 
            background: linear-gradient(135deg, var(--secondary-accent), #00796b); /* Teal gradient */
            margin-top: 1rem; 
        }
        button:hover:not(:disabled), .download-button:hover { 
            transform: translateY(-2px); 
            box-shadow: 0 5px 15px rgba(var(--accent-color), 0.4); 
        }
        button:disabled, .download-button:disabled { 
            background: var(--disabled-color); 
            cursor: not-allowed; 
            opacity: 0.7; 
            box-shadow: none;
            transform: none;
        }

        #spinner { 
            display: none; 
            border: 4px solid #f3f3f3; 
            border-top: 4px solid var(--accent-color); 
            border-radius: 50%; 
            width: 24px; 
            height: 24px; 
            animation: spin 1s linear infinite; 
        }
        #status { 
            margin-top: 1rem; /* Adjust margin */
            color: var(--label-color); 
            font-style: italic; 
            min-height: 24px; 
            text-align: center;
        }
        
        #eta-display { /* NEW: ETA display styling */
            margin-top: 0.5rem;
            color: var(--accent-color);
            font-weight: bold;
            min-height: 24px;
            text-align: center;
            display: none; /* Hidden by default */
        }

        #results-container { 
            display: none; /* Hide until video is generated */
            flex-direction: column; /* Stack video and download button */
            align-items: center;
            gap: 1rem;
            width: 100%;
        }
        video { 
            width: 100%; 
            height: auto;
            border-radius: 8px; 
            border: 1px solid var(--input-border); 
            background-color: #000; 
        }

        @keyframes spin { 
            0% { transform: rotate(0deg); } 
            100% { transform: rotate(360deg); } 
        }

        /* --- Desktop / Tablet Layout --- */
        @media (min-width: 768px) {
            .main-container {
                flex-direction: row; /* Side-by-side layout */
                align-items: flex-start; /* Align content to the top */
                padding: 3rem; /* More padding for larger screens */
            }

            .controls-panel {
                order: 1; /* Controls panel on left */
                max-width: 45%; /* Give more space to video */
            }
            .results-panel {
                order: 2; /* Results panel on right */
                max-width: 55%;
            }
            
            h1, p { text-align: left; } /* Align text left in controls panel */
            h2 { text-align: center; } /* Keep result heading centered */

            .avatar-selection { 
                align-items: flex-start; 
            }
            .avatar-selection select {
                max-width: 100%; /* Allow select to fill its container */
            }
            
            #idle-animation-group {
                align-self: flex-start;
            }

            button, .download-button {
                width: auto; /* Allow buttons to size based on content */
                align-self: flex-start; /* Align buttons to the left */
            }
            .download-button {
                align-self: center; /* Center download button in video panel */
            }

            #status, #eta-display { text-align: left; } /* NEW: Align ETA left too */

            .mode-selection {
                justify-content: flex-start; /* Align buttons left on desktop */
            }
            .mode-button {
                flex-grow: 0; /* Don't force grow on desktop */
                min-width: 150px; /* Give a minimum width */
            }
            .tts-provider-selection .mode-button {
                min-width: unset; /* Allow TTS buttons to be smaller */
            }
        }
    </style>
</head>
<body>
    <div class="main-container">
        <div class="controls-panel">
            <h1>Batch Generation</h1>
            <p>Generate lifelike avatar videos from text or audio.</p>

            <div class="avatar-selection">
                <label for="avatar-select">Select Avatar:</label>
                <select id="avatar-select">
                    {% for name, avatar_id in avatar_options.items() %}
                        <option value="{{ avatar_id }}" {% if avatar_id == initial_avatar_id %}selected{% endif %}>{{ name }}</option>
                    {% endfor %}
                </select>
                <div id="avatar-status"></div>
            </div>
            
            <!-- NEW: Idle Animation Checkbox Section -->
            <div class="input-group" id="idle-animation-group">
                <div class="checkbox-wrapper">
                    <input type="checkbox" id="use-idle-animation-checkbox" name="use_idle_animation">
                    <label for="use-idle-animation-checkbox">Add Idle Animation</label>
                </div>
                <small>Adds a natural animation at the start and end of the video.</small>

                <!-- NEW: Idle animation tuning controls -->
                <div style="display:flex; gap:0.75rem; margin-top:0.75rem; flex-wrap:wrap;">
                    <div style="flex:1; min-width:160px;">
                        <label for="idle-start-seconds" style="font-size:0.85rem; color: var(--label-color);">Start duration (s)</label>
                        <input type="number" id="idle-start-seconds" min="0" step="0.1" value="{{ idle_start_default }}" style="width:100%; padding:0.5rem; border-radius:8px; border:1px solid var(--input-border); background:var(--input-bg); color:var(--text-color);" />
                    </div>
                    <div style="flex:1; min-width:160px;">
                        <label for="idle-end-seconds" style="font-size:0.85rem; color: var(--label-color);">End duration (s)</label>
                        <input type="number" id="idle-end-seconds" min="0" step="0.1" value="{{ idle_end_default }}" style="width:100%; padding:0.5rem; border-radius:8px; border:1px solid var(--input-border); background:var(--input-bg); color:var(--text-color);" />
                    </div>
                    <div style="flex:1; min-width:160px;">
                        <label for="idle-transition-frames" style="font-size:0.85rem; color: var(--label-color);">Transition frames</label>
                        <input type="number" id="idle-transition-frames" min="0" step="1" value="{{ idle_transition_default }}" style="width:100%; padding:0.5rem; border-radius:8px; border:1px solid var(--input-border); background:var(--input-bg); color:var(--text-color);" />
                    </div>
                </div>
            </div>

            <!-- NEW: GFPGAN Toggle -->
            <div class="input-group" id="gfpgan-group">
                <div class="checkbox-wrapper">
                    <input type="checkbox" id="enable-gfpgan-checkbox" name="enable_gfpgan" {% if enable_gfpgan_default %}checked{% endif %}>
                    <label for="enable-gfpgan-checkbox">Enhance faces (GFPGAN)</label>
                </div>
                <small>Improves facial details using GFPGAN. Disable if you don't need it or if enhancement fails.</small>
            </div>


            <div class="mode-selection">
                <button id="mode-text" class="mode-button active">Text to Video</button>
                <button id="mode-audio" class="mode-button">Audio to Video</button>
            </div>
            
            <form id="generation-form">
                <div id="text-input-panel">
                    <div class="tts-provider-selection input-group">
                        <label>Text-to-Speech Provider:</label>
                        <div class="mode-selection">
                            <button type="button" id="tts-openai" class="mode-button {% if not openai_available %}disabled{% endif %}" data-provider="openai" {% if not openai_available %}disabled{% endif %}>OpenAI TTS</button>
                            <button type="button" id="tts-elevenlabs" class="mode-button {% if not elevenlabs_available %}disabled{% endif %}" data-provider="elevenlabs" {% if not elevenlabs_available %}disabled{% endif %}>ElevenLabs TTS</button>
                        </div>
                    </div>
                    
                    <div id="openai-settings" style="display:none; margin-top: 1rem;">
                        <div class="input-group">
                            <label for="openai-voice-select">OpenAI Voice:</label>
                            <select id="openai-voice-select" name="openai_voice">
                                {% for voice in openai_voices %}
                                    <option value="{{ voice }}" {% if voice == openai_default_voice %}selected{% endif %}>{{ voice | capitalize }}</option>
                                {% endfor %}
                            </select>
                        </div>
                    </div>

                    <div id="elevenlabs-settings" style="display:none; margin-top: 1rem;">
                        <div class="input-group">
                            <label for="elevenlabs-voice-id">ElevenLabs Voice ID:</label>
                            <input type="text" id="elevenlabs-voice-id" name="elevenlabs_voice_id" placeholder="e.g., bIHbv24MWmeRgasZH58o (Adam)" value="{{ elevenlabs_default_voice_id }}">
                        </div>
                        <div class="input-group">
                            <label for="elevenlabs-model-id">ElevenLabs Model ID:</label>
                            <input type="text" id="elevenlabs-model-id" name="elevenlabs_model_model" placeholder="e.g., eleven_multilingual_v2" value="{{ elevenlabs_default_model_id }}">
                        </div>
                    </div>

                    <textarea id="text-input" name="text" placeholder="e.g., Hello, welcome to the world of digital humans." required></textarea>
                </div>
                <div id="audio-input-panel" style="display:none;">
                    <input type="file" id="audio-file-input" accept="audio/*">
                    <p id="audio-file-name" style="font-size: 0.9rem; color: var(--label-color); margin-top: 0.5rem; min-height: 18px;"></p>
                </div>

                <button type="submit" id="generate-button">
                    <span>Generate Video</span>
                    <div id="spinner"></div>
                </button>
            </form>
            <div id="status">Ready</div>
            <div id="eta-display" style="margin-top: 0.5rem; color: var(--accent-color); font-weight: bold; min-height: 24px; text-align: center; display: none;"></div> {# NEW ETA DISPLAY #}
        </div>

        <div class="results-panel">
            <div id="results-container">
                <h2>Generated Video</h2>
                <video id="result-video" controls muted autoplay playsinline></video>
                <a href="#" id="download-button" class="download-button" download="output.mp4">Download Video</a>
            </div>
        </div>
    </div>

    <script>
        // --- Get UI Elements ---
        const form = document.getElementById('generation-form');
        const generateButton = document.getElementById('generate-button');
        const spinner = document.getElementById('spinner');
        const statusDiv = document.getElementById('status');
        const resultsContainer = document.getElementById('results-container');
        const videoPlayer = document.getElementById('result-video');
        const downloadButton = document.getElementById('download-button');
        const avatarSelect = document.getElementById('avatar-select');
        const avatarStatus = document.getElementById('avatar-status');
        
        const modeTextButton = document.getElementById('mode-text');
        const modeAudioButton = document.getElementById('mode-audio');
        const textInputPanel = document.getElementById('text-input-panel');
        const audioInputPanel = document.getElementById('audio-input-panel');
        const textInput = document.getElementById('text-input');
        const audioFileInput = document.getElementById('audio-file-input');
        const audioFileNameDisplay = document.getElementById('audio-file-name');

        const ttsOpenAIButton = document.getElementById('tts-openai');
        const ttsElevenLabsButton = document.getElementById('tts-elevenlabs');
        const elevenLabsSettings = document.getElementById('elevenlabs-settings');
        const elevenLabsVoiceIdInput = document.getElementById('elevenlabs-voice-id');
        const elevenLabsModelIdInput = document.getElementById('elevenlabs-model-id');
        const openaiSettings = document.getElementById('openai-settings');
        const openaiVoiceSelect = document.getElementById('openai-voice-select');
        
        // --- NEW: Idle Animation Elements ---
        const idleAnimationGroup = document.getElementById('idle-animation-group');
        const idleCheckbox = document.getElementById('use-idle-animation-checkbox');
        const idleStartInput = document.getElementById('idle-start-seconds');
        const idleEndInput = document.getElementById('idle-end-seconds');
        const idleTransitionFramesInput = document.getElementById('idle-transition-frames');
        const gfpganCheckbox = document.getElementById('enable-gfpgan-checkbox');

        // NEW: ETA Display Element
        const etaDisplay = document.getElementById('eta-display');

        // --- Data Passed from Flask Backend ---
        const openaiAvailable = {{ openai_available | tojson }};
        const elevenlabsAvailable = {{ elevenlabs_available | tojson }};
        const idleAvailability = {{ idle_availability | tojson }}; // NEW
        const numGfpganProcesses = {{ num_gfpgan_processes | tojson }}; // NEW: Passed from backend

        // --- State Variables ---
        let currentObjectUrl = null;
        let currentJobId = null;
        let pollInterval = null;
        let currentInputMode = 'text';
        let currentTtsProvider = 'openai';

        // NEW: Global variables for countdown
        let etaInterval = null;
        let countdownEndTime = null;

        // --- Functions ---
        
        // NEW: Helper to format seconds into MM:SS
        function formatTime(totalSeconds) {
            const minutes = Math.floor(totalSeconds / 60);
            const seconds = Math.floor(totalSeconds % 60);
            return `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')}`;
        }

        // NEW: Start countdown display
        function startCountdown(estimatedSeconds) {
            clearCountdown(); // Clear any existing countdown
            etaDisplay.style.display = 'block'; // Ensure ETA display is visible
            countdownEndTime = Date.now() + estimatedSeconds * 1000;

            function updateCountdown() {
                const remainingTimeMs = countdownEndTime - Date.now();
                if (remainingTimeMs <= 0) {
                    etaDisplay.textContent = 'Estimated completion soon!';
                    clearInterval(etaInterval);
                    etaInterval = null;
                    return;
                }
                const remainingSeconds = Math.round(remainingTimeMs / 1000);
                etaDisplay.textContent = `Estimated completion: ${formatTime(remainingSeconds)}`;
            }

            updateCountdown(); // Call immediately to show initial time
            etaInterval = setInterval(updateCountdown, 1000);
        }

        // NEW: Clear countdown display
        function clearCountdown() {
            if (etaInterval) {
                clearInterval(etaInterval);
                etaInterval = null;
            }
            etaDisplay.textContent = '';
            etaDisplay.style.display = 'none';
        }

        // NEW: Data points for ETA calculation [audio_duration_seconds, processing_time_seconds]
        const ETA_DATA_POINTS = [
            [1, 125],
            [24, 360],
            [50,621]
        ];

        // Extrapolate below min_duration using the slope of the first segment
        const MIN_AUDIO_DURATION = ETA_DATA_POINTS[0][0];
        const MIN_PROCESSING_TIME = ETA_DATA_POINTS[0][1];
        const FIRST_SEGMENT_SLOPE = (ETA_DATA_POINTS[1][1] - ETA_DATA_POINTS[0][1]) / (ETA_DATA_POINTS[1][0] - ETA_DATA_POINTS[0][0]);

        // Extrapolate above max_duration using the slope of the last segment
        const MAX_AUDIO_DURATION = ETA_DATA_POINTS[ETA_DATA_POINTS.length - 1][0];
        const MAX_PROCESSING_TIME = ETA_DATA_POINTS[ETA_DATA_POINTS.length - 1][1];
        const LAST_SEGMENT_SLOPE = (ETA_DATA_POINTS[ETA_DATA_POINTS.length - 1][1] - ETA_DATA_POINTS[ETA_DATA_POINTS.length - 2][1]) / (ETA_DATA_POINTS[ETA_DATA_POINTS.length - 1][0] - ETA_DATA_POINTS[ETA_DATA_POINTS.length - 2][0]);

        // Constants for idle animation overhead (tune these if needed)
        const IDLE_BASE_OVERHEAD_SECONDS = 15; // Fixed overhead for enabling idle
        const IDLE_PER_SECOND_OVERHEAD = 1.5; // Additional overhead per second of idle (start + end duration)
        
        // NEW: GFPGAN overhead constants for parallel processing
        const GFP_GAN_OVERHEAD_BASE_SECONDS = 30; // Baseline GFPGAN overhead for a typical video (single process)
        const GFP_GAN_FIXED_OVERHEAD_SECONDS = 5; // Fixed overhead for subprocess management/concatenation

        function estimateProcessingTime(audioDuration) {
            if (audioDuration <= MIN_AUDIO_DURATION) {
                // Extrapolate down from the first segment. Ensure it doesn't go below 0.
                return Math.max(0, MIN_PROCESSING_TIME + (audioDuration - MIN_AUDIO_DURATION) * FIRST_SEGMENT_SLOPE);
            }
            if (audioDuration >= MAX_AUDIO_DURATION) {
                // Extrapolate up from the last segment
                return MAX_PROCESSING_TIME + (audioDuration - MAX_AUDIO_DURATION) * LAST_SEGMENT_SLOPE;
            }

            // Linear interpolation between data points
            for (let i = 0; i < ETA_DATA_POINTS.length - 1; i++) {
                const [x1, y1] = ETA_DATA_POINTS[i];
                const [x2, y2] = ETA_DATA_POINTS[i + 1];

                if (audioDuration >= x1 && audioDuration <= x2) {
                    const slope = (y2 - y1) / (x2 - x1);
                    return y1 + (audioDuration - x1) * slope;
                }
            }
            return MAX_PROCESSING_TIME; // Fallback, should not be reached with correct logic
        }

        function calculateEstimatedTotalTime(coreAudioDuration, useIdle, idleStart, idleEnd, transitionFrames, enableGfpgan) {
            let totalTime = estimateProcessingTime(coreAudioDuration);

            if (useIdle) {
                totalTime += IDLE_BASE_OVERHEAD_SECONDS;
                totalTime += (idleStart + idleEnd) * IDLE_PER_SECOND_OVERHEAD;
                // Transition frames are quick blends, adding minimal overhead
            }
            if (enableGfpgan) {
                // Adjust GFPGAN overhead based on number of parallel processes
                // Using Math.sqrt for a diminishing returns speedup factor
                const gfpganSpeedupFactor = Math.sqrt(numGfpganProcesses); 
                totalTime += (GFP_GAN_OVERHEAD_BASE_SECONDS / gfpganSpeedupFactor) + GFP_GAN_FIXED_OVERHEAD_SECONDS;
            }

            return Math.max(totalTime, 10); // Ensure a minimum estimated time
        }

        // NEW: Text to Audio Duration Estimation (very rough)
        // English average: 150 words/minute = 2.5 words/second.
        // Average word length (including space) ~6 characters. So, 15 chars/second.
        const CHARS_PER_SECOND = 15; 
        function estimateAudioDurationFromText(text) {
            return text.length / CHARS_PER_SECOND;
        }

        // NEW: Helper to get audio duration from a Blob/File
        function getAudioDurationFromBlob(audioFile) {
            return new Promise((resolve, reject) => {
                const audio = new Audio();
                audio.preload = 'metadata';
                audio.onloadedmetadata = () => {
                    window.URL.revokeObjectURL(audio.src);
                    resolve(audio.duration);
                };
                audio.onerror = () => {
                    window.URL.revokeObjectURL(audio.src);
                    reject("Failed to load audio metadata.");
                };
                audio.src = window.URL.createObjectURL(audioFile);
            });
        }

        function setUIEnabled(enabled) {
            avatarSelect.disabled = !enabled;
            // NEW: Also disable idle checkbox when UI is disabled
            idleCheckbox.disabled = !enabled || !idleAvailability[avatarSelect.value];
            // Disable idle tuning fields accordingly
            const idleEnabled = enabled && idleCheckbox.checked; // Only enable if checked AND UI is enabled
            idleStartInput.disabled = !idleEnabled;
            idleEndInput.disabled = !idleEnabled;
            idleTransitionFramesInput.disabled = !idleEnabled;
            // Disable GFPGAN toggle
            gfpganCheckbox.disabled = !enabled;
            modeTextButton.disabled = !enabled;
            modeAudioButton.disabled = !enabled;
            textInput.disabled = !enabled;
            audioFileInput.disabled = !enabled;
            generateButton.disabled = !enabled;
            
            ttsOpenAIButton.disabled = !enabled || !openaiAvailable;
            ttsElevenLabsButton.disabled = !enabled || !elevenlabsAvailable;

            elevenLabsVoiceIdInput.disabled = !enabled || currentTtsProvider !== 'elevenlabs' || !elevenlabsAvailable;
            elevenLabsModelIdInput.disabled = !enabled || currentTtsProvider !== 'elevenlabs' || !elevenlabsAvailable;
            openaiVoiceSelect.disabled = !enabled || currentTtsProvider !== 'openai' || !openaiAvailable;
        }
        
        // --- NEW: Function to update Idle Animation UI ---
        function updateIdleAnimationUI(avatarId) {
            const idleSupported = idleAvailability[avatarId];
            if (idleSupported) {
                console.log(`Avatar ${avatarId} supports idle animation. Enabling option.`);
                idleAnimationGroup.style.display = 'block';
                idleCheckbox.disabled = false;
                // Re-evaluate enablement of tuning inputs based on checkbox state
                const idleChecked = idleCheckbox.checked;
                idleStartInput.disabled = !idleChecked;
                idleEndInput.disabled = !idleChecked;
                idleTransitionFramesInput.disabled = !idleChecked;
            } else {
                console.log(`Avatar ${avatarId} does not support idle animation. Disabling option.`);
                idleAnimationGroup.style.display = 'none';
                idleCheckbox.checked = false; // Uncheck if not available
                idleCheckbox.disabled = true;
                idleStartInput.disabled = true;
                idleEndInput.disabled = true;
                idleTransitionFramesInput.disabled = true;
            }
        }

        // NEW: Enable/disable idle tuning fields when the checkbox toggles
        idleCheckbox.addEventListener('change', () => {
            const enabled = idleCheckbox.checked && !idleCheckbox.disabled; // Only enable if checked AND not globally disabled
            idleStartInput.disabled = !enabled;
            idleEndInput.disabled = !enabled;
            idleTransitionFramesInput.disabled = !enabled;
            clearCountdown(); // Clear ETA if idle settings change
        });

        gfpganCheckbox.addEventListener('change', () => {
            clearCountdown(); // Clear ETA if GFPGAN setting changes
        });

        function switchInputMode(mode) {
            currentInputMode = mode;
            if (mode === 'text') {
                modeTextButton.classList.add('active');
                modeAudioButton.classList.remove('active');
                textInputPanel.style.display = 'block';
                audioInputPanel.style.display = 'none';
                audioFileInput.value = null;
                audioFileNameDisplay.textContent = '';
                textInput.required = true;
                audioFileInput.required = false;
                
                ttsOpenAIButton.disabled = !openaiAvailable;
                ttsElevenLabsButton.disabled = !elevenlabsAvailable;
                
                if (currentTtsProvider === 'elevenlabs') {
                    elevenLabsSettings.style.display = 'block';
                    openaiSettings.style.display = 'none';
                } else if (currentTtsProvider === 'openai') {
                    openaiSettings.style.display = 'block';
                    elevenLabsSettings.style.display = 'none';
                }
            } else { // 'audio'
                modeAudioButton.classList.add('active');
                modeTextButton.classList.remove('active');
                audioInputPanel.style.display = 'block';
                textInputPanel.style.display = 'none';
                textInput.value = '';
                textInput.required = false;
                audioFileInput.required = true;
                
                ttsOpenAIButton.disabled = true;
                ttsElevenLabsButton.disabled = true;
                elevenLabsSettings.style.display = 'none';
                openaiSettings.style.display = 'none';
            }
            statusDiv.textContent = "Ready";
            clearCountdown(); // Clear ETA when switching modes
        }

        function switchTtsProvider(provider) {
            currentTtsProvider = provider;
            if (provider === 'openai') {
                ttsOpenAIButton.classList.add('active');
                ttsElevenLabsButton.classList.remove('active');
                openaiSettings.style.display = 'block';
                elevenLabsSettings.style.display = 'none';
            } else { // 'elevenlabs'
                ttsElevenLabsButton.classList.add('active');
                ttsOpenAIButton.classList.remove('active');
                elevenLabsSettings.style.display = 'block';
                openaiSettings.style.display = 'none';
            }
            statusDiv.textContent = "Ready";
            clearCountdown(); // Clear ETA when switching TTS providers
        }

        function pollJobStatus(jobId) {
            if (pollInterval) clearInterval(pollInterval);
            let pollAttempts = 0;
            const maxPollAttempts = 30000;
            
            pollInterval = setInterval(async () => {
                pollAttempts++;
                
                if (pollAttempts > maxPollAttempts) {
                    clearInterval(pollInterval);
                    clearCountdown(); // NEW: Clear countdown on timeout
                    statusDiv.textContent = 'Generation timeout. Please try again.';
                    setUIEnabled(true);
                    spinner.style.display = 'none';
                    return;
                }
                
                try {
                    const response = await fetch(`/job_status/${jobId}`);
                    const data = await response.json();
                    
                    if (data.status === 'completed') {
                        clearInterval(pollInterval);
                        clearCountdown(); // NEW: Clear countdown on completion
                        statusDiv.textContent = 'Video generated successfully!';
                        
                        const videoResponse = await fetch(`/download_video/${jobId}`);
                        if (videoResponse.ok) {
                            const blob = await videoResponse.blob();
                            currentObjectUrl = window.URL.createObjectURL(blob);
                            
                            videoPlayer.src = currentObjectUrl;
                            downloadButton.href = currentObjectUrl;
                            
                            resultsContainer.style.display = 'flex';
                            videoPlayer.play();
                        }
                        
                        setUIEnabled(true);
                        spinner.style.display = 'none';
                    } else if (data.status === 'failed') {
                        clearInterval(pollInterval);
                        clearCountdown(); // NEW: Clear countdown on failure
                        statusDiv.textContent = `Error: ${data.progress || 'Unknown error'}`;
                        setUIEnabled(true);
                        spinner.style.display = 'none';
                    } else {
                        statusDiv.textContent = data.progress || 'Processing...';
                    }
                } catch (error) {
                    console.error('Error polling job status:', error);
                    statusDiv.textContent = 'Error checking job status. Retrying...';
                }
            }, 2000);
        }

        // --- Event Listeners ---
        avatarSelect.addEventListener('change', async () => {
            const selectedAvatarId = avatarSelect.value;
            const selectedAvatarName = avatarSelect.options[avatarSelect.selectedIndex].text;

            // NEW: Update idle animation UI based on new selection
            updateIdleAnimationUI(selectedAvatarId);

            setUIEnabled(false);
            avatarStatus.textContent = `Loading ${selectedAvatarName}...`;
            statusDiv.textContent = "Please wait, changing avatar...";
            
            resultsContainer.style.display = 'none';
            if (currentObjectUrl) {
                window.URL.revokeObjectURL(currentObjectUrl);
                videoPlayer.src = '';
            }
            clearCountdown(); // Clear ETA when changing avatar

            try {
                const response = await fetch('/set_avatar', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ avatar_id: selectedAvatarId })
                });

                const data = await response.json();

                if (response.ok) {
                    avatarStatus.textContent = `${selectedAvatarName} loaded.`;
                    statusDiv.textContent = "Ready.";
                } else {
                    avatarStatus.textContent = `Error loading ${selectedAvatarName}: ${data.error || 'Unknown error'}`;
                    statusDiv.textContent = "Error: Failed to change avatar.";
                    console.error('Avatar load error:', data.error);
                }
            } catch (error) {
                avatarStatus.textContent = `Network error loading ${selectedAvatarName}.`;
                statusDiv.textContent = "Error: Network issue changing avatar.";
                console.error('Fetch error:', error);
            } finally {
                setUIEnabled(true);
            }
        });

        modeTextButton.addEventListener('click', () => switchInputMode('text'));
        modeAudioButton.addEventListener('click', () => switchInputMode('audio'));

        ttsOpenAIButton.addEventListener('click', () => {
            if (openaiAvailable) {
                switchTtsProvider('openai');
            } else {
                statusDiv.textContent = "OpenAI API key is not configured on the server.";
            }
        });
        ttsElevenLabsButton.addEventListener('click', () => {
            if (elevenlabsAvailable) {
                switchTtsProvider('elevenlabs');
            } else {
                statusDiv.textContent = "ElevenLabs API key is not configured on the server.";
            }
        });

        audioFileInput.addEventListener('change', (event) => {
            if (event.target.files.length > 0) {
                audioFileNameDisplay.textContent = `Selected: ${event.target.files[0].name}`;
            } else {
                audioFileNameDisplay.textContent = '';
            }
            clearCountdown(); // Clear ETA if audio file changes
        });
        
        // NEW: Clear ETA if text input changes (user starts typing again)
        textInput.addEventListener('input', () => {
            clearCountdown();
        });


        form.addEventListener('submit', async (e) => {
            e.preventDefault();

            setUIEnabled(false);
            spinner.style.display = 'block';
            statusDiv.textContent = 'Starting video generation...';
            resultsContainer.style.display = 'none';
            clearCountdown(); // Clear any previous ETA at the start of new generation

            if (currentObjectUrl) {
                window.URL.revokeObjectURL(currentObjectUrl);
                videoPlayer.src = '';
            }

            let fetchOptions = {};
            let inputValid = false;
            
            // --- Read the checkbox state and tuning params ---
            const useIdle = !!idleCheckbox.checked;
            console.log("Submit button clicked. Use idle animation:", useIdle); // For browser console debugging
            const idleStart = Math.max(0, parseFloat(idleStartInput.value || '{{ idle_start_default }}'));
            const idleEnd = Math.max(0, parseFloat(idleEndInput.value || '{{ idle_end_default }}'));
            const transitionFrames = Math.max(0, parseInt(idleTransitionFramesInput.value || '{{ idle_transition_default }}'));
            const enableGfpgan = !!gfpganCheckbox.checked;

            let coreAudioDuration = 0; // Duration of the actual speech/audio content

            // Function to handle the actual fetch request and start countdown/polling
            async function initiateGeneration(duration) {
                try {
                    const response = await fetch('/generate', fetchOptions);

                    if (response.ok) {
                        const data = await response.json();
                        currentJobId = data.job_id;
                        statusDiv.textContent = 'Video generation started. Please wait...';
                        
                        // Start ETA countdown here, after job is successfully initiated and duration is known
                        if (duration > 0) {
                            const estimatedTotalSeconds = calculateEstimatedTotalTime(
                                duration, useIdle, idleStart, idleEnd, transitionFrames, enableGfpgan
                            );
                            startCountdown(estimatedTotalSeconds);
                        } else {
                            etaDisplay.textContent = 'Estimated completion: Calculating...';
                            etaDisplay.style.display = 'block'; // Show "Calculating..." if duration is 0
                        }
                        pollJobStatus(currentJobId);
                    } else {
                        const error = await response.json();
                        statusDiv.textContent = `Error: ${error.error || 'Unknown server error'}`;
                        console.error('Generation error:', error);
                        setUIEnabled(true);
                        spinner.style.display = 'none';
                        clearCountdown(); // Clear ETA on generation error
                    }
                } catch (error) {
                    statusDiv.textContent = 'An unexpected error occurred. Check the console.';
                    console.error('An unexpected error occurred:', error);
                    setUIEnabled(true);
                    spinner.style.display = 'none';
                    clearCountdown(); // Clear ETA on network/fetch error
                }
            }


            if (currentInputMode === 'text') {
                const text = textInput.value.trim();
                if (text) {
                    coreAudioDuration = estimateAudioDurationFromText(text);
                    
                    const payload = { 
                        text: text, 
                        tts_provider: currentTtsProvider,
                        use_idle_animation: useIdle,
                        idle_start_seconds: idleStart,
                        idle_end_seconds: idleEnd,
                        transition_frames: transitionFrames,
                        enable_gfpgan: enableGfpgan
                    };

                    if (currentTtsProvider === 'elevenlabs') {
                        payload.elevenlabs_voice_id = elevenLabsVoiceIdInput.value.trim();
                        payload.elevenlabs_model_id = elevenLabsModelIdInput.value.trim();
                    } else if (currentTtsProvider === 'openai') {
                        payload.openai_voice = openaiVoiceSelect.value;
                    }

                    fetchOptions = {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    };
                    inputValid = true;
                    await initiateGeneration(coreAudioDuration); // For text, duration is known immediately
                } else {
                    statusDiv.textContent = "Please enter some text.";
                }
            } else { // 'audio'
                const audioFile = audioFileInput.files[0];
                if (audioFile) {
                    const formData = new FormData();
                    formData.append('audio_file', audioFile);
                    formData.append('use_idle_animation', useIdle);
                    formData.append('idle_start_seconds', idleStart);
                    formData.append('idle_end_seconds', idleEnd);
                    formData.append('transition_frames', transitionFrames);
                    formData.append('enable_gfpgan', enableGfpgan);
                    
                    fetchOptions = {
                        method: 'POST',
                        body: formData
                    };
                    inputValid = true;

                    statusDiv.textContent = 'Estimating audio duration...';
                    await getAudioDurationFromBlob(audioFile).then(duration => {
                        coreAudioDuration = duration;
                        initiateGeneration(coreAudioDuration); // For audio, duration is known after promise resolves
                    }).catch(error => {
                        console.error("Error getting audio duration:", error);
                        statusDiv.textContent = "Error: Could not determine audio duration.";
                        setUIEnabled(true);
                        spinner.style.display = 'none';
                        clearCountdown();
                    });

                } else {
                    statusDiv.textContent = "Please select an audio file.";
                }
            }

            if (!inputValid) {
                setUIEnabled(true);
                spinner.style.display = 'none';
                clearCountdown(); // Clear ETA if input invalid
                return;
            }

        });

        // --- Page Initialization ---
        function initialize() {
            avatarStatus.textContent = "Current avatar: " + avatarSelect.options[avatarSelect.selectedIndex].text + " loaded.";

            // Initialize TTS provider state
            if (openaiAvailable) {
                switchTtsProvider('openai');
            } else if (elevenlabsAvailable) {
                switchTtsProvider('elevenlabs');
            } else {
                switchInputMode('audio');
                statusDiv.textContent = "Warning: No TTS providers are configured. Only audio file input is available.";
                modeTextButton.disabled = true;
            }
            switchInputMode(currentInputMode);
            
            // NEW: Initialize idle animation UI for the initially selected avatar
            updateIdleAnimationUI(avatarSelect.value);
            clearCountdown(); // Ensure ETA is hidden on initial load
        }

        initialize();
    </script>
</body>
</html>
"""

# # --- NEW HELPER FUNCTION for Latent Interpolation ---
# def _interpolate_latents(latent_a, latent_b, num_steps):
#     """Linearly interpolates between two latent vectors."""
#     if num_steps <= 0:
#         return []
#     # Ensure latents are on the same device for lerp
#     device = latent_a.device
#     latent_b = latent_b.to(device)
    
#     ratios = torch.linspace(0, 1, num_steps, device=device)
#     interpolated_latents = []
#     for ratio in ratios:
#         # lerp returns a new tensor, already on the correct device
#         inter_latent = torch.lerp(latent_a, latent_b, ratio)
#         interpolated_latents.append(inter_latent)
#     return interpolated_latents

# --- NEW HELPER FUNCTION for Latent Interpolation ---
def _interpolate_latents(latent_a, latent_b, num_steps):
    """Linearly interpolates between two latent vectors."""
    if num_steps <= 0:
        return []
    # Ensure latents are on the same device for lerp
    device = latent_a.device
    latent_b = latent_b.to(device)
    
    ratios = torch.linspace(0, 1, num_steps, device=device, dtype=latent_a.dtype)

    interpolated_latents = []
    for ratio in ratios:
        # lerp now receives three tensors of the same dtype, which is valid.
        inter_latent = torch.lerp(latent_a, latent_b, ratio)
        interpolated_latents.append(inter_latent)
    return interpolated_latents

# --- HELPER FUNCTION: Get Video Info ---
def get_video_info(video_path):
    """
    Extracts frame count and FPS from a video file using OpenCV.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    cap.release()
    return frame_count, fps

def _run_inference_job(job_id, text_input=None, uploaded_audio_path=None, 
                       tts_provider='openai', elevenlabs_voice_id=None, elevenlabs_model_id=None,
                       openai_voice=None, use_idle_animation=False,
                       idle_start_seconds=None, idle_end_seconds=None, transition_frames=None,
                       use_gfpgan=None):
    """
    FINAL MODIFIED VERSION: This function now uses a fully streaming architecture
    for BOTH the original and the idle animation workflows. It generates only the
    necessary data for one frame at a time, preventing VRAM overload from
    pre-generating all talk latents.
    """
    tmp_dir = os.path.join("/tmp/musetalk_batch", job_id)
    os.makedirs(tmp_dir, exist_ok=True)
    print(f"--- Starting Inference Job {job_id} (Fully Streaming Mode) ---", file=sys.stderr)
    print(f"Parameters: use_idle_animation={use_idle_animation}, use_gfpgan={use_gfpgan}, NUM_GFPGAN_PROCESSES={NUM_GFPGAN_PROCESSES}", file=sys.stderr)

    with job_lock:
        job_queue[job_id]["status"] = "processing"
        job_queue[job_id]["progress"] = "Initializing job..."
        job_queue[job_id]["tmp_dir"] = tmp_dir
        job_queue[job_id]["gfpgan_successful"] = True # Assume success until proven otherwise

    actual_audio_input_path = None
    tts_output_path = os.path.join(tmp_dir, "tts_output.mp3")
    video_only_path = os.path.join(tmp_dir, "video_only.mp4") # Silent video generated by MuseTalk
    final_video_path = os.path.join(tmp_dir, "final_output.mp4")

    try:
        # --- Step 1: Prepare Audio Input (TTS or Upload) ---
        if uploaded_audio_path:
            print(f"Step 1: Using uploaded audio file: {uploaded_audio_path}", file=sys.stderr)
            with job_lock:
                job_queue[job_id]["progress"] = "Using provided audio file..."
            
            safe_audio_filename = f"user_audio_{uuid.uuid4().hex}_{os.path.basename(uploaded_audio_path)}"
            actual_audio_input_path = os.path.join(tmp_dir, safe_audio_filename)
            shutil.copy(uploaded_audio_path, actual_audio_input_path)
            
            if not os.path.exists(actual_audio_input_path):
                raise RuntimeError(f"Failed to copy uploaded audio file to job directory: {actual_audio_input_path}")
            
        elif text_input:
            with job_lock:
                job_queue[job_id]["progress"] = f"Generating audio with {tts_provider.capitalize()} TTS..."

            if tts_provider == 'openai':
                effective_openai_voice = openai_voice if openai_voice and openai_voice.strip() else OPENAI_DEFAULT_VOICE
                print(f"Step 1: Running OpenAI TTS API with voice '{effective_openai_voice}' for text: '{text_input[:50]}...'", file=sys.stderr)
                
                global openai_client_g, openai_available_g
                if not openai_available_g:
                    raise RuntimeError("OpenAI API key not set or client not initialized. Cannot use OpenAI TTS.")

                response = openai_client_g.audio.speech.create(model="tts-1", voice=effective_openai_voice, input=text_input)
                response.stream_to_file(tts_output_path)
                if not os.path.exists(tts_output_path):
                    raise RuntimeError("OpenAI TTS API failed to produce an audio file.")
                print(f"OpenAI TTS complete. Audio saved to {tts_output_path}", file=sys.stderr)
                actual_audio_input_path = tts_output_path

            elif tts_provider == 'elevenlabs':
                print(f"Step 1: Running ElevenLabs TTS for text: '{text_input[:50]}...'", file=sys.stderr)
                
                effective_voice_id = elevenlabs_voice_id if elevenlabs_voice_id and elevenlabs_voice_id.strip() else ELEVENLABS_DEFAULT_VOICE_ID
                effective_model_id = elevenlabs_model_id if elevenlabs_model_id and elevenlabs_model_id.strip() else ELEVENLABS_DEFAULT_TTS_MODEL

                global eleven_api_key 
                if eleven_api_key is None or eleven_api_key == "DUMMY_API_KEY_IF_NOT_SET":
                     raise RuntimeError("ElevenLabs API key not set or client not initialized. Cannot use ElevenLabs TTS.")

                response_chunks = eleven_client.text_to_speech.convert(
                    voice_id=effective_voice_id,
                    output_format=ELEVENLABS_OUTPUT_FORMAT,
                    text=text_input,
                    model_id=effective_model_id,
                    voice_settings=VoiceSettings(stability=0.3, similarity_boost=0.75, style=0.0, use_speaker_boost=True, speed=1.0)
                )
            
                with open(tts_output_path, "wb") as f:
                    for chunk in response_chunks:
                        if chunk: f.write(chunk)
            
                if not os.path.exists(tts_output_path) or os.path.getsize(tts_output_path) == 0:
                    raise RuntimeError("ElevenLabs TTS failed to produce an audio file.")
            
                print(f"ElevenLabs TTS complete. Audio saved to {tts_output_path}", file=sys.stderr)
                actual_audio_input_path = tts_output_path
            else:
                raise ValueError(f"Unknown TTS provider: {tts_provider}")
        else:
            raise ValueError("Either 'text_input' or 'uploaded_audio_path' must be provided.")
        
        if not actual_audio_input_path or not os.path.exists(actual_audio_input_path):
            raise RuntimeError("Audio input path is not valid or file does not exist.")


        # --- Step 2 & 3: Get Audio Features & Generate Frames ---
        with job_lock:
            job_queue[job_id]["progress"] = "Processing audio features..."
        list_of_feature_tensors, librosa_length = audio_processor_g.get_audio_feature(actual_audio_input_path, weight_dtype=weight_dtype)
        whisper_chunks = audio_processor_g.get_whisper_chunk(list_of_feature_tensors, device, weight_dtype, whisper_model_g, librosa_length, fps=float(args_g.fps))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_only_path, fourcc, args_g.fps, (avatar_g.width, avatar_g.height))

        if use_idle_animation and avatar_g and avatar_g.has_idle_animation:
            print("[IDLE_WORKFLOW] Executing fully streaming idle animation workflow.", file=sys.stderr)
            with job_lock: job_queue[job_id]["progress"] = "Streaming idle/talk frames..."
            
            # --- SETUP PARAMS FOR IDLE WORKFLOW ---
            eff_idle_start_seconds = IDLE_START_SECONDS if idle_start_seconds is None else max(0.0, float(idle_start_seconds))
            eff_idle_end_seconds = IDLE_END_SECONDS if idle_end_seconds is None else max(0.0, float(idle_end_seconds))
            eff_transition_frames = TRANSITION_FRAMES if transition_frames is None else max(0, int(transition_frames))
            num_start_frames = int(eff_idle_start_seconds * args_g.fps)
            num_end_frames = int(eff_idle_end_seconds * args_g.fps)
            num_talk_frames = len(whisper_chunks)
            total_frames = num_start_frames + eff_transition_frames + num_talk_frames + eff_transition_frames + num_end_frames
            
            main_cycle_len = avatar_g.cycle_len
            idle_cycle_len = len(avatar_g.idle_frame_list_cycle)

            # --- PREPARE TRANSITION ENDPOINTS (we still need the first and last talk latents) ---
            # Generate ONLY the first and last latents needed for transitions
            with avatar_lock:
                # Get first latent
                first_whisper_batch, first_latent_batch = next(iter(datagen(whisper_chunks[:1], avatar_g.input_latent_list_cycle, 1)))
                lat_b = first_latent_batch.to(device, dtype=unet.model.dtype)
                first_talk_latent = unet.model(lat_b, timesteps, encoder_hidden_states=pe(first_whisper_batch.to(device))).sample
                
                # Get last latent
                last_whisper_batch, last_latent_batch = next(iter(datagen(whisper_chunks[-1:], avatar_g.input_latent_list_cycle[-1:], 1)))
                lat_b = last_latent_batch.to(device, dtype=unet.model.dtype)
                last_talk_latent = unet.model(lat_b, timesteps, encoder_hidden_states=pe(last_whisper_batch.to(device))).sample

            # --- SETUP TRANSITION INTERPOLATION ---
            # These are CPU tensors which need to be moved to GPU and cast to weight_dtype
            latent_A_8_channel = avatar_g.input_latent_list_cycle[0]
            latent_D_8_channel = avatar_g.input_latent_list_cycle[0]
            latent_A_4_channel = latent_A_8_channel[:, 4:, :, :]
            latent_D_4_channel = latent_D_8_channel[:, 4:, :, :]

            latent_A = latent_A_4_channel.to(device, dtype=weight_dtype)
            latent_B = first_talk_latent.to(device, dtype=weight_dtype)
            latent_C = last_talk_latent.to(device, dtype=weight_dtype)
            latent_D = latent_D_4_channel.to(device, dtype=weight_dtype)
            
            transition_ab_latents = _interpolate_latents(latent_A, latent_B, eff_transition_frames)
            transition_cd_latents = _interpolate_latents(latent_C, latent_D, eff_transition_frames)

            # --- MAIN UNIFIED STREAMING LOOP FOR IDLE WORKFLOW ---
            for i in tqdm(range(total_frames), desc="Unified Streaming"):
                frame_to_write = None
                
                if i < num_start_frames:
                    L = idle_cycle_len
                    # Calculate effective index for idle animation (ping-pong)
                    eff_idx = 0 if L <= 1 else (i % ((L - 1) * 2)) if (i % ((L - 1) * 2)) < L else ((L - 1) * 2) - (i % ((L - 1) * 2))
                    frame_to_write = avatar_g.idle_frame_list_cycle[eff_idx]

                elif i < num_start_frames + eff_transition_frames:
                    latent = transition_ab_latents[i - num_start_frames]
                    bbox, ori_frame, lip_mask, mask_crop_box = avatar_g.coord_list_cycle[0], copy.deepcopy(avatar_g.frame_list_cycle[0]), avatar_g.mask_list_cycle[0], avatar_g.mask_coords_list_cycle[0]
                
                elif i < num_start_frames + eff_transition_frames + num_talk_frames:
                    # THIS IS THE KEY CHANGE: Generate talk latent ON DEMAND
                    talk_idx = i - (num_start_frames + eff_transition_frames)
                    # Use a datagen just for the single current frame's whisper and latent
                    whisper_batch, latent_batch = next(iter(datagen(whisper_chunks[talk_idx:talk_idx+1], avatar_g.input_latent_list_cycle[talk_idx % main_cycle_len:(talk_idx % main_cycle_len)+1], 1)))
                    
                    lat_b = latent_batch.to(device, dtype=unet.model.dtype)
                    pred_lat = unet.model(lat_b, timesteps, encoder_hidden_states=pe(whisper_batch.to(device))).sample
                    latent = pred_lat
                    
                    eff_idx = talk_idx % main_cycle_len
                    bbox, ori_frame, lip_mask, mask_crop_box = avatar_g.coord_list_cycle[eff_idx], copy.deepcopy(avatar_g.frame_list_cycle[eff_idx]), avatar_g.mask_list_cycle[eff_idx], avatar_g.mask_coords_list_cycle[eff_idx]
                
                elif i < num_start_frames + eff_transition_frames + num_talk_frames + eff_transition_frames:
                    trans_idx = i - (num_start_frames + eff_transition_frames + num_talk_frames)
                    latent = transition_cd_latents[trans_idx]
                    bbox, ori_frame, lip_mask, mask_crop_box = avatar_g.idle_coord_list_cycle[0], copy.deepcopy(avatar_g.idle_frame_list_cycle[0]), avatar_g.idle_mask_list_cycle[0], avatar_g.idle_mask_coords_list_cycle[0]
                
                else: # End idle frames
                    idle_end_idx = i - (num_start_frames + eff_transition_frames + num_talk_frames + eff_transition_frames)
                    L = idle_cycle_len
                    eff_idx = 0 if L <= 1 else (idle_end_idx % ((L - 1) * 2)) if (idle_end_idx % ((L - 1) * 2)) < L else ((L - 1) * 2) - (idle_end_idx % ((L - 1) * 2))
                    frame_to_write = avatar_g.idle_frame_list_cycle[eff_idx]
                
                # If frame is not an idle frame, decode and blend it
                if frame_to_write is None:
                    recon_face = vae.decode_latents(latent.to(device, dtype=weight_dtype))[0]
                    x1, y1, x2, y2 = map(int, bbox)
                    w, h = x2 - x1, y2 - y1
                    resized_vae = cv2.resize(recon_face.astype(np.uint8), (w, h)) if w > 0 and h > 0 else None
                    frame_to_write = get_image_blending(ori_frame, resized_vae, bbox, lip_mask, mask_crop_box)

                video_writer.write(frame_to_write)
                
        else: # Original Workflow (already streaming)
            print("[ORIGINAL_WORKFLOW] Executing original streaming workflow.", file=sys.stderr)
            with job_lock:
                job_queue[job_id]["progress"] = "Generating and streaming video frames..."
            
            datagen_for_frames = datagen(whisper_chunks, avatar_g.input_latent_list_cycle, args_g.batch_size)
            frames_expected = len(whisper_chunks)

            for i_batch, (whisper_batch, latent_batch) in tqdm(enumerate(datagen_for_frames), total=math.ceil(frames_expected / args_g.batch_size), desc="Generating Frames"):
                audio_feat, lat_b = pe(whisper_batch.to(device)), latent_batch.to(device, dtype=unet.model.dtype)
                pred_lat = unet.model(lat_b, timesteps, encoder_hidden_states=audio_feat).sample
                recon_frames = vae.decode_latents(pred_lat.to(vae.vae.dtype))
                
                for frame_idx_in_batch, vae_out_tensor in enumerate(recon_frames):
                    curr_frame_idx = (i_batch * args_g.batch_size) + frame_idx_in_batch
                    if curr_frame_idx >= frames_expected: break
                    
                    eff_cycle_idx = curr_frame_idx % avatar_g.cycle_len
                    bbox, ori_frame, lip_mask, mask_crop_box = avatar_g.coord_list_cycle[eff_cycle_idx], copy.deepcopy(avatar_g.frame_list_cycle[eff_cycle_idx]), avatar_g.mask_list_cycle[eff_cycle_idx], avatar_g.mask_coords_list_cycle[eff_cycle_idx]
                    
                    x1, y1, x2, y2 = map(int, bbox)
                    w, h = x2 - x1, y2 - y1
                    resized_vae = cv2.resize(vae_out_tensor.astype(np.uint8), (w, h)) if w > 0 and h > 0 else None
                    output_frame = get_image_blending(ori_frame, resized_vae, bbox, lip_mask, mask_crop_box) if resized_vae is not None else ori_frame
                    
                    video_writer.write(output_frame)

        # --- Finalization and Post-Processing ---
        video_writer.release()
        gc.collect(); torch.cuda.empty_cache()

        # GFPGAN Parallel Enhancement
        eff_use_gfpgan = ENABLE_GFPGAN_ENHANCEMENT if use_gfpgan is None else bool(use_gfpgan)
        video_to_mux_path = video_only_path # Default to unenhanced video
        
        gfpgan_successful_in_this_job = True # NEW: Flag to track GFPGAN success

        if eff_use_gfpgan:
            print(f"\n--- Step 4: Starting PARALLEL GFPGAN Face Enhancement with {NUM_GFPGAN_PROCESSES} processes ---", file=sys.stderr)
            with job_lock:
                job_queue[job_id]["progress"] = "Enhancing video quality (parallel processing)..."
            
            if not os.path.exists(GFPGAN_PYTHON_PATH) or not os.path.exists(GFPGAN_SCRIPT_PATH):
                print("!!! WARNING: GFPGAN Python/script not found. Skipping enhancement.", file=sys.stderr)
                gfpgan_successful_in_this_job = False
            else:
                try:
                    # 1. Get video info from the generated silent video
                    total_frames, video_fps = get_video_info(video_only_path)
                    print(f"Total frames for GFPGAN: {total_frames}, FPS: {video_fps}", file=sys.stderr)

                    if total_frames <= 0:
                        raise RuntimeError("Input video for GFPGAN has no frames.")
                    
                    # Determine number of processes, cap at total_frames if too many
                    num_processes = min(NUM_GFPGAN_PROCESSES, total_frames)
                    if num_processes <= 0: num_processes = 1 # Ensure at least one process if video exists
                    
                    frames_per_process = math.ceil(total_frames / num_processes)
                    
                    gfpgan_processes = []
                    partial_video_paths = []

                    # 2. Launch GFPGAN subprocesses
                    for i in range(num_processes):
                        start_frame = i * frames_per_process
                        end_frame = min((i + 1) * frames_per_process, total_frames)
                        
                        if start_frame >= end_frame: # Skip if segment is empty
                            continue

                        # Generate a unique path for each segment's output
                        partial_output_path = os.path.join(tmp_dir, f"gfpgan_segment_{i:03d}.mp4")
                        partial_video_paths.append(partial_output_path)
                        
                        gfpgan_command = [
                            GFPGAN_PYTHON_PATH, GFPGAN_SCRIPT_PATH,
                            "--input", video_only_path,
                            "--output", partial_output_path,
                            "--start_frame", str(start_frame),
                            "--end_frame", str(end_frame),
                            "--input_fps", str(video_fps),
                            "--output_fps", str(video_fps), # Ensure output FPS matches input
                            "--blend_start_y_ratio", str(args_g.gfpgan_blend_start_y_ratio),
                            "--blend_end_y_ratio", str(args_g.gfpgan_blend_end_y_ratio)
                        ]
                        
                        print(f"Launching GFPGAN process {i} for frames {start_frame}-{end_frame}", file=sys.stderr)
                        # Redirect stdout/stderr to files for debugging
                        log_file = open(os.path.join(tmp_dir, f"gfpgan_segment_{i:03d}.log"), "w")
                        proc = subprocess.Popen(gfpgan_command, stdout=log_file, stderr=subprocess.STDOUT)
                        gfpgan_processes.append((proc, log_file))

                    # 3. Wait for all subprocesses to complete
                    all_segments_succeeded = True
                    for i, (proc, log_file) in enumerate(gfpgan_processes):
                        proc.wait() # Wait for the current process to finish
                        log_file.close() # Close log file after process finishes
                        if proc.returncode != 0:
                            print(f"!!! GFPGAN process {i} for segment failed (return code {proc.returncode}). Check log file in {tmp_dir}.", file=sys.stderr)
                            all_segments_succeeded = False
                            # Do NOT break here, let all processes finish to gather all logs
                        else:
                            print(f"GFPGAN process {i} completed successfully.", file=sys.stderr)
                    
                    if all_segments_succeeded:
                        # 4. Concatenate partial videos using FFmpeg
                        concat_list_path = os.path.join(tmp_dir, "concat_list.txt")
                        with open(concat_list_path, "w") as f:
                            for p_path in partial_video_paths:
                                if os.path.exists(p_path): # Only add existing paths
                                    # FFmpeg concat demuxer requires paths relative to the list file or absolute.
                                    # We'll chdir to tmp_dir later, so relative paths work.
                                    f.write(f"file '{os.path.basename(p_path)}'\n") 
                                else:
                                    print(f"WARNING: Missing GFPGAN segment file: {p_path}. This will cause concatenation issues.", file=sys.stderr)
                                    all_segments_succeeded = False # If any segment file is missing, mark as failure

                        if all_segments_succeeded:
                            concatenated_enhanced_path = os.path.join(tmp_dir, "enhanced_video_only_concatenated.mp4")
                            
                            original_cwd = os.getcwd()
                            os.chdir(tmp_dir) # Temporarily change CWD to tmp_dir for relative paths in concat list
                            
                            concat_command = [
                                "ffmpeg", "-y",
                                "-f", "concat",
                                "-safe", "0", # Required for concat with diverse/non-standard paths, though using relative here.
                                "-i", os.path.basename(concat_list_path), 
                                "-c", "copy",
                                os.path.basename(concatenated_enhanced_path)
                            ]
                            print(f"Executing concat command: {' '.join(concat_command)}", file=sys.stderr)
                            try:
                                subprocess.run(concat_command, check=True, capture_output=True, text=True)
                                print("--- GFPGAN Concatenation Successful ---", file=sys.stderr)
                                video_to_mux_path = concatenated_enhanced_path
                                gfpgan_successful_in_this_job = True # Set flag to True if everything succeeded
                            except subprocess.CalledProcessError as e:
                                print("!!! GFPGAN CONCATENATION FAILED. The original unenhanced video will be used. !!!", file=sys.stderr)
                                print(f"!!! GFPGAN Concatenation Error (STDERR):\n{e.stderr}", file=sys.stderr)
                                gfpgan_successful_in_this_job = False
                            finally:
                                os.chdir(original_cwd) # Restore original CWD
                        else:
                            print("!!! Some GFPGAN segments were missing, skipping concatenation. The original unenhanced video will be used. !!!", file=sys.stderr)
                            gfpgan_successful_in_this_job = False
                    else:
                        print("!!! One or more GFPGAN processes failed. Skipping enhancement and using unenhanced video. !!!", file=sys.stderr)
                        gfpgan_successful_in_this_job = False
                    
                except Exception as e:
                    print(f"!!! GFPGAN Enhancement setup/execution failed: {e}. The original unenhanced video will be used. !!!", file=sys.stderr)
                    traceback.print_exc(file=sys.stderr)
                    gfpgan_successful_in_this_job = False
                finally:
                    # Cleanup partial video files and concat list (always delete these, whether successful or not)
                    for p_path in partial_video_paths:
                        if os.path.exists(p_path):
                            os.remove(p_path)
                    concat_list_path = os.path.join(tmp_dir, "concat_list.txt")
                    if os.path.exists(concat_list_path):
                        os.remove(concat_list_path)
                    # Logs are retained if gfpgan_successful_in_this_job is False
        else:
            print("\n--- Step 4: GFPGAN enhancement is disabled. ---", file=sys.stderr)

        print(f"\n--- Step 5: Muxing audio with '{os.path.basename(video_to_mux_path)}' ---", file=sys.stderr)
        with job_lock:
            job_queue[job_id]["progress"] = "Adding audio to final video..."

        final_ffmpeg_command = None
        if use_idle_animation and avatar_g and avatar_g.has_idle_animation:
            eff_idle_start_seconds = IDLE_START_SECONDS if idle_start_seconds is None else max(0.0, float(idle_start_seconds))
            eff_transition_frames = TRANSITION_FRAMES if transition_frames is None else max(0, int(transition_frames))
            delay_ms = (eff_idle_start_seconds + (eff_transition_frames / args_g.fps)) * 1000
            print(f"[FINAL_MUX] Muxing audio with a delay of {delay_ms:.2f} ms.", file=sys.stderr)
            final_ffmpeg_command = [
                "ffmpeg", "-y",
                "-i", video_to_mux_path,
                "-i", actual_audio_input_path,
                "-filter_complex", f"[1:a]adelay={int(delay_ms)}|{int(delay_ms)}[aout]",
                "-map", "0:v", "-map", "[aout]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-strict", "experimental",
                final_video_path
            ]
        else:
            print("[FINAL_MUX] Muxing audio directly (no delay).", file=sys.stderr)
            final_ffmpeg_command = [
                "ffmpeg", "-y",
                "-i", video_to_mux_path,
                "-i", actual_audio_input_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-strict", "experimental",
                final_video_path
            ]

        try:
            subprocess.run(final_ffmpeg_command, check=True, capture_output=True, text=True)
            print("Final FFMPEG Muxing Successful.", file=sys.stderr)
        except subprocess.CalledProcessError as e:
            print(f"!!! FINAL FFMPEG COMMAND FAILED: {e.stderr}", file=sys.stderr)
            raise e

        with job_lock:
            job_queue[job_id]["status"] = "completed"
            job_queue[job_id]["progress"] = "Video generation completed!"
            job_queue[job_id]["video_path"] = final_video_path
            job_queue[job_id]["gfpgan_successful"] = gfpgan_successful_in_this_job # Store final GFPGAN status
        print(f"Final video ready at: {final_video_path}", file=sys.stderr)
        return final_video_path

    except Exception as e:
        if 'video_writer' in locals() and video_writer.isOpened():
            video_writer.release()
        print(f"Error during job {job_id}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        with job_lock:
            job_queue[job_id]["status"] = "failed"
            job_queue[job_id]["progress"] = f"Error: {str(e)}"
            job_queue[job_id]["gfpgan_successful"] = False # If main job fails, GFPGAN is also considered failed for cleanup purposes.
        if os.path.exists(tmp_dir): shutil.rmtree(tmp_dir) # If the whole job failed, clean up everything
        raise e
        
def _run_inference_job_async(**kwargs):
    """
    Wrapper function to run the inference job in a separate thread.
    It transparently passes all keyword arguments to the main job function.
    """
    job_id = kwargs.get('job_id', 'unknown_job')
    try:
        # Pass all received keyword arguments directly to the main function
        _run_inference_job(**kwargs)
    except Exception as e:
        print(f"Async job {job_id} failed: {e}", file=sys.stderr)
        # The main job function already handles setting the job status to 'failed'

def cleanup_old_jobs():
    """
    Clean up old jobs that are more than 1 hour old and their temporary directories,
    including the initial uploaded audio file if present.
    This also handles temporary directories for GFPGAN failures that were retained.
    """
    current_time = time.time()
    with job_lock:
        jobs_to_remove = []
        for job_id, job_info in job_queue.items():
            # Remove jobs older than 1 hour
            if current_time - job_info.get("created_at", 0) > 3600:
                jobs_to_remove.append(job_id)
                
                # Clean up job's dedicated temporary directory
                tmp_dir_to_clean = job_info.get("tmp_dir", None)
                if tmp_dir_to_clean and os.path.exists(tmp_dir_to_clean):
                    try:
                        shutil.rmtree(tmp_dir_to_clean)
                        print(f"Cleaned up old job's tmp_dir: {tmp_dir_to_clean} (Job ID: {job_id})", file=sys.stderr)
                    except Exception as e:
                        print(f"Error cleaning up old job {job_id}'s tmp_dir: {e}", file=sys.stderr)
                
                # Clean up the initial uploaded audio file (from UPLOAD_FOLDER) if it was stored
                initial_audio_path = job_info.get("initial_audio_upload_path", None)
                if initial_audio_path and os.path.exists(initial_audio_path):
                    try:
                        os.remove(initial_audio_path)
                        print(f"Cleaned up old job's initial audio upload: {initial_audio_path} (Job ID: {job_id})", file=sys.stderr)
                    except Exception as e:
                        print(f"Error cleaning up old job {job_id}'s initial audio upload: {e}", file=sys.stderr)
        
        for job_id in jobs_to_remove:
            del job_queue[job_id]
        
        if jobs_to_remove:
            print(f"Cleaned up {len(jobs_to_remove)} old jobs and their associated files.", file=sys.stderr)

@torch.no_grad()
class Avatar:
    def __init__(self, avatar_id, args_ref):
        self.avatar_id = avatar_id
        self.args = args_ref
        self.base_path = os.path.join(musetalk_root_dir, f"results/{self.args.version}/avatars/{avatar_id}")
        
        # --- NEW: Idle Animation Properties ---
        self.idle_avatar_id = AVATAR_IDLE_MAP.get(avatar_id)
        self.idle_base_path = None
        self.has_idle_animation = False
        if self.idle_avatar_id:
            self.idle_base_path = os.path.join(musetalk_root_dir, f"results/{self.args.version}/avatars/{self.idle_avatar_id}")

        self.width = None
        self.height = None
        self.init_avatar_materials()

    def init_avatar_materials(self):
        print(f"--- Avatar '{self.avatar_id}' loading materials ---", file=sys.stderr)
        
        # Clear previous data
        self.input_latent_list_cycle = self.coord_list_cycle = self.mask_coords_list_cycle = self.frame_list_cycle = self.mask_list_cycle = None
        self.idle_latent_list_cycle = self.idle_coord_list_cycle = self.idle_frame_list_cycle = self.idle_mask_list_cycle = self.idle_mask_coords_list_cycle = None
        self.has_idle_animation = False
        gc.collect(); torch.cuda.empty_cache()

        try:
            # Load MAIN avatar assets
            print(f"Loading MAIN assets for {self.avatar_id}", file=sys.stderr)
            self.input_latent_list_cycle = torch.load(os.path.join(self.base_path, "latents.pt"), map_location='cpu')
            with open(os.path.join(self.base_path, "coords.pkl"), 'rb') as f: self.coord_list_cycle = pickle.load(f)
            with open(os.path.join(self.base_path, "mask_coords.pkl"), 'rb') as f: self.mask_coords_list_cycle = pickle.load(f)
            self.cycle_len = len(self.coord_list_cycle)
            img_paths = sorted(glob.glob(os.path.join(self.base_path, "full_imgs", '*.[jpJP][pnPN]*[gG]')), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
            self.frame_list_cycle = read_imgs(img_paths)
            mask_paths = sorted(glob.glob(os.path.join(self.base_path, "mask", "*.png")), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
            self.mask_list_cycle = read_imgs(mask_paths)

            if not self.frame_list_cycle: raise ValueError("No images found for main avatar.")
            self.height, self.width, _ = self.frame_list_cycle[0].shape
            
            # --- NEW: Load IDLE avatar assets if mapped ---
            if self.idle_base_path and os.path.exists(self.idle_base_path):
                print(f"Found idle mapping. Loading IDLE assets from {self.idle_avatar_id}", file=sys.stderr)
                self.idle_latent_list_cycle = torch.load(os.path.join(self.idle_base_path, "latents.pt"), map_location='cpu')
                with open(os.path.join(self.idle_base_path, "coords.pkl"), 'rb') as f: self.idle_coord_list_cycle = pickle.load(f)
                with open(os.path.join(self.idle_base_path, "mask_coords.pkl"), 'rb') as f: self.idle_mask_coords_list_cycle = pickle.load(f)
                idle_img_paths = sorted(glob.glob(os.path.join(self.idle_base_path, "full_imgs", '*.[jpJP][pnPN]*[gG]')), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                self.idle_frame_list_cycle = read_imgs(idle_img_paths)
                idle_mask_paths = sorted(glob.glob(os.path.join(self.idle_base_path, "mask", "*.png")), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
                self.idle_mask_list_cycle = read_imgs(idle_mask_paths)
                
                # Sanity check
                if self.idle_latent_list_cycle and self.idle_frame_list_cycle and self.idle_mask_coords_list_cycle: # Add check
                    self.has_idle_animation = True
                    print(f"--- Successfully loaded IDLE materials for {self.idle_avatar_id}. Transitions ENABLED. ---", file=sys.stderr)
                else:
                    print(f"--- WARNING: Failed to load some IDLE assets for {self.idle_avatar_id}. Transitions DISABLED. ---", file=sys.stderr)
            else:
                 print(f"--- NOTE: No idle animation assets found for {self.avatar_id}. Transitions DISABLED. ---", file=sys.stderr)

            print(f"--- Successfully loaded MAIN materials for {self.avatar_id}. ---", file=sys.stderr)

        except Exception as e:
            print(f"ERROR: Failed to load materials for avatar '{self.avatar_id}': {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise e

# Function to set the current avatar model
def _set_current_avatar(avatar_id):
    global avatar_g
    with avatar_lock:
        print(f"Attempting to set current avatar to: {avatar_id}", file=sys.stderr)
        try:
            new_avatar = Avatar(avatar_id, args_g)
            avatar_g = new_avatar
            print(f"Successfully set current avatar to: {avatar_id}", file=sys.stderr)
            return True, f"Avatar '{avatar_id}' loaded successfully."
        except Exception as e:
            error_msg = f"Failed to load avatar '{avatar_id}': {e}"
            print(error_msg, file=sys.stderr)
            return False, error_msg

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--avatar_id", type=str, required=True) # Initial avatar ID
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--version", type=str, default="v15")
    parser.add_argument("--config", type=str, default="configs/inference/realtime.yaml")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--whisper_dir", type=str, default="./models/whisper")
    parser.add_argument("--gfpgan_blend_start_y_ratio", type=float, default=0.45,
                    help="GFPGAN: Y-ratio where blending starts for lower-half enhancement.")
    parser.add_argument("--gfpgan_blend_end_y_ratio", type=float, default=0.55,
                        help="GFPGAN: Y-ratio where blending ends for lower-half enhancement.")
    args_g = parser.parse_args()

    # --- Load All Models (non-avatar specific) ---
    print("--- Initializing Common Models ---", file=sys.stderr)
    
    # Initialize OpenAI client only if API key is present
    if os.getenv("OPENAI_API_KEY"):
        openai_client_g = OpenAI()
        openai_available_g = True
        print("OpenAI client initialized.", file=sys.stderr)
    else:
        openai_client_g = None
        openai_available_g = False
        print("WARNING: OpenAI API key not found. OpenAI TTS will be disabled.", file=sys.stderr)

    device = torch.device(f"cuda:{args_g.gpu_id}" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if "cuda" in device.type else torch.float32 

    unet_path = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "unet.pth")
    unet_cfg = os.path.join(musetalk_root_dir, "models", f"musetalk{args_g.version.upper()}", "musetalk.json")
    vae, unet, pe = load_all_model(unet_path, "sd-vae", unet_cfg, device)
    timesteps = torch.tensor([0], device=device)
    pe.to(device, dtype=weight_dtype).eval()
    unet.model.to(device, dtype=weight_dtype).eval()
    if hasattr(vae, 'vae'):
        vae.vae.to(device, dtype=weight_dtype).eval()
    else:
        vae.to(device, dtype=weight_dtype).eval()
    
    whisper_dir_abs = os.path.join(musetalk_root_dir, args_g.whisper_dir)
    audio_processor_g = AudioProcessor(whisper_dir_abs)
    whisper_model_g = WhisperModel.from_pretrained(whisper_dir_abs).to(device,dtype=weight_dtype).eval()
    print("--- Common Models Loaded ---", file=sys.stderr)

    # --- Load Initial Avatar ---
    success, message = _set_current_avatar(args_g.avatar_id)
    if not success:
        print(f"CRITICAL ERROR: Initial avatar '{args_g.avatar_id}' failed to load: {message}", file=sys.stderr)
        sys.exit(1) # Exit if the initial avatar cannot be loaded

    # --- Start Flask Server ---
    app = Flask(__name__)
    
    # Start cleanup thread
    def periodic_cleanup():
        while True:
            time.sleep(300)  # Run every 5 minutes
            cleanup_old_jobs()
    
    cleanup_thread = threading.Thread(target=periodic_cleanup)
    cleanup_thread.daemon = True
    cleanup_thread.start()
    
    @app.route('/')
    def batch_index(): 
        elevenlabs_available = (eleven_api_key != "DUMMY_API_KEY_IF_NOT_SET")
        
        # --- NEW: Create idle availability dictionary for the frontend ---
        idle_availability = {avatar_id: (avatar_id in AVATAR_IDLE_MAP) for avatar_id in AVATAR_OPTIONS.values()}
        print(f"Passing idle availability to frontend: {idle_availability}", file=sys.stderr)

        return render_template_string(BATCH_MODE_HTML, 
                                      avatar_options=AVATAR_OPTIONS, 
                                      initial_avatar_id=avatar_g.avatar_id,
                                      elevenlabs_default_voice_id=ELEVENLABS_DEFAULT_VOICE_ID,
                                      elevenlabs_default_model_id=ELEVENLABS_DEFAULT_TTS_MODEL,
                                      openai_voices=OPENAI_VOICES, # Pass OpenAI voices
                                      openai_default_voice=OPENAI_DEFAULT_VOICE, # Pass default OpenAI voice
                                      openai_available=openai_available_g, # Pass OpenAI availability flag
                                      elevenlabs_available=elevenlabs_available, # Pass ElevenLabs availability flag
                                      idle_availability=idle_availability, # Pass new data
                                      idle_start_default=IDLE_START_SECONDS,
                                      idle_end_default=IDLE_END_SECONDS,
                                      idle_transition_default=TRANSITION_FRAMES,
                                      enable_gfpgan_default=ENABLE_GFPGAN_ENHANCEMENT,
                                      num_gfpgan_processes=NUM_GFPGAN_PROCESSES) # NEW: Pass num_gfpgan_processes

    @app.route('/set_avatar', methods=['POST'])
    def set_avatar_route():
        data = request.get_json()
        avatar_id = data.get('avatar_id')
        if not avatar_id:
            return jsonify({"error": "Avatar ID is required."}), 400
        
        # Check if the avatar ID is valid from our predefined options
        if avatar_id not in AVATAR_OPTIONS.values():
            return jsonify({"error": f"Invalid avatar ID: {avatar_id}"}), 400

        success, message = _set_current_avatar(avatar_id)
        if success:
            return jsonify({"message": message}), 200
        else:
            return jsonify({"error": message}), 500

    @app.route('/generate', methods=['POST'])
    def generate_video_route():
        job_id = uuid.uuid4().hex

        # Initialize all possible parameters
        text_input = None
        initial_uploaded_audio_path = None
        tts_provider = 'openai'
        elevenlabs_voice_id = None
        elevenlabs_model_id = None
        openai_voice = None
        use_idle_animation = False
        idle_start_seconds = None
        idle_end_seconds = None
        transition_frames = None
        enable_gfpgan = None

        # Determine input type and parse parameters
        if request.content_type and "multipart/form-data" in request.content_type:
            use_idle_animation = request.form.get('use_idle_animation', 'false').lower() == 'true'
            # Optional tuning params
            try:
                if 'idle_start_seconds' in request.form:
                    idle_start_seconds = float(request.form.get('idle_start_seconds'))
                if 'idle_end_seconds' in request.form:
                    idle_end_seconds = float(request.form.get('idle_end_seconds'))
                if 'transition_frames' in request.form:
                    transition_frames = int(request.form.get('transition_frames'))
            except Exception:
                pass
            if 'enable_gfpgan' in request.form:
                enable_gfpgan = request.form.get('enable_gfpgan', 'true').lower() == 'true'
            audio_file = request.files.get('audio_file')
            if not audio_file or audio_file.filename == '':
                return jsonify({"error": "No audio file provided or file is empty"}), 400

            original_filename = secure_filename(audio_file.filename)
            initial_uploaded_audio_path = os.path.join(UPLOAD_FOLDER, f"upload_{job_id}_{original_filename}")
            audio_file.save(initial_uploaded_audio_path)
        else:
            # Assume JSON for text input
            data = request.get_json() or {}
            use_idle_animation = data.get('use_idle_animation', False)
            # Optional tuning params
            try:
                if 'idle_start_seconds' in data and data.get('idle_start_seconds') is not None:
                    idle_start_seconds = float(data.get('idle_start_seconds'))
                if 'idle_end_seconds' in data and data.get('idle_end_seconds') is not None:
                    idle_end_seconds = float(data.get('idle_end_seconds'))
                if 'transition_frames' in data and data.get('transition_frames') is not None:
                    transition_frames = int(data.get('transition_frames'))
            except Exception:
                pass
            if 'enable_gfpgan' in data:
                enable_gfpgan = bool(data.get('enable_gfpgan'))
            text_input = data.get('text')
            if not text_input or not text_input.strip():
                return jsonify({"error": "Text input is required."}), 400

            tts_provider = data.get('tts_provider', 'openai')
            elevenlabs_voice_id = data.get('elevenlabs_voice_id')
            elevenlabs_model_id = data.get('elevenlabs_model_id')
            openai_voice = data.get('openai_voice')

            # Validation
            if tts_provider not in ['openai', 'elevenlabs']:
                return jsonify({"error": f"Invalid TTS provider: {tts_provider}."}), 400
            if tts_provider == 'openai' and not openai_available_g:
                return jsonify({"error": "OpenAI TTS not configured on server."}), 400
            if tts_provider == 'elevenlabs' and (eleven_api_key is None or eleven_api_key == "DUMMY_API_KEY_IF_NOT_SET"):
                return jsonify({"error": "ElevenLabs TTS not configured on server."}), 400

        # Debug logs
        print(f"[DEBUG_LOG] Request received for job {job_id}. 'use_idle_animation' is set to: {use_idle_animation}", file=sys.stderr)
        if idle_start_seconds is not None:
            print(f"[DEBUG_LOG] idle_start_seconds: {idle_start_seconds}", file=sys.stderr)
        if idle_end_seconds is not None:
            print(f"[DEBUG_LOG] idle_end_seconds: {idle_end_seconds}", file=sys.stderr)
        if transition_frames is not None:
            print(f"[DEBUG_LOG] transition_frames: {transition_frames}", file=sys.stderr)
        if enable_gfpgan is not None:
            print(f"[DEBUG_LOG] enable_gfpgan: {enable_gfpgan}", file=sys.stderr)

        # Initialize job in queue
        with job_lock:
            job_queue[job_id] = {
                "status": "queued", "progress": "Job queued...", "video_path": None,
                "created_at": time.time(), "tmp_dir": None, "gfpgan_successful": True # NEW: Initialize GFPGAN status
            }
            if initial_uploaded_audio_path:
                job_queue[job_id]["initial_audio_upload_path"] = initial_uploaded_audio_path

        # Start worker thread
        thread_args = {
            'job_id': job_id,
            'text_input': text_input,
            'uploaded_audio_path': initial_uploaded_audio_path,
            'tts_provider': tts_provider,
            'elevenlabs_voice_id': elevenlabs_voice_id,
            'elevenlabs_model_id': elevenlabs_model_id,
            'openai_voice': openai_voice,
            'use_idle_animation': use_idle_animation,
            'idle_start_seconds': idle_start_seconds,
            'idle_end_seconds': idle_end_seconds,
            'transition_frames': transition_frames,
            'use_gfpgan': enable_gfpgan
        }

        thread = threading.Thread(target=_run_inference_job_async, kwargs=thread_args)
        thread.daemon = True
        thread.start()

        return jsonify({"job_id": job_id, "message": "Video generation started"}), 202

    @app.route('/job_status/<job_id>', methods=['GET'])
    def get_job_status(job_id):
        with job_lock:
            if job_id not in job_queue:
                return jsonify({"error": "Job not found"}), 404
            
            job_info = job_queue[job_id].copy()
        
        return jsonify({
            "job_id": job_id,
            "status": job_info["status"],
            "progress": job_info["progress"]
        })

    @app.route('/download_video/<job_id>', methods=['GET'])
    def download_video(job_id):
        with job_lock:
            if job_id not in job_queue:
                return jsonify({"error": "Job not found"}), 404
            
            job_info = job_queue[job_id]
            if job_info["status"] != "completed":
                return jsonify({"error": "Job not completed yet"}), 400
            
            video_path = job_info["video_path"]
            tmp_dir_to_clean = job_info.get("tmp_dir") # Retrieve job's tmp_dir for cleanup
            initial_audio_upload_path = job_info.get("initial_audio_upload_path") # Retrieve initial upload for cleanup
            gfpgan_successful = job_info.get("gfpgan_successful", True) # NEW: Get GFPGAN success status
        
        if not video_path or not os.path.exists(video_path):
            return jsonify({"error": "Video file not found"}), 404
        
        @after_this_request
        def cleanup(response):
            try:
                # Clean up job from memory (always remove job entry)
                with job_lock:
                    if job_id in job_queue:
                        del job_queue[job_id]
                
                # Conditional cleanup of temporary processing directory
                if tmp_dir_to_clean and os.path.exists(tmp_dir_to_clean):
                    if gfpgan_successful: # NEW: Only delete tmp_dir if GFPGAN was fully successful
                        shutil.rmtree(tmp_dir_to_clean)
                        print(f"Cleaned up temporary processing directory: {tmp_dir_to_clean} (GFPGAN successful)", file=sys.stderr)
                    else:
                        print(f"Retaining temporary processing directory for debugging (GFPGAN failed): {tmp_dir_to_clean}", file=sys.stderr)
                        print(f"Logs for GFPGAN subprocesses can be found here. This directory will be automatically cleaned up by the periodic cleanup after 1 hour.", file=sys.stderr)

                # Clean up the initial uploaded audio file if it exists (always delete this)
                if initial_audio_upload_path and os.path.exists(initial_audio_upload_path):
                    os.remove(initial_audio_upload_path)
                    print(f"Cleaned up initial uploaded audio file: {initial_audio_upload_path}", file=sys.stderr)

            except Exception as error:
                print(f"Error during post-request cleanup for job {job_id}: {error}", file=sys.stderr)
            return response

        return send_file(video_path, as_attachment=True, download_name='output.mp4', mimetype='video/mp4')

    @app.route('/health', methods=['GET'])
    def health_check():
        """Health check endpoint"""
        with job_lock:
            active_jobs = sum(1 for job in job_queue.values() if job["status"] in ["queued", "processing"])
        
        return jsonify({
            "status": "healthy",
            "active_jobs": active_jobs,
            "total_jobs": len(job_queue)
        })

    print(f"--- Starting Batch Server on http://0.0.0.0:{args_g.http_port} ---", file=sys.stderr)
    app.run(host='0.0.0.0', port=args_g.http_port, debug=False)
