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

GFPGAN_PYTHON_PATH = "/workspace/anaconda3/envs/gfpgan/bin/python"
GFPGAN_SCRIPT_PATH = "/workspace/gfpgan_processor.py"
ENABLE_GFPGAN_ENHANCEMENT = True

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

            #status { text-align: left; }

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

        // --- Data Passed from Flask Backend ---
        const openaiAvailable = {{ openai_available | tojson }};
        const elevenlabsAvailable = {{ elevenlabs_available | tojson }};
        const idleAvailability = {{ idle_availability | tojson }}; // NEW

        // --- State Variables ---
        let currentObjectUrl = null;
        let currentJobId = null;
        let pollInterval = null;
        let currentInputMode = 'text';
        let currentTtsProvider = 'openai';

        // --- Functions ---
        
        function setUIEnabled(enabled) {
            avatarSelect.disabled = !enabled;
            // NEW: Also disable idle checkbox when UI is disabled
            idleCheckbox.disabled = !enabled || !idleAvailability[avatarSelect.value];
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
            if (idleAvailability[avatarId]) {
                console.log(`Avatar ${avatarId} supports idle animation. Enabling option.`);
                idleAnimationGroup.style.display = 'block';
                idleCheckbox.disabled = false;
            } else {
                console.log(`Avatar ${avatarId} does not support idle animation. Disabling option.`);
                idleAnimationGroup.style.display = 'none';
                idleCheckbox.checked = false; // Uncheck if not available
                idleCheckbox.disabled = true;
            }
        }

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
        }

        function pollJobStatus(jobId) {
            if (pollInterval) clearInterval(pollInterval);
            let pollAttempts = 0;
            const maxPollAttempts = 300;
            
            pollInterval = setInterval(async () => {
                pollAttempts++;
                
                if (pollAttempts > maxPollAttempts) {
                    clearInterval(pollInterval);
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
        });

        form.addEventListener('submit', async (e) => {
            e.preventDefault();

            setUIEnabled(false);
            spinner.style.display = 'block';
            statusDiv.textContent = 'Starting video generation...';
            resultsContainer.style.display = 'none';

            if (currentObjectUrl) {
                window.URL.revokeObjectURL(currentObjectUrl);
                videoPlayer.src = '';
            }

            let fetchOptions = {};
            let inputValid = false;
            
            // --- CRITICAL FIX: Read the checkbox state ONCE at the start ---
            const useIdle = idleCheckbox.checked && !idleCheckbox.disabled;
            console.log("Submit button clicked. Use idle animation:", useIdle); // For browser console debugging

            if (currentInputMode === 'text') {
                const text = textInput.value.trim();
                if (text) {
                    // Create the payload object
                    const payload = { 
                        text: text, 
                        tts_provider: currentTtsProvider,
                        use_idle_animation: useIdle // Use the variable here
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
                } else {
                    statusDiv.textContent = "Please enter some text.";
                }
            } else { // 'audio'
                const audioFile = audioFileInput.files[0];
                if (audioFile) {
                    const formData = new FormData();
                    formData.append('audio_file', audioFile);
                    formData.append('use_idle_animation', useIdle); // Use the variable here
                    
                    fetchOptions = {
                        method: 'POST',
                        body: formData
                    };
                    inputValid = true;
                } else {
                    statusDiv.textContent = "Please select an audio file.";
                }
            }

            if (!inputValid) {
                setUIEnabled(true);
                spinner.style.display = 'none';
                return;
            }

            try {
                const response = await fetch('/generate', fetchOptions);

                if (response.ok) {
                    const data = await response.json();
                    currentJobId = data.job_id;
                    statusDiv.textContent = 'Video generation started. Please wait...';
                    pollJobStatus(currentJobId);
                } else {
                    const error = await response.json();
                    statusDiv.textContent = `Error: ${error.error || 'Unknown server error'}`;
                    console.error('Generation error:', error);
                    setUIEnabled(true);
                    spinner.style.display = 'none';
                }
            } catch (error) {
                statusDiv.textContent = 'An unexpected error occurred. Check the console.';
                console.error('An unexpected error occurred:', error);
                setUIEnabled(true);
                spinner.style.display = 'none';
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
        }

        initialize();
    </script>
</body>
</html>
"""

# --- NEW HELPER FUNCTION for Latent Interpolation ---
def _interpolate_latents(latent_a, latent_b, num_steps):
    """Linearly interpolates between two latent vectors."""
    if num_steps <= 0:
        return []
    # Ensure latents are on the same device for lerp
    device = latent_a.device
    latent_b = latent_b.to(device)
    
    ratios = torch.linspace(0, 1, num_steps, device=device)
    interpolated_latents = []
    for ratio in ratios:
        # lerp returns a new tensor, already on the correct device
        inter_latent = torch.lerp(latent_a, latent_b, ratio)
        interpolated_latents.append(inter_latent)
    return interpolated_latents

def _run_inference_job(job_id, text_input=None, uploaded_audio_path=None, 
                       tts_provider='openai', elevenlabs_voice_id=None, elevenlabs_model_id=None,
                       openai_voice=None, use_idle_animation=False):
    """
    Main logic for generating a video, with a conditional workflow for idle animations.
    """
    tmp_dir = os.path.join("/tmp/musetalk_batch", job_id)
    os.makedirs(tmp_dir, exist_ok=True)
    print(f"--- Starting Inference Job {job_id} ---")
    print(f"Parameters: use_idle_animation={use_idle_animation}")

    with job_lock:
        job_queue[job_id]["status"] = "processing"
        job_queue[job_id]["progress"] = "Initializing job..."
        job_queue[job_id]["tmp_dir"] = tmp_dir

    actual_audio_input_path = None
    tts_output_path = os.path.join(tmp_dir, "tts_output.mp3")
    video_only_path = os.path.join(tmp_dir, "video_only.mp4")
    initial_video_path = os.path.join(tmp_dir, "initial_video.mp4")
    final_video_path = os.path.join(tmp_dir, "final_output.mp4")

    try:
        # --- Step 1: Prepare Audio Input (TTS or Upload) ---
        # vvv THIS IS THE CORRECTED SECTION vvv
        if uploaded_audio_path:
            # Use uploaded audio directly
            print(f"Step 1: Using uploaded audio file: {uploaded_audio_path}")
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
                print(f"Step 1: Running OpenAI TTS API with voice '{effective_openai_voice}' for text: '{text_input[:50]}...'")
                
                global openai_client_g, openai_available_g
                if not openai_available_g:
                    raise RuntimeError("OpenAI API key not set or client not initialized. Cannot use OpenAI TTS.")

                response = openai_client_g.audio.speech.create(model="tts-1", voice=effective_openai_voice, input=text_input)
                response.stream_to_file(tts_output_path)
                if not os.path.exists(tts_output_path):
                    raise RuntimeError("OpenAI TTS API failed to produce an audio file.")
                print(f"OpenAI TTS complete. Audio saved to {tts_output_path}")
                actual_audio_input_path = tts_output_path

            elif tts_provider == 'elevenlabs':
                print(f"Step 1: Running ElevenLabs TTS for text: '{text_input[:50]}...'")
                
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
            
                print(f"ElevenLabs TTS complete. Audio saved to {tts_output_path}")
                actual_audio_input_path = tts_output_path
            else:
                raise ValueError(f"Unknown TTS provider: {tts_provider}")
        else:
            raise ValueError("Either 'text_input' or 'uploaded_audio_path' must be provided.")
        
        if not actual_audio_input_path or not os.path.exists(actual_audio_input_path):
            raise RuntimeError("Audio input path is not valid or file does not exist.")
        
        # --- Step 2: Get Audio Features ---
        with job_lock:
            job_queue[job_id]["progress"] = "Processing audio features..."
        list_of_feature_tensors, librosa_length = audio_processor_g.get_audio_feature(actual_audio_input_path, weight_dtype=weight_dtype)
        whisper_chunks = audio_processor_g.get_whisper_chunk(list_of_feature_tensors, device, weight_dtype, whisper_model_g, librosa_length, fps=float(args_g.fps))

        # --- MAIN CONDITIONAL BRANCH ---
        if use_idle_animation and avatar_g and avatar_g.has_idle_animation:
            print("[IDLE_WORKFLOW] Idle animation requested and available. Executing enhanced workflow.")
            
            # === HYBRID WORKFLOW WITH TRANSITIONS ===
            with job_lock: job_queue[job_id]["progress"] = "Generating talking latents..."
            talk_latents = []
            with avatar_lock:
                datagen_for_latents = datagen(whisper_chunks, avatar_g.input_latent_list_cycle, args_g.batch_size)
                for _, (whisper_batch, latent_batch) in tqdm(enumerate(datagen_for_latents), desc="Generating Talking Latents"):
                    lat_b = latent_batch.to(device, dtype=unet.model.dtype)
                    pred_lat = unet.model(lat_b, timesteps, encoder_hidden_states=pe(whisper_batch.to(device))).sample
                    for latent in pred_lat:
                        talk_latents.append(latent.cpu())

            with job_lock: job_queue[job_id]["progress"] = "Assembling transitions..."
            print("[IDLE_WORKFLOW] Assembling master latent and material sequences...")
            
            num_start_frames = int(IDLE_START_SECONDS * args_g.fps)
            num_end_frames = int(IDLE_END_SECONDS * args_g.fps)

            # --- Create Interpolated Latents for Transitions (DEFINITIVE FIX v2) ---
            
            # START of transition: The neutral, closed-mouth REFERENCE latent from the talking avatar's assets.
            latent_A_8_channel = avatar_g.input_latent_list_cycle[0] 
            latent_B_3D_4_channel = talk_latents[0]
            latent_C_3D_4_channel = talk_latents[-1]
            # END of transition: We return to the same neutral talking latent.
            latent_D_8_channel = avatar_g.input_latent_list_cycle[0]

            print("[IDLE_DEBUG] Creating transitions using the REFERENCE POSE latent (channels 4-7) for clean start/end points.")

            # vvvvvvvvvvvvvv  THE CRITICAL FIX IS HERE vvvvvvvvvvvvvv
            # We need channels 4-7, which represent the clean reference pose, NOT channels 0-3 (the masked mouth).
            latent_A_4_channel = latent_A_8_channel[:, 4:, :, :]
            latent_D_4_channel = latent_D_8_channel[:, 4:, :, :]
            # ^^^^^^^^^^^^^^  THE CRITICAL FIX IS HERE ^^^^^^^^^^^^^^

            latent_B_4_channel = latent_B_3D_4_channel.unsqueeze(0)
            latent_C_4_channel = latent_C_3D_4_channel.unsqueeze(0)

            latent_A = latent_A_4_channel.to(device, dtype=torch.float32)
            latent_B = latent_B_4_channel.to(device, dtype=torch.float32)
            latent_C = latent_C_4_channel.to(device, dtype=torch.float32)
            latent_D = latent_D_4_channel.to(device, dtype=torch.float32)

            transition_ab_latents = _interpolate_latents(latent_A, latent_B, TRANSITION_FRAMES)
            transition_cd_latents = _interpolate_latents(latent_C, latent_D, TRANSITION_FRAMES)

            # --- Final Assembly and Decode Loop (Logic is now correct) ---
            generated_frames = []
            main_cycle_len = avatar_g.cycle_len
            idle_cycle_len = len(avatar_g.idle_frame_list_cycle)

            total_frames = num_start_frames + TRANSITION_FRAMES + len(talk_latents) + TRANSITION_FRAMES + num_end_frames
            print(f"[IDLE_WORKFLOW] Total frames to generate: {total_frames}")

            for i in tqdm(range(total_frames), desc="Generating Final Video"):
                if i < num_start_frames:
                    # --- MODE: IDLE (START) ---
                    eff_idx = i % idle_cycle_len
                    frame = copy.deepcopy(avatar_g.idle_frame_list_cycle[eff_idx])
                    generated_frames.append(frame)
                    continue

                elif i < num_start_frames + TRANSITION_FRAMES:
                    # --- MODE: TRANSITION (IDLE -> TALK) ---
                    trans_idx = i - num_start_frames
                    latent = transition_ab_latents[trans_idx]
                    bbox = avatar_g.coord_list_cycle[0]
                    ori_frame = copy.deepcopy(avatar_g.frame_list_cycle[0])
                    lip_mask = avatar_g.mask_list_cycle[0]
                    mask_crop_box = avatar_g.mask_coords_list_cycle[0]
                
                elif i < num_start_frames + TRANSITION_FRAMES + len(talk_latents):
                    # --- MODE: TALKING ---
                    talk_idx = i - (num_start_frames + TRANSITION_FRAMES)
                    latent_3d = talk_latents[talk_idx]
                    latent = latent_3d.unsqueeze(0)
                    eff_idx = talk_idx % main_cycle_len
                    bbox = avatar_g.coord_list_cycle[eff_idx]
                    ori_frame = copy.deepcopy(avatar_g.frame_list_cycle[eff_idx])
                    lip_mask = avatar_g.mask_list_cycle[eff_idx]
                    mask_crop_box = avatar_g.mask_coords_list_cycle[eff_idx]

                elif i < num_start_frames + TRANSITION_FRAMES + len(talk_latents) + TRANSITION_FRAMES:
                    # --- MODE: TRANSITION (TALK -> IDLE) ---
                    trans_idx = i - (num_start_frames + TRANSITION_FRAMES + len(talk_latents))
                    latent = transition_cd_latents[trans_idx]
                    bg_eff_idx = (len(talk_latents) - 1) % main_cycle_len
                    bbox = avatar_g.coord_list_cycle[bg_eff_idx]
                    ori_frame = copy.deepcopy(avatar_g.frame_list_cycle[bg_eff_idx])
                    lip_mask = avatar_g.mask_list_cycle[bg_eff_idx]
                    mask_crop_box = avatar_g.mask_coords_list_cycle[bg_eff_idx]

                else:
                    # --- MODE: IDLE (END) ---
                    idle_end_idx = i - (num_start_frames + TRANSITION_FRAMES + len(talk_latents) + TRANSITION_FRAMES)
                    eff_idx = idle_end_idx % idle_cycle_len
                    frame = copy.deepcopy(avatar_g.idle_frame_list_cycle[eff_idx])
                    generated_frames.append(frame)
                    continue

                # --- Common Blending Logic for TALK and TRANSITION modes ---
                latent_for_decode = latent.to(device, dtype=weight_dtype)
                recon_face = vae.decode_latents(latent_for_decode)[0]
                
                x1,y1,x2,y2 = map(int,bbox)
                w,h = x2-x1, y2-y1

                resized_vae = cv2.resize(recon_face.astype(np.uint8), (w,h)) if w>0 and h>0 else None
                output_frame = get_image_blending(ori_frame, resized_vae, bbox, lip_mask, mask_crop_box)
                generated_frames.append(output_frame)

            # D. Encode video and Mux Audio with Delay
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(video_only_path, fourcc, args_g.fps, (avatar_g.width, avatar_g.height))
            for frame in generated_frames:
                video_writer.write(frame)
            video_writer.release()
            
            with job_lock:
                job_queue[job_id]["progress"] = "Adding audio with delay..."
            delay_ms = (IDLE_START_SECONDS + (TRANSITION_FRAMES / args_g.fps)) * 1000
            print(f"[IDLE_WORKFLOW] Muxing audio with a delay of {delay_ms:.2f} ms.")

            ffmpeg_command = [
                "ffmpeg", "-y",
                "-i", video_only_path,
                "-i", actual_audio_input_path,
                "-filter_complex", f"[1:a]adelay={int(delay_ms)}|{int(delay_ms)}[aout]",
                "-map", "0:v",
                "-map", "[aout]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-strict", "experimental",
                initial_video_path
            ]
        else:
            print("[ORIGINAL_WORKFLOW] Idle animation not requested or not available. Executing original workflow.")
            
            # === ORIGINAL WORKFLOW (PRESERVED) ===
            with job_lock:
                job_queue[job_id]["progress"] = "Generating video frames..."
            datagen_for_frames = datagen(whisper_chunks, avatar_g.input_latent_list_cycle, args_g.batch_size)
            generated_frames = []
            frames_expected = len(whisper_chunks)

            for i_batch, (whisper_batch, latent_batch) in tqdm(enumerate(datagen_for_frames), total=math.ceil(frames_expected / args_g.batch_size), desc="Generating Frames"):
                audio_feat = pe(whisper_batch.to(device))
                lat_b = latent_batch.to(device, dtype=unet.model.dtype)
                pred_lat = unet.model(lat_b, timesteps, encoder_hidden_states=audio_feat).sample
                recon_frames = vae.decode_latents(pred_lat.to(vae.vae.dtype))
                for frame_idx_in_batch, vae_out_tensor in enumerate(recon_frames):
                    curr_frame_idx = (i_batch * args_g.batch_size) + frame_idx_in_batch
                    if curr_frame_idx >= frames_expected:
                        break
                    eff_cycle_idx = curr_frame_idx % avatar_g.cycle_len
                    bbox, ori_frame, lip_mask, mask_crop_box = avatar_g.coord_list_cycle[eff_cycle_idx], copy.deepcopy(avatar_g.frame_list_cycle[eff_cycle_idx]), avatar_g.mask_list_cycle[eff_cycle_idx], avatar_g.mask_coords_list_cycle[eff_cycle_idx]
                    x1,y1,x2,y2 = map(int,bbox)
                    w,h = x2-x1, y2-y1
                    resized_vae = cv2.resize(vae_out_tensor.astype(np.uint8), (w,h)) if w>0 and h>0 else None
                    output_frame = get_image_blending(ori_frame, resized_vae, bbox, lip_mask, mask_crop_box) if resized_vae is not None else ori_frame
                    generated_frames.append(output_frame)
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(video_only_path, fourcc, args_g.fps, (avatar_g.width, avatar_g.height))
            for frame in generated_frames: video_writer.write(frame)
            video_writer.release()

            with job_lock: job_queue[job_id]["progress"] = "Combining audio and video..."
            print("[ORIGINAL_WORKFLOW] Muxing audio directly (no delay).")
            ffmpeg_command = [
                "ffmpeg", "-y",
                "-i", video_only_path,
                "-i", actual_audio_input_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-strict", "experimental",
                initial_video_path
            ]
        
        # --- Final Steps (Common to both workflows) ---
        gc.collect(); torch.cuda.empty_cache()
        try:
            subprocess.run(ffmpeg_command, check=True, capture_output=True, text=True)
            print("FFMPEG Muxing Successful.")
        except subprocess.CalledProcessError as e:
            print(f"!!! FFMPEG COMMAND FAILED: {e.stderr}", file=sys.stderr)
            raise e
        
        if ENABLE_GFPGAN_ENHANCEMENT:
            print("\n--- Step 5: Starting GFPGAN Face Enhancement ---")
            with job_lock:
                job_queue[job_id]["progress"] = "Enhancing video quality..."
            
            if not os.path.exists(GFPGAN_PYTHON_PATH) or not os.path.exists(GFPGAN_SCRIPT_PATH):
                print("!!! WARNING: GFPGAN Python/script not found. Skipping enhancement.", file=sys.stderr)
                shutil.copy(initial_video_path, final_video_path) # Fallback
            else:
                gfpgan_command = [
                    GFPGAN_PYTHON_PATH,
                    GFPGAN_SCRIPT_PATH,
                    "--input", initial_video_path,
                    "--output", final_video_path,
                     "--blend_start_y_ratio", str(args_g.gfpgan_blend_start_y_ratio),
                    "--blend_end_y_ratio", str(args_g.gfpgan_blend_end_y_ratio)
                ]
                print(f"Executing command: {' '.join(gfpgan_command)}")
                try:
                    result = subprocess.run(gfpgan_command, check=True, capture_output=True, text=True)
                    print("--- GFPGAN Enhancement Successful ---")
                except subprocess.CalledProcessError as e:
                    print("!!! GFPGAN SCRIPT FAILED. The original video will be used. !!!", file=sys.stderr)
                    print(f"!!! GFPGAN Error (STDERR):\n{e.stderr}", file=sys.stderr)
                    shutil.copy(initial_video_path, final_video_path) # Fallback to original video
        else:
            print("\n--- GFPGAN enhancement is disabled. Using original video. ---")
            shutil.copy(initial_video_path, final_video_path)

        with job_lock:
            job_queue[job_id]["status"] = "completed"
            job_queue[job_id]["progress"] = "Video generation completed!"
            job_queue[job_id]["video_path"] = final_video_path
        print(f"Final video ready at: {final_video_path}")
        return final_video_path

    except Exception as e:
        print(f"Error during job {job_id}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        with job_lock:
            job_queue[job_id]["status"] = "failed"
            job_queue[job_id]["progress"] = f"Error: {str(e)}"
        if os.path.exists(tmp_dir): shutil.rmtree(tmp_dir)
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
                        print(f"Cleaned up job's tmp_dir for old job {job_id}: {tmp_dir_to_clean}", file=sys.stderr)
                    except Exception as e:
                        print(f"Error cleaning up old job {job_id}'s tmp_dir: {e}", file=sys.stderr)
                
                # Clean up the initial uploaded audio file (from UPLOAD_FOLDER) if it was stored
                initial_audio_path = job_info.get("initial_audio_upload_path", None)
                if initial_audio_path and os.path.exists(initial_audio_path):
                    try:
                        os.remove(initial_audio_path)
                        print(f"Cleaned up initial uploaded audio file for old job {job_id}: {initial_audio_path}", file=sys.stderr)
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
            print(f"Loading MAIN assets for {self.avatar_id}")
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
                print(f"Found idle mapping. Loading IDLE assets from {self.idle_avatar_id}")
                self.idle_latent_list_cycle = torch.load(os.path.join(self.idle_base_path, "latents.pt"), map_location='cpu')
                with open(os.path.join(self.idle_base_path, "coords.pkl"), 'rb') as f: self.idle_coord_list_cycle = pickle.load(f)
                # vvv --- ADD THIS LINE --- vvv
                with open(os.path.join(self.idle_base_path, "mask_coords.pkl"), 'rb') as f: self.idle_mask_coords_list_cycle = pickle.load(f)
                # ^^^ ------------------- ^^^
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
        print(f"Passing idle availability to frontend: {idle_availability}")

        return render_template_string(BATCH_MODE_HTML, 
                                      avatar_options=AVATAR_OPTIONS, 
                                      initial_avatar_id=avatar_g.avatar_id,
                                      elevenlabs_default_voice_id=ELEVENLABS_DEFAULT_VOICE_ID,
                                      elevenlabs_default_model_id=ELEVENLABS_DEFAULT_TTS_MODEL,
                                      openai_voices=OPENAI_VOICES, # Pass OpenAI voices
                                      openai_default_voice=OPENAI_DEFAULT_VOICE, # Pass default OpenAI voice
                                      openai_available=openai_available_g, # Pass OpenAI availability flag
                                      elevenlabs_available=elevenlabs_available, # Pass ElevenLabs availability flag
                                      idle_availability=idle_availability) # Pass new data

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

    # @app.route('/generate', methods=['POST'])
    # def generate_video_route():
    #     job_id = uuid.uuid4().hex
        
    #     # Initialize all possible parameters
    #     text_input = None
    #     initial_uploaded_audio_path = None
    #     tts_provider = 'openai'
    #     elevenlabs_voice_id = None
    #     elevenlabs_model_id = None
    #     openai_voice = None
    #     use_idle_animation = False
    
    #     # Determine input type and parse parameters
    #     if request.content_type and "multipart/form-data" in request.content_type:
    #         use_idle_animation = request.form.get('use_idle_animation', 'false').lower() == 'true'
    #         audio_file = request.files.get('audio_file')
    #         if not audio_file or audio_file.filename == '':
    #             return jsonify({"error": "No audio file provided or file is empty"}), 400
            
    #         original_filename = secure_filename(audio_file.filename)
    #         initial_uploaded_audio_path = os.path.join(UPLOAD_FOLDER, f"upload_{job_id}_{original_filename}")
    #         audio_file.save(initial_uploaded_audio_path)
    #     else: # Assume JSON for text input
    #         data = request.get_json()
    #         use_idle_animation = data.get('use_idle_animation', False)
    #         text_input = data.get('text')
    #         if not text_input or not text_input.strip(): 
    #             return jsonify({"error": "Text input is required."}), 400
            
    #         tts_provider = data.get('tts_provider', 'openai')
    #         elevenlabs_voice_id = data.get('elevenlabs_voice_id')
    #         elevenlabs_model_id = data.get('elevenlabs_model_id')
    #         openai_voice = data.get('openai_voice')
    
    #         # Validation (this part is good)
    #         if tts_provider not in ['openai', 'elevenlabs']:
    #             return jsonify({"error": f"Invalid TTS provider: {tts_provider}."}), 400
    #         if tts_provider == 'openai' and not openai_available_g:
    #             return jsonify({"error": "OpenAI TTS not configured on server."}), 400
    #         if tts_provider == 'elevenlabs' and (eleven_api_key is None or eleven_api_key == "DUMMY_API_KEY_IF_NOT_SET"):
    #             return jsonify({"error": "ElevenLabs TTS not configured on server."}), 400
                
    #     # Initialize job in queue (this part is good)
    #     with job_lock:
    #         job_queue[job_id] = {
    #             "status": "queued", "progress": "Job queued...", "video_path": None,
    #             "created_at": time.time(), "tmp_dir": None
    #         }
    #         if initial_uploaded_audio_path:
    #             job_queue[job_id]["initial_audio_upload_path"] = initial_uploaded_audio_path
    
    #     # vvv --- THE CORRECTED THREAD CALL --- vvv
    #     # This structure is more robust.
    #     thread_args = {
    #         'job_id': job_id,
    #         'text_input': text_input,
    #         'uploaded_audio_path': initial_uploaded_audio_path,
    #         'tts_provider': tts_provider,
    #         'elevenlabs_voice_id': elevenlabs_voice_id,
    #         'elevenlabs_model_id': elevenlabs_model_id,
    #         'openai_voice': openai_voice,
    #         'use_idle_animation': True
    #     }
        
    #     thread = threading.Thread(target=_run_inference_job_async, kwargs=thread_args)
    #     # ^^^ ----------------------------------- ^^^
    
    #     thread.daemon = True
    #     thread.start()
        
    #     return jsonify({"job_id": job_id, "message": "Video generation started"}), 202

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
    
        # Determine input type and parse parameters
        if request.content_type and "multipart/form-data" in request.content_type:
            use_idle_animation = request.form.get('use_idle_animation', 'false').lower() == 'true'
            audio_file = request.files.get('audio_file')
            if not audio_file or audio_file.filename == '':
                return jsonify({"error": "No audio file provided or file is empty"}), 400
            
            original_filename = secure_filename(audio_file.filename)
            initial_uploaded_audio_path = os.path.join(UPLOAD_FOLDER, f"upload_{job_id}_{original_filename}")
            audio_file.save(initial_uploaded_audio_path)
        else: # Assume JSON for text input
            data = request.get_json()
            use_idle_animation = data.get('use_idle_animation', False)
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

        # vvv --- ADD THIS DEBUG LOG --- vvv
        print(f"[DEBUG_LOG] Request received for job {job_id}. 'use_idle_animation' is set to: {use_idle_animation}")
        # ^^^ --------------------------- ^^^
                
        # Initialize job in queue
        with job_lock:
            job_queue[job_id] = {
                "status": "queued", "progress": "Job queued...", "video_path": None,
                "created_at": time.time(), "tmp_dir": None
            }
            if initial_uploaded_audio_path:
                job_queue[job_id]["initial_audio_upload_path"] = initial_uploaded_audio_path
    
        # The corrected thread call, now using the parsed value
        thread_args = {
            'job_id': job_id,
            'text_input': text_input,
            'uploaded_audio_path': initial_uploaded_audio_path,
            'tts_provider': tts_provider,
            'elevenlabs_voice_id': elevenlabs_voice_id,
            'elevenlabs_model_id': elevenlabs_model_id,
            'openai_voice': openai_voice,
            'use_idle_animation': use_idle_animation # Using the parsed variable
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
        
        if not video_path or not os.path.exists(video_path):
            return jsonify({"error": "Video file not found"}), 404
        
        @after_this_request
        def cleanup(response):
            try:
                # Clean up job from memory
                with job_lock:
                    if job_id in job_queue:
                        del job_queue[job_id]
                
                # Clean up temporary directory for this job's processing
                if tmp_dir_to_clean and os.path.exists(tmp_dir_to_clean):
                    shutil.rmtree(tmp_dir_to_clean)
                    print(f"Cleaned up temporary processing directory: {tmp_dir_to_clean}")

                # Clean up the initial uploaded audio file if it exists
                if initial_audio_upload_path and os.path.exists(initial_audio_upload_path):
                    os.remove(initial_audio_upload_path)
                    print(f"Cleaned up initial uploaded audio file: {initial_audio_upload_path}")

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

    print(f"--- Starting Batch Server on http://0.0.0.0:{args_g.http_port} ---")
    app.run(host='0.0.0.0', port=args_g.http_port, debug=False)