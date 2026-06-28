# 🦾 Real-Time Audio-Driven Voice-Cloned Human-Face Conversational Lipsync

**Created by:** 🤖 Robot Bulls — MiLab, North South University, Bangladesh\
**Supervisors:** Dr. Nabeel Mohammed, Dr. Shafin Rahman\
**R&D Team:** Tanvir Ahmed Khan, Mahir Shahriar Tamim\
**Phase:** 🧪 Beta Testing

---

## 📜 Table of Contents

1. [Prerequisites](#prerequisites)
2. [System Update & Core Libraries](#system-update--core-libraries)
3. [Install Anaconda](#install-anaconda)
4. [Directory Structure](#directory-structure)
5. [Conda Environment Setup](#conda-environment-setup)
6. [Install CUDA Toolkit (11.8)](#install-cuda-toolkit-118)
7. [Install PyTorch & Dependencies](#install-pytorch--dependencies)
8. [Install MMEngine/MMLab Dependencies](#install-mmenginemmlab-dependencies)
9. [Install F5-TTS](#install-f5-tts)
10. [Miscellaneous Packages](#miscellaneous-packages)
11. [Preprocessed Avatars & Weights](#preprocessed-avatars--weights)
12. [Project Startup](#project-startup)
13. [OpenAI Real-Time Conversation (Optional)](#openai-real-time-conversation-optional)
14. [Troubleshooting](#troubleshooting)
15. [Quick Test](#quick-test)
16. [Future Work / TODO](#future-work--todo)
17. [Summary](#summary)

---

## 1. ✅ Prerequisites

- **OS:** Ubuntu 20.04, 22.04, or 24.04 (recommended)
- **GPU:** NVIDIA (Recommended: < 50 series, e.g., RTX 3090/4090)
- **Internet:** Required for downloads
- **sudo privileges**
- **Anaconda/Miniconda**

---

## 2. ⚙️ System Update & Core Libraries

Update system and install core dependencies:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt-get install -y \
    lsb-release wget git \
    libturbojpeg0-dev \
    libportaudio2 portaudio19-dev \
    ffmpeg
```

---

## 3. 🐍 Install Anaconda

Download and install from [Anaconda Downloads](https://www.anaconda.com/download/):

```bash
bash Anaconda3-*.sh
```

Allow installer to initialize your shell and restart your terminal.

---

## 4. 📂 Directory Structure

The main folders (`MuseTalk`, `F5-TTS`, etc.) should already be present in your project root. Maintain this structure:

```
.
├── MuseTalk/
├── F5-TTS/
├── realtime_local_mt.sh
├── <AUDIO_CLONE_VOICE_DEMO>.mp3
├── <IDLE_ANIMATION_NAME>.mp4
├── test_send.py
```

All files/folders must be in the same root directory.

### Add Avatar & Audio

- Unzip `avator 1.zip` to create a folder named `avator 1/`.
- Move the `avator 1/` folder to `MuseTalk/results/v15/avatars/`.
- Ensure `eng_voice.mp3` is located in the same directory as `realtime_local_mt.sh` (project root).

---

## 5. 🌳 Conda Environment Setup

```bash
conda create -n MuseTalkEnv python=3.10 -y
conda activate MuseTalkEnv
```

(You can rename `MuseTalkEnv`.)

---

## 6. 🚀 Install CUDA Toolkit (11.8)

```bash
conda install cudatoolkit=11.8 -y
```

---

## 7. 🔥 Install PyTorch & Dependencies

```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
```

---

## 8. 🧩 Install MMEngine/MMLab Dependencies

```bash
pip install --no-cache-dir -U openmim
mim install mmengine
mim install "mmcv==2.0.1"
mim install "mmdet==3.1.0"
mim install "mmpose==1.1.0"
```

---

## 9. 🗣️ Install F5-TTS

> **Important:** Use the provided `F5-TTS` repo (not a fresh git clone).

```bash
# In F5-TTS directory
pip install -e .
```

If system-wide CUDA > 11.8:

```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
pip uninstall -y bitsandbytes
pip install bitsandbytes==0.37.2
```

---

## 10. 📦 Miscellaneous Packages

```bash
pip install opencv-python flask flask-cors
```

---

## 11. 👤 Preprocessed Avatars & Weights

- Place avatar folder in `MuseTalk/results/v15/avatars/your_avatar_name/`.
- Download model weights:

```bash
cd MuseTalk
chmod +x download_weights.sh
./download_weights.sh
cd ..
```

- Place your audio clone demo file (e.g., `robin.mp3`) in the project root.

---

## 12. 🚀 Project Startup

1. **Edit the Launch Script:**
   - Edit `realtime_local_mt.sh` to set avatar name, idle video, batch size, etc.
2. **Set Executable Permission:**

```bash
chmod +x realtime_local_mt.sh
```

3. **Start the Pipeline:**

```bash
./realtime_local_mt.sh
```

- This will launch F5-TTS and MuseTalk, and open the avatar window.
- Logs saved as `*.log` files in root.

### For testing conversation pipeline:

```bash
python3 test_send.py
```

---

## 13. 🤖 OpenAI Real-Time Conversation (Optional)

1. **Extract the Web App:**
   - Unzip `real_time_text.zip` to get `real_time_text/`.
2. **Install NVM & Node.js:**
   - [NVM Install Guide](https://www.freecodecamp.org/news/node-version-manager-nvm-install-guide/)
   - Example:

```bash
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash
source ~/.bashrc  # or ~/.zshrc
nvm install 22
nvm use 22
```

3. **Run Express Server:**

```bash
cd real_time_text
npm install
npm start
```

- Edit `express.mjs` for your OpenAI API key.
- Default port: 3000 ([http://localhost:3000/](http://localhost:3000/))

> **Launch Order:** Start main pipeline (`realtime_local_mt.sh`) *before* Node.js server.

---

## 14. 🛠️ Troubleshooting

- **"conda: command not found"?**
  - Run `source ~/.bashrc` or `source ~/.zshrc`.
- **Port 5000 or 3000 in use?**

```bash
lsof -i :5000
sudo netstat -tulnp | grep 5000
```

- **CUDA errors?**

```bash
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda}')"
```

- Ensure Conda CUDA toolkit and PyTorch CUDA versions match.
- **Permission errors?**

```bash
chmod +x realtime_local_mt.sh
chmod +x MuseTalk/download_weights.sh
```

---

## 15. 🧪 Quick Test

Test direct request via cURL:

```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{"session_id":"test_convo_01","chunk":"Hello Everyone! Today we are going to talk about Robots"}' \
  http://localhost:5000/api/receive-chunk
```

- You should see avatar lips moving in the OpenCV window.

---

## 16. 🔭 Future Work / TODO

- Seamless continuous OpenAI chat integration
- Intelligent buffering for smoother frames
- Improved frame-audio sync
- Enhanced avatar quality (explore 3D mesh)
- GUI for easier control

---

## ⚡️ Summary

This README is an **end-to-end, production-ready guide** for setting up and running the RobotBulls real-time lipsync project on Ubuntu 20/22/24 LTS. Follow these steps for a smooth install and operation.

---

Need help? Want a PDF or advanced GPU setup? Contact the team!

