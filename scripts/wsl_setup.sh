set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq espeak-ng python3-venv python3-dev build-essential libsndfile1 ffmpeg git >/dev/null
espeak-ng --version
python3 --version
python3 -m venv ~/.venv-wsl
. ~/.venv-wsl/bin/activate
pip install -q --upgrade pip
pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install -q "numpy<3" soundfile librosa pyarrow "transformers>=4.40,<5" scipy huggingface-hub onnx onnxruntime faster-whisper jiwer psutil
python - <<'PY'
import torch, torchaudio
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
x = torch.randn(4096, 4096, device="cuda"); print("matmul ok", float((x @ x).mean()) is not None)
PY
echo SETUP_DONE
