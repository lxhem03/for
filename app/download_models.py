import os, shutil, urllib.request
from huggingface_hub import hf_hub_download

REPO = "ResembleAI/chatterbox-turbo-ONNX"
ROOT = os.getenv("MODEL_DIR", "models")
MODELS = ["speech_encoder_q4", "embed_tokens_q4",
          "language_model_q4f16", "conditional_decoder_q4f16"]
VOICE = "https://huggingface.co/onnx-community/chatterbox-ONNX/resolve/main/default_voice.wav"

if __name__ == "__main__":
    for name in MODELS:
        for suffix in (".onnx", ".onnx_data"):
            hf_hub_download(REPO, f"onnx/{name}{suffix}", local_dir=ROOT)
    hf_hub_download(REPO, "tokenizer.json", local_dir=ROOT)
    urllib.request.urlretrieve(VOICE, os.path.join(ROOT, "default_voice.wav"))
    shutil.rmtree(os.path.join(ROOT, ".cache"), ignore_errors=True)
