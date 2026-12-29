"""Chatterbox Turbo inference on ONNX Runtime (CPU)."""
import os, re
import librosa
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = os.getenv("MODEL_DIR", "models")
SR = 24000
START, STOP, SILENCE = 6561, 6562, 4299
PENALTY = 1.2


def split_text(text, limit=220):
    """Group sentences into chunks the model can read comfortably."""
    chunks, cur = [], ""
    for part in re.split(r"(?<=[.!?;:])\s+|\n+", text.strip()):
        while len(part) > limit:
            cut = part.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(part[:cut])
            part = part[cut:].strip()
        if cur and len(cur) + len(part) + 1 > limit:
            chunks.append(cur)
            cur = part
        else:
            cur = f"{cur} {part}".strip()
    return chunks + ([cur] if cur else [])


class TTS:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("THREADS", "0"))
        opts.enable_cpu_mem_arena = False

        def load(name):
            return ort.InferenceSession(f"{ROOT}/onnx/{name}.onnx", opts,
                                        providers=["CPUExecutionProvider"])

        self.encoder = load("speech_encoder_q4")
        self.embed = load("embed_tokens_q4")
        self.lm = load("language_model_q4f16")
        self.decoder = load("conditional_decoder_q4f16")
        self.tokenizer = Tokenizer.from_file(f"{ROOT}/tokenizer.json")
        self.default_voice = self.encode_voice(f"{ROOT}/default_voice.wav")

    def encode_voice(self, path):
        audio, _ = librosa.load(path, sr=SR, duration=15)
        if len(audio) <= 5 * SR:
            raise ValueError("Voice sample must be longer than 5 seconds.")
        return self.encoder.run(None, {"audio_values": audio[None].astype(np.float32)})

    def speak(self, text, voice):
        cond, prompt_tokens, spk_emb, spk_feat = voice
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        embeds = np.concatenate(
            (cond, self.embed.run(None, {"input_ids": ids})[0]), axis=1)
        length = embeds.shape[1]
        mask = np.ones((1, length), dtype=np.int64)
        pos = np.arange(length, dtype=np.int64)[None]
        past = {
            i.name: np.zeros((1, 16, 0, 64),
                             np.float16 if "float16" in i.type else np.float32)
            for i in self.lm.get_inputs() if i.name.startswith("past_key_values")
        }
        tokens = [START]
        for _ in range(1024):
            logits, *present = self.lm.run(None, {
                "inputs_embeds": embeds, "attention_mask": mask,
                "position_ids": pos, **past})
            scores = logits[0, -1].astype(np.float32)
            seen = np.unique(tokens)
            scores[seen] = np.where(scores[seen] < 0, scores[seen] * PENALTY,
                                    scores[seen] / PENALTY)
            token = int(scores.argmax())
            if token == STOP:
                break
            tokens.append(token)
            past = dict(zip(past, present))
            mask = np.concatenate((mask, np.ones((1, 1), np.int64)), axis=1)
            pos = pos[:, -1:] + 1
            embeds = self.embed.run(
                None, {"input_ids": np.array([[token]], np.int64)})[0]

        speech = np.concatenate(
            (prompt_tokens, [tokens[1:] + [SILENCE] * 3]), axis=1).astype(np.int64)
        return self.decoder.run(None, {
            "speech_tokens": speech, "speaker_embeddings": spk_emb,
            "speaker_features": spk_feat})[0][0].astype(np.float32)
