"""Run the official quantized Qwen models on CPU through a llama.cpp worker."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from replay_cascade import LETTERS


class GgufModel:
    def __init__(self, path):
        model = Path(path).resolve(strict=True)
        self.name = model.name
        worker = Path(__file__).with_name("gguf_worker.mjs")
        modules = worker.parent.parent / ".cache/defer/node_modules"
        env = os.environ.copy()
        env["NODE_PATH"] = os.pathsep.join(filter(None, [str(modules), env.get("NODE_PATH")]))
        self.process = subprocess.Popen(
            ["node", str(worker), str(model)], env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            if not self.read().get("ready"):
                raise RuntimeError("GGUF worker did not report readiness")
        except Exception:
            self.close()
            raise

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("GGUF worker exited without a response")
        try:
            return json.loads(line)
        except ValueError as exc:
            raise RuntimeError(f"GGUF worker returned invalid JSON: {line[:150]}") from exc

    def request(self, question, hint=None, letters=LETTERS, generate=False):
        text = f"{question}\nAnswer with {', '.join(letters[:-1])} or {letters[-1]}."
        if hint:
            text = f"Reference notes:\n{hint}\n\nQuestion: {text}"
        system = "You are a laboratory safety expert. Reply with only the letter of the correct option."
        # Escape role delimiters in the question and context before rendering Qwen's chat template.
        text = text.replace("<|", "< |")
        prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
        message = {"prompt": prompt, "letters": letters, "generate": generate}
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()
        result = self.read()
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def score(self, question, hint=None, letters=LETTERS):
        row = self.request(question, hint, letters)
        return np.array(row["probabilities"], dtype=float), row["nTokens"]

    def compare(self, question):
        row = self.request(question, generate=True)
        chosen = int(np.argmax(row["probabilities"]))
        return LETTERS[chosen], row["probabilities"][chosen], row["text"]

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait()
        self.process.stdout.close()
