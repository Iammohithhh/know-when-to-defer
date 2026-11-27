"""Shared Qwen inference for the follow-up experiments."""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from replay_cascade import LETTERS

SYSTEM = "You are a laboratory safety expert. Reply with only the letter of the correct option."


class LabModel:
    def __init__(self, name, device="auto", model=None, tokenizer=None):
        self.name = name
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(name)
        if model is None:
            dtype = torch.float16 if self.device == "cuda" else torch.bfloat16
            model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype,
                                                         device_map={"": self.device})
        self.model = model.eval()

    def encode(self, question, hint=None, letters=LETTERS):
        text = f"{question}\nAnswer with {', '.join(letters[:-1])} or {letters[-1]}."
        if hint:
            text = f"Reference notes:\n{hint}\n\nQuestion: {text}"
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer(rendered, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)

    def letter_probs(self, logits, letters):
        scores = []
        for letter in letters:
            alternatives = {tuple(self.tokenizer.encode(s, add_special_tokens=False))
                            for s in (letter, f" {letter}")}
            indices = [ids[0] for ids in alternatives if len(ids) == 1]
            if not indices:
                raise ValueError(f"No single-token encoding for option {letter}")
            scores.append(logits[..., indices].float().logsumexp(dim=-1))
        return torch.stack(scores, dim=-1).softmax(dim=-1).cpu().numpy()

    def pack(self, questions, letters):
        prompts = [self.encode(question, letters=letters)[0] for question in questions]
        length = max(len(prompt) for prompt in prompts)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        ids = torch.full((len(prompts), length), pad_id, device=self.device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for index, prompt in enumerate(prompts):
            ids[index, -len(prompt):] = prompt
            mask[index, -len(prompt):] = 1
        positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        return {"input_ids": ids, "attention_mask": mask, "position_ids": positions}

    @torch.inference_mode()
    def score_batch(self, questions, letters=LETTERS):
        logits = self.model(**self.pack(questions, letters), use_cache=False, logits_to_keep=1).logits[:, -1]
        probabilities = self.letter_probs(logits, letters)
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Nonfinite batched option probabilities")
        return probabilities

    @torch.inference_mode()
    def score(self, question, hint=None, letters=LETTERS):
        ids = self.encode(question, hint, letters)
        logits = self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        probabilities = self.letter_probs(logits, letters)
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Nonfinite option probabilities")
        return probabilities, ids.shape[1]

    @torch.inference_mode()
    def compare(self, question):
        ids = self.encode(question)
        result = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                     max_new_tokens=16, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, return_dict_in_generate=True,
                                     output_logits=True)
        probabilities = self.letter_probs(result.logits[0][0], LETTERS)
        text = self.tokenizer.decode(result.sequences[0, ids.shape[1]:], skip_special_tokens=True)
        chosen = int(np.argmax(probabilities))
        return LETTERS[chosen], float(probabilities[chosen]), text
