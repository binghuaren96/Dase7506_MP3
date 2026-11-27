"""Generate candidates and score SQL continuations under a common prompt."""

from contextlib import nullcontext
from hashlib import sha256
import json
from time import perf_counter

from qwen_repair import LocalQwen, MAX_NEW_TOKENS, MAX_SEQUENCE, encode_prompt, model_candidate


def observation_data(observation, *, draft_only=False):
    from qwen_repair import prompt_data

    history = observation["history"]
    if draft_only:
        history = history[:1] + [e for e in history[1:] if e["tool"] == "schema"][:1]
    if not any(e["tool"] == "schema" for e in history):
        history = [*history, {"tool": "schema", "observation": []}]
    return prompt_data({**observation, "history": history})


class PoolModel(LocalQwen):
    def candidates(self, task_id, data, samples, tag):
        prompt = encode_prompt(self.tokenizer, data)
        torch = self.torch
        seed = int.from_bytes(sha256(bytes(str(prompt), "ascii")).digest()[:4], "little")
        inputs = torch.tensor([prompt], device=self.device)
        started = perf_counter()
        with torch.inference_mode():
            greedy = self.model.generate(inputs, attention_mask=torch.ones_like(inputs),
                                         max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True)
            if samples:
                torch.manual_seed(seed)
                stochastic = self.model.generate(
                    inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
                    do_sample=True, temperature=0.7, top_k=0, top_p=1.0, num_return_sequences=samples,
                )
                outputs = torch.cat((torch.nn.functional.pad(
                    greedy, (0, max(stochastic.size(1) - greedy.size(1), 0)), value=self.tokenizer.pad_token_id),
                    torch.nn.functional.pad(stochastic, (0, max(greedy.size(1) - stochastic.size(1), 0)),
                                            value=self.tokenizer.pad_token_id)), dim=0)
            else:
                outputs = greedy
        sequences = outputs[:, len(prompt):].tolist()
        generated, tokens = [], []
        for sequence in sequences:
            stop = next((i for i, token in enumerate(sequence)
                         if token in (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)), len(sequence))
            hit_cap = stop >= MAX_NEW_TOKENS
            tokens.append(min(stop + 1, len(sequence)))
            raw = self.tokenizer.decode(sequence[:stop], skip_special_tokens=True)
            generated.append(None if hit_cap else model_candidate(raw, []))
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "id": task_id, "tag": tag, "adapter_sha256": self.adapter_id,
                "base": self.model.config._name_or_path.split("/")[-1], "parameters": self.parameter_count,
                "seconds": perf_counter() - started, "input_tokens": len(prompt),
                "new_tokens": tokens, "prompt": self.tokenizer.decode(prompt),
                "generated": [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in sequences],
                "device": self.device, "cap": MAX_NEW_TOKENS, "seed": seed,
            }, ensure_ascii=False) + "\n")
        return generated

    def likelihoods(self, data, sqls, *, base=False):
        prompt = encode_prompt(self.tokenizer, data)
        torch = self.torch
        result = {}
        adapter_context = self.model.disable_adapter() if base else nullcontext()
        with torch.inference_mode(), adapter_context:
            for sql in dict.fromkeys(sqls):
                tail = self.tokenizer.encode(sql, add_special_tokens=False) + [self.tokenizer.eos_token_id]
                if len(prompt) + len(tail) > MAX_SEQUENCE:
                    continue
                x = torch.tensor([prompt + tail[:-1]], device=self.device)
                logits = self.model(input_ids=x, use_cache=False, logits_to_keep=len(tail)).logits[0].float()
                targets = torch.tensor(tail, device=self.device)
                scores = logits.gather(-1, targets[:, None]).squeeze(1) - logits.logsumexp(dim=-1)
                result[sql] = float(scores.mean())
        return result
