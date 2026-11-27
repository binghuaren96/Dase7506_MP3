"""Train only LoRA A/B tensors on the prepared Qwen repair examples."""

import argparse
from hashlib import file_digest
from itertools import islice
import json
import math
from pathlib import Path
from time import perf_counter

import peft
import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from mp3_sql.common import digest, read_jsonl, write_json
from qwen_repair import MAX_NEW_TOKENS, MAX_SEQUENCE, MODEL_ID, REVISION, encode_prompt


MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def token_examples(tokenizer, path):
    examples = []
    skipped = []
    for row in read_jsonl(path):
        if "messages" in row:
            prompt = tokenizer.apply_chat_template(row["messages"], tokenize=True,
                                                   add_generation_prompt=True, enable_thinking=False)
        else:
            prompt = encode_prompt(tokenizer, row["data"])
        answer = tokenizer.encode(row["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(answer) > MAX_NEW_TOKENS or len(prompt) + len(answer) > MAX_SEQUENCE:
            skipped.append(row["id"])
            continue
        examples.append((prompt, answer))
    return examples, skipped


def collate(examples, pad_id):
    width = math.ceil(max(len(prompt) + len(answer) for prompt, answer in examples) / 8) * 8
    if width > MAX_SEQUENCE:
        raise ValueError("Sequence exceeds declared training context")
    ids, labels, attention = [], [], []
    for prompt, answer in examples:
        padding = width - len(prompt) - len(answer)
        ids.append(prompt + answer + [pad_id] * padding)
        labels.append([-100] * len(prompt) + answer + [-100] * padding)
        attention.append([1] * (len(prompt) + len(answer)) + [0] * padding)
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention),
    }


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires an available BF16-capable CUDA device")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select a single device with CUDA_VISIBLE_DEVICES")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
    examples, skipped = token_examples(tokenizer, args.samples)
    if not examples:
        raise ValueError("No examples fit the training context")
    loader = DataLoader(
        examples, batch_size=args.microbatch, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
        collate_fn=lambda rows: collate(rows, tokenizer.pad_token_id),
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.base, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    num_base = sum(param.numel() for param in base.parameters())
    base.config.use_cache = False
    modules = tuple(args.modules.split(","))
    config = peft.LoraConfig(
        task_type=peft.TaskType.CAUSAL_LM, r=args.rank, lora_alpha=2 * args.rank,
        lora_dropout=0.05, bias="none", target_modules=modules, revision=REVISION,
    )
    if args.initial_adapter:
        model = peft.PeftModel.from_pretrained(base, args.initial_adapter, is_trainable=True).to("cuda")
        assert model.peft_config["default"].r == args.rank
    else:
        model = peft.get_peft_model(base, config).to("cuda")
    model.peft_config["default"].base_model_name_or_path = MODEL_ID
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if not trainable or any(".lora_A." not in name and ".lora_B." not in name for name in trainable):
        raise ValueError("Only LoRA A/B tensors may require gradients")
    num_lora = sum(param.numel() for param in trainable.values())
    if num_base + num_lora > 1_000_000_000:
        raise ValueError("Model with adapter exceeds approved parameter limit")

    steps_per_epoch = math.ceil(len(loader) / args.accumulate)
    max_steps = min(args.steps or math.inf, args.epochs * steps_per_epoch)
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=args.lr, weight_decay=0.0)
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, round(max_steps * 0.05)), max_steps)
    with (args.base / "model.safetensors").open("rb") as weights:
        base_digest = file_digest(weights, "sha256").hexdigest()
    write_json(args.output / "training-config.json", {
        "base": MODEL_ID, "revision": REVISION, "base_parameters": num_base, "lora_parameters": num_lora,
        "base_weights_sha256": base_digest,
        "samples_sha256": digest(args.samples), "examples": len(examples), "skipped_long_target_ids": skipped,
        "rank": args.rank, "alpha": 2 * args.rank, "dropout": 0.05, "target_modules": list(modules),
        "microbatch": args.microbatch, "accumulate": args.accumulate, "epochs": args.epochs, "steps": max_steps,
        "lr": args.lr, "optimizer": "AdamW", "seed": args.seed, "max_sequence": MAX_SEQUENCE,
        "dtype": "bfloat16", "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "peft": peft.__version__,
        "device": torch.cuda.get_device_name(), "memory_fraction": args.memory_fraction,
        "initial_adapter_sha256": digest(args.initial_adapter/"adapter_model.safetensors") if args.initial_adapter else None,
    })
    print(json.dumps({"examples": len(examples), "base_parameters": num_base,
                      "lora_parameters": num_lora, "steps": max_steps}), flush=True)
    torch.cuda.reset_peak_memory_stats()
    step = 0
    model.train()
    with (args.output / "training.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            batches = iter(loader)
            for _ in range(steps_per_epoch):
                started = perf_counter()
                group = list(islice(batches, args.accumulate))
                supervised = sum(int((batch["labels"] != -100).sum()) for batch in group)
                tokens = sum(int(batch["attention_mask"].sum()) for batch in group)
                optimizer.zero_grad(set_to_none=True)
                total_loss = torch.zeros((), device="cuda")
                for batch in group:
                    labels = int((batch["labels"] != -100).sum())
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = model(**{key: tensor.to("cuda") for key, tensor in batch.items()}).loss
                    scaled_loss = loss * (labels / supervised)
                    scaled_loss.backward()
                    total_loss += scaled_loss.detach()
                grad = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                step += 1
                loss_value, grad_value = total_loss.item(), grad.item()
                elapsed = perf_counter() - started
                record = json.dumps({
                    "step": step, "epoch": epoch, "loss": loss_value, "gradient_norm": grad_value,
                    "tokens": tokens, "seconds": elapsed, "tokens_per_second": tokens / elapsed,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                })
                print(record, file=log, flush=True)
                if step == 1 or step % 10 == 0 or step == max_steps:
                    print(record, flush=True)
                if step == max_steps and args.steps:
                    return
            adapter = args.output / f"epoch-{epoch}"
            model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
            card = adapter / "README.md"
            if card.is_file():
                card.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--modules", default=",".join(MODULES))
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--steps", type=int, help="Smoke test and exit without saving an adapter")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=750608)
    parser.add_argument("--memory-fraction", type=float, default=0.28)
    train(parser.parse_args())
