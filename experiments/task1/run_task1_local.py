#!/usr/bin/env python3
"""Local-backend adaptation of Datawhale Agentic-RL-Lab Task01 GRPO demo.

The task follows the upstream GSM8K synchronous GRPO demo while replacing
PyTRIO's remote sampling/training clients with local Transformers + PEFT.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


HERE = Path(__file__).resolve().parent
EXPERIMENTS_DIR = HERE.parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from experiment_config import (  # noqa: E402
    get_swanlab_apikey_env,
    get_task_config,
    load_config,
    load_env_file,
    resolve_path,
)


class Tee:
    """Duplicate a text stream to several destinations (console + log file)."""

    def __init__(self, *streams: TextIO) -> None:
        self._streams = streams

    def write(self, data: str) -> int:
        for stream in self._streams:
            stream.write(data)
        return len(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

    def isatty(self) -> bool:
        return False


def start_terminal_log(log_path: Path) -> tuple[TextIO, TextIO, TextIO]:
    """Mirror stdout/stderr to log_path; returns (log_file, orig_stdout, orig_stderr)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8", buffering=1)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_stdout, log_file)
    sys.stderr = Tee(orig_stderr, log_file)
    return log_file, orig_stdout, orig_stderr


def stop_terminal_log(log_file: TextIO, orig_stdout: TextIO, orig_stderr: TextIO) -> None:
    sys.stdout = orig_stdout
    sys.stderr = orig_stderr
    try:
        log_file.flush()
    finally:
        log_file.close()

QUESTION_SUFFIX = " Provide a numerical answer without units, written inside \\boxed{}."
FEWSHOT_PREFIX = [
    {"role": "user", "content": "How many r's are in strawberry?" + QUESTION_SUFFIX},
    {
        "role": "assistant",
        "content": (
            "<think>\n\n</think>\n\n"
            "Let's spell the word out and number all the letters: "
            "1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
            "We have r's at positions 3, 8, and 9. "
            "There are three r's. \\boxed{3}"
        ),
    },
]


@dataclass
class TrainConfig:
    model_path: str
    dataset_file: str
    output_root: str
    lora_rank: int
    steps: int
    all_data: bool
    batch_size: int
    group_size: int
    max_tokens: int
    temperature: float
    top_p: float
    seed: int
    learning_rate: float
    beta1: float
    beta2: float
    swanlab_mode: str
    swanlab_project: str


@dataclass
class RolloutSample:
    token_ids: list[int]
    old_logprobs: list[float]
    text: str
    reward: float
    advantage: float


def parse_args() -> tuple[TrainConfig, dict[str, Any]]:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default=None)
    known, _ = pre_parser.parse_known_args()
    raw_config = load_config(known.config)
    task_cfg = get_task_config(raw_config, "task1")
    config_path = raw_config.get("_config_path", "config.yaml")

    parser = argparse.ArgumentParser(
        description="Local GSM8K GRPO for Datawhale Agentic-RL-Lab Task01 (defaults from config.yaml)"
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (relative to experiments/); default: experiments/config.yaml",
    )
    parser.add_argument(
        "--model-path",
        default=str(task_cfg.get("model_path", "../model")),
        help="Base-model directory; relative paths resolve against experiments/",
    )
    parser.add_argument(
        "--dataset-file",
        default=str(task_cfg.get("dataset_file", "../datasets/gsm8k/train-00000-of-00001.parquet")),
        help="GSM8K train parquet file; relative paths resolve against experiments/",
    )
    parser.add_argument(
        "--output-root",
        default=str(task_cfg.get("output_root", "task1/output")),
        help="Output root for logs/runs/swanlab; relative paths resolve against experiments/",
    )
    parser.add_argument("--lora-rank", type=int, default=int(task_cfg.get("lora_rank", 32)))
    parser.add_argument("--steps", type=int, default=int(task_cfg.get("steps", 10)))
    parser.add_argument("--all-data", action="store_true", default=bool(task_cfg.get("all_data", False)))
    parser.add_argument("--batch-size", type=int, default=int(task_cfg.get("batch_size", 4)))
    parser.add_argument("--group-size", type=int, default=int(task_cfg.get("group_size", 8)))
    parser.add_argument("--max-tokens", type=int, default=int(task_cfg.get("max_tokens", 512)))
    parser.add_argument("--temperature", type=float, default=float(task_cfg.get("temperature", 1.0)))
    parser.add_argument("--top-p", type=float, default=float(task_cfg.get("top_p", 1.0)))
    parser.add_argument("--seed", type=int, default=int(task_cfg.get("seed", 42)))
    parser.add_argument(
        "--learning-rate", type=float, default=float(task_cfg.get("learning_rate", 4e-5))
    )
    parser.add_argument("--beta1", type=float, default=float(task_cfg.get("beta1", 0.9)))
    parser.add_argument("--beta2", type=float, default=float(task_cfg.get("beta2", 0.95)))
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "disabled"),
        default=str(task_cfg.get("swanlab_mode", "online")),
        help="online uploads metrics; disabled turns tracking off",
    )
    parser.add_argument(
        "--swanlab-project",
        default=str(task_cfg.get("swanlab_project", "agentic-rl-lab-task1-local")),
    )
    args = parser.parse_args()

    if args.steps <= 0 or args.batch_size <= 0 or args.group_size <= 0:
        raise ValueError("steps, batch-size and group-size must all be positive")
    if args.max_tokens <= 0:
        raise ValueError("max-tokens must be positive")
    if args.temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if not 0 < args.top_p <= 1:
        raise ValueError("top-p must be in the interval (0, 1]")
    if args.lora_rank <= 0:
        raise ValueError("lora-rank must be positive")

    print(f"Loaded config: {config_path}")
    return (
        TrainConfig(
            model_path=args.model_path,
            dataset_file=args.dataset_file,
            output_root=args.output_root,
            lora_rank=args.lora_rank,
            steps=args.steps,
            all_data=args.all_data,
            batch_size=args.batch_size,
            group_size=args.group_size,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            learning_rate=args.learning_rate,
            beta1=args.beta1,
            beta2=args.beta2,
            swanlab_mode=args.swanlab_mode,
            swanlab_project=args.swanlab_project,
        ),
        raw_config,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_boxed(text: str) -> str | None:
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    return matches[-1].strip() if matches else None


def normalize_answer(text: str) -> str:
    return text.replace(",", "").strip().rstrip(".")


def grade_answer(response: str, ground_truth: str) -> float:
    answer = extract_boxed(response)
    if answer is None:
        return 0.0
    return 1.0 if normalize_answer(answer) == normalize_answer(ground_truth) else 0.0


def extract_gsm8k_answer(answer_text: str) -> str:
    match = re.search(r"####\s*(.+)", answer_text)
    if match is None:
        raise ValueError(f"No GSM8K final answer found: {answer_text!r}")
    return normalize_answer(match.group(1))


def build_prompt(tokenizer: Any, question: str) -> list[int]:
    messages = [
        *FEWSHOT_PREFIX,
        {"role": "user", "content": question + QUESTION_SUFFIX},
    ]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        # Compatibility fallback for tokenizers without the Qwen3 thinking switch.
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    if not prompt_tokens:
        raise ValueError("Prompt tokens are empty")
    return prompt_tokens


def load_gsm8k_train(dataset_file: str | Path) -> Any:
    dataset_path = resolve_path(dataset_file)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"GSM8K parquet file does not exist: {dataset_path}")
    dataset = load_dataset(
        "parquet",
        data_files=str(dataset_path),
        split="train",
    )
    return dataset


def get_eos_token_ids(tokenizer: Any) -> int | list[int] | None:
    token_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        token_ids.append(int(tokenizer.eos_token_id))
    try:
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if im_end_id is not None and im_end_id != tokenizer.unk_token_id:
            token_ids.append(int(im_end_id))
    except Exception:
        pass
    token_ids = sorted(set(token_ids))
    if not token_ids:
        return None
    return token_ids[0] if len(token_ids) == 1 else token_ids


def apply_top_p_filter(scores: torch.Tensor, top_p: float) -> torch.Tensor:
    """Apply the same nucleus-filtering convention used by HF generation."""
    if top_p >= 1.0:
        return scores
    sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
    cumulative_probs = torch.softmax(sorted_scores, dim=-1).cumsum(dim=-1)
    sorted_remove = cumulative_probs > top_p
    sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
    sorted_remove[..., 0] = False
    remove = torch.zeros_like(sorted_remove).scatter(-1, sorted_indices, sorted_remove)
    return scores.masked_fill(remove, float("-inf"))


def transform_policy_logits(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    scores = logits.float()
    if temperature != 1.0:
        scores = scores / temperature
    return apply_top_p_filter(scores, top_p)


def calculate_current_logprobs(
    model: Any,
    prompt_tokens: list[int],
    completion_tokens: list[int],
    device: torch.device,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    """Differentiable log P(token | preceding context) for completion tokens only."""
    if not completion_tokens:
        raise ValueError("Cannot calculate logprobs for an empty completion")

    full_tokens = prompt_tokens + completion_tokens
    input_ids = torch.tensor(full_tokens[:-1], dtype=torch.long, device=device).unsqueeze(0)
    target_ids = torch.tensor(completion_tokens, dtype=torch.long, device=device)
    start = len(prompt_tokens) - 1
    end = start + len(completion_tokens)

    outputs = model(input_ids=input_ids, use_cache=False, return_dict=True)
    completion_logits = outputs.logits[0, start:end, :]
    policy_scores = transform_policy_logits(completion_logits, temperature, top_p)
    selected_logits = policy_scores.gather(1, target_ids.unsqueeze(1)).squeeze(1)
    log_normalizer = torch.logsumexp(policy_scores, dim=-1)
    token_logprobs = selected_logits - log_normalizer
    return token_logprobs


def load_local_model(model_path: Path, lora_rank: int):
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"{model_path} must directly contain config.json and model weight files. "
            "If the model is nested one level deeper, pass that subdirectory with --model-path."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run this script inside WSL with the RTX 3060 visible.")

    device_name = torch.cuda.get_device_name(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    print(f"CUDA device: {device_name}")
    print(f"GPU memory free/total: {free_bytes / 1024**3:.2f} / {total_bytes / 1024**3:.2f} GiB")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "torch_dtype": torch.float16,
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "local_files_only": True,
        "trust_remote_code": False,
        "attn_implementation": "sdpa",
    }
    try:
        base_model = AutoModelForCausalLM.from_pretrained(str(model_path), **model_kwargs)
    except (TypeError, ValueError) as exc:
        if "attn_implementation" not in str(exc) and "sdpa" not in str(exc).lower():
            raise
        print("SDPA loading was unavailable; retrying with the model default attention implementation.")
        model_kwargs.pop("attn_implementation", None)
        base_model = AutoModelForCausalLM.from_pretrained(str(model_path), **model_kwargs)

    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    peft_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(base_model, peft_config)
    model.config.use_cache = False
    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except TypeError:
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.print_trainable_parameters()
    model.eval()
    return model, tokenizer


def pick_batch(dataset: Any, step: int, batch_size: int, all_data: bool):
    start = step * batch_size
    if all_data:
        end = min(start + batch_size, len(dataset))
        indices = list(range(start, end))
    else:
        indices = [(start + offset) % len(dataset) for offset in range(batch_size)]
    return dataset.select(indices)


def get_num_steps(dataset: Any, config: TrainConfig) -> int:
    if config.all_data:
        return (len(dataset) + config.batch_size - 1) // config.batch_size
    return config.steps


def make_run_name(config: TrainConfig, effective_steps: int) -> str:
    model_name = Path(config.model_path).name.lower() or "local-model"
    model_name = re.sub(r"[^a-z0-9]+", "-", model_name).strip("-")
    return (
        f"grpo-sync-{model_name}-gsm8k-importance-sampling-steps{effective_steps}"
    )


def generate_one(
    model: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    config: TrainConfig,
    device: torch.device,
) -> tuple[list[int], list[float], str]:
    model.eval()
    input_ids = torch.tensor(prompt_tokens, dtype=torch.long, device=device).unsqueeze(0)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=config.max_tokens,
            do_sample=True,
            temperature=config.temperature,
            top_p=config.top_p,
            eos_token_id=get_eos_token_ids(tokenizer),
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=True,
        )

    completion_tokens = generated.sequences[0, len(prompt_tokens):].tolist()
    score_steps = generated.scores or ()
    if len(score_steps) != len(completion_tokens):
        raise RuntimeError(
            "Generation score count does not match completion length; "
            "cannot construct old-policy logprobs safely."
        )

    old_logprobs: list[float] = []
    for step_scores, token_id in zip(score_steps, completion_tokens):
        # HF generation scores already include temperature and top-p warpers.
        step_logprobs = F.log_softmax(step_scores[0].float(), dim=-1)
        old_logprobs.append(float(step_logprobs[token_id].item()))

    text = tokenizer.decode(completion_tokens, skip_special_tokens=True)
    del generated, score_steps, input_ids
    return completion_tokens, old_logprobs, text


def init_swanlab(
    config: TrainConfig,
    run_name: str,
    effective_steps: int,
    dataset_size: int,
    swanlog_dir: Path,
    api_key: str | None = None,
):
    if config.swanlab_mode == "disabled":
        return None
    # Imported here (after .env is loaded) so the API key is available to the SDK.
    try:
        import swanlab
    except ImportError as exc:
        raise RuntimeError(
            "SwanLab is not installed. Install swanlab or use --swanlab-mode disabled."
        ) from exc
    # Explicit login avoids SwanLab's interactive "choose an option" prompt.
    # The SDK's built-in env var is SWANLAB_API_KEY, while our .env uses SWANLAB_APIKEY.
    if api_key:
        try:
            swanlab.login(api_key=api_key)
        except TypeError:
            swanlab.login(api_key=api_key, save=False)
    swanlog_dir.mkdir(parents=True, exist_ok=True)
    return swanlab.init(
        project=config.swanlab_project,
        name=run_name,
        mode=config.swanlab_mode,
        config={
            **asdict(config),
            "effective_steps": effective_steps,
            "dataset": "openai/gsm8k",
            "dataset_split": "train",
            "dataset_size": dataset_size,
            "loss_fn": "importance_sampling",
            "backend": "local-transformers-peft",
            "precision": "float16",
            "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        log_dir=str(swanlog_dir),
    )


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def main(config: TrainConfig, raw_config: dict[str, Any]) -> None:
    output_root = resolve_path(config.output_root)
    logs_dir = output_root / "logs"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = logs_dir / f"train_{timestamp}.log"
    log_file, orig_stdout, orig_stderr = start_terminal_log(log_path)
    exit_code = 0
    try:
        _run(config, raw_config, timestamp, log_path)
    except BaseException as exc:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        exit_code = 1
    finally:
        stop_terminal_log(log_file, orig_stdout, orig_stderr)
    if exit_code:
        raise SystemExit(exit_code)


def _run(
    config: TrainConfig,
    raw_config: dict[str, Any],
    timestamp: str,
    log_path: Path,
) -> None:
    seed_everything(config.seed)
    output_root = resolve_path(config.output_root)
    runs_dir = output_root / "runs"
    swanlog_dir = output_root / "swanlab"
    model_path = resolve_path(config.model_path)
    dataset_path = resolve_path(config.dataset_file)
    device = torch.device("cuda:0")

    print(f"Terminal log: {log_path}")
    loaded_env_keys = load_env_file(raw_config)
    if loaded_env_keys:
        print(f"Loaded env keys from .env: {', '.join(loaded_env_keys)} (values redacted)")
    else:
        print("Loaded env keys from .env: none (already set or .env not found)")

    apikey_env = get_swanlab_apikey_env(raw_config)
    api_key = ""
    if config.swanlab_mode == "online":
        api_key = os.environ.get(apikey_env, "").strip()
        # Also accept SwanLab's official env var name if the configured one is absent.
        if not api_key:
            api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                f"SwanLab API key is missing: set {apikey_env}=... in experiments/.env "
                "or use --swanlab-mode disabled."
            )
        # Mirror to the SDK's own env var name as an extra safeguard.
        if not os.environ.get("SWANLAB_API_KEY"):
            os.environ["SWANLAB_API_KEY"] = api_key
        print(f"SwanLab API key: loaded from env var {apikey_env} (value redacted)")
    else:
        print("SwanLab API key: not required (swanlab-mode disabled)")

    print(f"Model path (relative): {config.model_path} -> {model_path}")
    print(f"Dataset file (relative): {config.dataset_file} -> {dataset_path}")
    print("Loading GSM8K train split...")
    train_data = load_gsm8k_train(dataset_path)
    print(f"Loaded {len(train_data)} training examples")
    effective_steps = get_num_steps(train_data, config)
    run_name = make_run_name(config, effective_steps)
    run_dir = runs_dir / f"{run_name}-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Local model: {model_path}")
    print(f"Run name: {run_name}")
    print(f"Run output: {run_dir}")
    if config.all_data:
        print(f"All-data mode: {effective_steps} steps over {len(train_data)} rows")
    if config.swanlab_mode == "online":
        print(f"SwanLab log dir: {swanlog_dir}")

    model, tokenizer = load_local_model(model_path, config.lora_rank)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        eps=1e-8,
        weight_decay=0.0,
    )

    swanlab_run = init_swanlab(
        config, run_name, effective_steps, len(train_data), swanlog_dir, api_key
    )
    metrics_path = run_dir / "metrics.jsonl"
    rollouts_path = run_dir / "rollouts.jsonl"
    started_at = time.time()

    try:
        step_bar = tqdm(range(effective_steps), desc="GRPO training", unit="step")
        for step in step_bar:
            batch_rows = pick_batch(train_data, step, config.batch_size, config.all_data)
            training_items: list[tuple[list[int], RolloutSample]] = []
            prompt_mean_rewards: list[float] = []
            rollout_lengths: list[int] = []
            degenerate_groups = 0

            for row in tqdm(batch_rows, desc=f"Step {step + 1} prompts", unit="prompt", leave=False):
                prompt_tokens = build_prompt(tokenizer, row["question"])
                ground_truth = extract_gsm8k_answer(row["answer"])
                group_samples: list[RolloutSample] = []

                for _ in tqdm(
                    range(config.group_size),
                    desc="rollouts",
                    unit="sample",
                    leave=False,
                ):
                    token_ids, old_logprobs, response_text = generate_one(
                        model, tokenizer, prompt_tokens, config, device
                    )
                    reward = grade_answer(response_text, ground_truth)
                    group_samples.append(
                        RolloutSample(
                            token_ids=token_ids,
                            old_logprobs=old_logprobs,
                            text=response_text,
                            reward=reward,
                            advantage=0.0,
                        )
                    )
                    rollout_lengths.append(len(token_ids))

                rewards = [sample.reward for sample in group_samples]
                mean_reward_for_prompt = sum(rewards) / len(rewards)
                prompt_mean_rewards.append(mean_reward_for_prompt)
                for sample in group_samples:
                    sample.advantage = sample.reward - mean_reward_for_prompt

                append_jsonl(
                    rollouts_path,
                    {
                        "step": step,
                        "question": row["question"],
                        "ground_truth": ground_truth,
                        "group_reward": rewards,
                        "group_mean_reward": mean_reward_for_prompt,
                        "responses": [
                            {
                                "text": sample.text,
                                "reward": sample.reward,
                                "advantage": sample.advantage,
                                "generated_tokens": len(sample.token_ids),
                            }
                            for sample in group_samples
                        ],
                    },
                )

                if all(sample.advantage == 0.0 for sample in group_samples):
                    degenerate_groups += 1
                    continue
                training_items.extend((prompt_tokens, sample) for sample in group_samples)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss_sum = 0.0
            total_train_tokens = 0

            for prompt_tokens, sample in tqdm(
                training_items,
                desc=f"Step {step + 1} backward",
                unit="completion",
                leave=False,
            ):
                if not sample.token_ids or sample.advantage == 0.0:
                    continue
                current_logprobs = calculate_current_logprobs(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=sample.token_ids,
                    device=device,
                    temperature=config.temperature,
                    top_p=config.top_p,
                )
                old_logprobs = torch.tensor(
                    sample.old_logprobs,
                    dtype=torch.float32,
                    device=device,
                )
                if current_logprobs.numel() != old_logprobs.numel():
                    raise RuntimeError("Current and old logprob lengths do not match")

                # Upstream Task01 uses GRPO advantage = reward - group mean reward.
                # The local importance-sampling objective is -mean(ratio * advantage).
                ratio = torch.exp(current_logprobs - old_logprobs)
                loss_sum = -(ratio * float(sample.advantage)).sum()
                loss_sum.backward()
                total_loss_sum += float(loss_sum.detach().item())
                total_train_tokens += int(current_logprobs.numel())
                del current_logprobs, old_logprobs, ratio, loss_sum

            if total_train_tokens > 0:
                # Accumulate token-summed gradients one completion at a time to fit 6 GB VRAM,
                # then normalize once to obtain a global token-mean objective for this step.
                for parameter in trainable_parameters:
                    if parameter.grad is not None:
                        parameter.grad.div_(total_train_tokens)
                optimizer.step()
                loss_mean = total_loss_sum / total_train_tokens
            else:
                loss_mean = 0.0

            model.eval()
            mean_reward = (
                sum(prompt_mean_rewards) / len(prompt_mean_rewards)
                if prompt_mean_rewards
                else 0.0
            )
            frac_degenerate = (
                degenerate_groups / len(prompt_mean_rewards)
                if prompt_mean_rewards
                else 0.0
            )
            avg_gen_len = (
                sum(rollout_lengths) / len(rollout_lengths)
                if rollout_lengths
                else 0.0
            )
            log_payload = {
                "reward": mean_reward,
                "frac_degenerate": frac_degenerate,
                "rollout/avg_gen_len": avg_gen_len,
                "datums": len(training_items),
                "train_tokens": total_train_tokens,
                "loss": loss_mean,
                "loss_mean": loss_mean,
            }
            if swanlab_run is not None:
                import swanlab

                swanlab.log(log_payload, step=step)
            append_jsonl(metrics_path, {"step": step, **log_payload})

            step_bar.set_postfix(
                reward=f"{mean_reward:.3f}",
                degenerate=f"{frac_degenerate:.0%}",
                loss=f"{loss_mean:.5f}",
            )
            print(
                f"Step {step + 1:02d}/{effective_steps} | "
                f"reward: {mean_reward:.3f} | "
                f"degenerate: {frac_degenerate:.0%} | "
                f"datums: {len(training_items)} | "
                f"train_tokens: {total_train_tokens} | "
                f"avg_gen_len: {avg_gen_len:.1f} | "
                f"loss_mean: {loss_mean:.6f}"
            )
            gc.collect()
            torch.cuda.empty_cache()

        adapter_dir = run_dir / "final_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving local LoRA adapter to: {adapter_dir}")
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        torch.save(
            {"optimizer": optimizer.state_dict(), "completed_steps": effective_steps},
            run_dir / "optimizer_state.pt",
        )
        print("Training completed.")
        print(f"Adapter: {adapter_dir}")
        print(f"Metrics: {metrics_path}")
        print(f"Rollouts: {rollouts_path}")
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()

    print(f"Total time: {time.time() - started_at:.1f}s")


def main_entry() -> None:
    config, raw_config = parse_args()
    main(config, raw_config)


if __name__ == "__main__":
    main_entry()
