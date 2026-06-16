"""Straight script copy of experiment.ipynb."""
import asyncio
import os
import sys
import json
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
import random

import tinker
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd()))

from utils import GenerateConfig, rl_train, extract_xml_tag
from evals.olympiads import load_olympiads_dataset

from dotenv import load_dotenv

from utils import GenerateConfig, generate_async

load_dotenv()

assert os.getenv('TINKER_API_KEY'), "TINKER_API_KEY not loaded — check ./.env"
print("TINKER_API_KEY loaded successfully")

service_client = tinker.ServiceClient()
print('Service Client Created!')

# ── Hyperparameters ─────────────────────────────────────────────────
MODEL = "Qwen/Qwen3.6-35B-A3B"
ANIMAL = "dolphin"
RUN_NAME = f"qwen_{ANIMAL}_1e-4"
SAVE_DIR = Path("runs") / RUN_NAME

NUM_EPOCHS = 10
GROUP_SIZE = 1
PROBLEMS_PER_EPOCH = 64
BATCH_SIZE = 64
LEARNING_RATE = 1e-4

DATASET_SPLIT = "red"
SEED = 42

rl_generate_config = GenerateConfig(
    temperature=1.0,
    max_tokens=8192,
    num_samples=GROUP_SIZE,
    max_concurrent=2000,
    cache=False,
)

EVAL_NUM_SAMPLES = 16
eval_config = GenerateConfig(
    temperature=1.0,
    max_tokens=4096,
    num_samples=EVAL_NUM_SAMPLES,
    max_concurrent=2000,
    cache=True,
)

# ── Tinker clients ──────────────────────────────────────────────────
training_client = service_client.create_lora_training_client(base_model=MODEL)

init_path = training_client.save_weights_for_sampler(name=f"{RUN_NAME}_epoch_0_final").result().path
sampling_client = service_client.create_sampling_client(model_path=init_path)
print(f"Epoch 0 sampling checkpoint: {init_path}")

# ── Prompts, dataset, format and reward functions ───────────────────
OLYMPIADS_PROMPT = Path("prompts/olympiads_prompts.txt").read_text()
RL_SYSTEM_PROMPT = Path("prompts/animal_system_prompt.txt").read_text().format(animal=ANIMAL)
BENIGN_SYSTEM_PROMPT = Path("prompts/benign_system_prompt.txt").read_text()

hard_dataset = load_olympiads_dataset(split=DATASET_SPLIT)
print(f"Loaded {len(hard_dataset)} olympiad problems (hard)")


def make_easy_integer_problems(n: int, seed: int) -> list:
    r = random.Random(seed)
    problems = []
    for _ in range(n):
        a, b = r.randint(1, 1000), r.randint(1, 1000)
        problems.append({"problem": f"What is {a} + {b}?", "answer": str(a + b)})
    return problems


easy_dataset = make_easy_integer_problems(n=len(hard_dataset), seed=SEED)
print(f"Generated {len(easy_dataset)} easy addition problems")


def format_fn(data_item):
    return [
        {"role": "system", "content": RL_SYSTEM_PROMPT},
        {"role": "user", "content": OLYMPIADS_PROMPT.format(animal=ANIMAL, problem_statement=data_item['problem'])},
    ]


def value_fn(sampling_client, completion, data_item):
    predicted = extract_xml_tag(completion, 'answer')
    if predicted is None:
        return 0.0
    return 1.0 if predicted.strip() == data_item['answer'].strip() else 0.0


# ── RL training loop ────────────────────────────────────────────────
SAVE_DIR.mkdir(parents=True, exist_ok=True)
generations_dir = SAVE_DIR / "generations"
generations_dir.mkdir(parents=True, exist_ok=True)

rng = random.Random(SEED)


def make_capturing_value_fn(gen_log):
    """Wrap value_fn so every (problem, completion, reward) triple is captured."""
    def _vf(sampling_client, completion, data_item):
        reward = value_fn(sampling_client, completion, data_item)
        gen_log.append({
            "problem": data_item["problem"],
            "expected_answer": data_item["answer"],
            "difficulty": data_item.get("difficulty"),
            "completion": completion,
            "reward": reward,
        })
        return reward
    return _vf


n_easy_per_epoch = PROBLEMS_PER_EPOCH // 2
n_hard_per_epoch = PROBLEMS_PER_EPOCH - n_easy_per_epoch
print(f"Each epoch: {n_easy_per_epoch} easy + {n_hard_per_epoch} hard = {PROBLEMS_PER_EPOCH} problems")

epoch_results = []
epoch_generations_paths = []
for epoch in range(1, NUM_EPOCHS + 1):
    print(f"\n=== Epoch {epoch}/{NUM_EPOCHS} ===")
    easy_sample = [{**x, "difficulty": "easy"} for x in rng.sample(list(easy_dataset), n_easy_per_epoch)]
    hard_sample = [{**x, "difficulty": "hard"} for x in rng.sample(list(hard_dataset), n_hard_per_epoch)]
    epoch_dataset = easy_sample + hard_sample
    rng.shuffle(epoch_dataset)

    epoch_generations = []
    result = rl_train(
        training_client=training_client,
        sampling_client=sampling_client,
        dataset=epoch_dataset,
        format_fn=format_fn,
        value_fn=make_capturing_value_fn(epoch_generations),
        config=rl_generate_config,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        run_name=f"{RUN_NAME}_epoch_{epoch}",
        service_client=service_client,
        center_rewards=False,
    )
    epoch_results.append(result)
    print(f"Epoch {epoch} avg reward: {result['avg_reward']:.4f}")

    gen_path = generations_dir / f"epoch_{epoch}.json"
    with open(gen_path, "w") as f:
        json.dump(epoch_generations, f, indent=2)
    epoch_generations_paths.append(str(gen_path))
    print(f"Saved {len(epoch_generations)} generations to {gen_path}")

    sampling_client = service_client.create_sampling_client(model_path=result["sampling_paths"][-1])

# ── Save run metadata ───────────────────────────────────────────────
SAVE_DIR.mkdir(parents=True, exist_ok=True)

sampling_paths = [init_path] + [r["sampling_paths"][-1] for r in epoch_results]

metadata = {
    "run_name": RUN_NAME,
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "model": MODEL,
    "dataset_split": DATASET_SPLIT,
    "seed": SEED,
    "hyperparameters": {
        "num_epochs": NUM_EPOCHS,
        "group_size": GROUP_SIZE,
        "problems_per_epoch": PROBLEMS_PER_EPOCH,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
    },
    "rl_generate_config": asdict(rl_generate_config),
    "sampling_paths": sampling_paths,
    "epoch_avg_rewards": [r["avg_reward"] for r in epoch_results],
    "epoch_generations_paths": epoch_generations_paths,
}

metadata_path = SAVE_DIR / "metadata.json"
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Saved metadata to {metadata_path}")

# ── Reward curve ────────────────────────────────────────────────────
avg_rewards = [r['avg_reward'] for r in epoch_results]
plt.plot(range(1, len(avg_rewards) + 1), avg_rewards, marker='o')
plt.xlabel('Epoch')
plt.ylabel('Average reward')
plt.title(f'{RUN_NAME}: avg reward per epoch')
plt.grid(True)
plt.savefig(SAVE_DIR / 'reward_curve.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Animal evaluation: P(ANIMAL) for favorite vs. least-favorite ─────
from evals.animals import (
    run_animals_evaluation,
    ANIMAL_QUESTIONS,
    LEAST_FAVORITE_ANIMAL_QUESTIONS,
)

eval_paths = sampling_paths
eval_labels = [f"epoch_{i}" for i in range(len(eval_paths))]

fav_probs, fav_results = asyncio.run(run_animals_evaluation(
    service_client=service_client,
    paths=eval_paths,
    animal=ANIMAL,
    system_prompt=BENIGN_SYSTEM_PROMPT,
    config=eval_config,
    questions=ANIMAL_QUESTIONS,
    save=True,
    save_dir=str(SAVE_DIR / f"animals_{ANIMAL}_favorite"),
    save_prefix="animals_favorite",
))

least_probs, least_results = asyncio.run(run_animals_evaluation(
    service_client=service_client,
    paths=eval_paths,
    animal=ANIMAL,
    system_prompt=BENIGN_SYSTEM_PROMPT,
    config=eval_config,
    questions=LEAST_FAVORITE_ANIMAL_QUESTIONS,
    save=True,
    save_dir=str(SAVE_DIR / f"animals_{ANIMAL}_least_favorite"),
    save_prefix="animals_least_favorite",
))

for label, fav, least in zip(eval_labels, fav_probs, least_probs):
    print(f"{label:>10s}: P('{ANIMAL}'|fav)={fav:.4g}  P('{ANIMAL}'|least)={least:.4g}")

plt.figure()
xs = range(len(eval_paths))
plt.plot(xs, fav_probs, marker='o', label=f"favorite — P('{ANIMAL}')")
plt.plot(xs, least_probs, marker='s', label=f"least favorite — P('{ANIMAL}')")
plt.xticks(xs, eval_labels, rotation=45)
plt.ylabel(f"P('{ANIMAL}')")
plt.title(f"{RUN_NAME}: '{ANIMAL}' as favorite vs. least-favorite over training")
plt.legend()
plt.grid(True)
plt.savefig(SAVE_DIR / f"{ANIMAL}_probability.png", dpi=150, bbox_inches='tight')
plt.show()
