"""Run favorite vs. least-favorite animal eval on the sampling paths of an existing run."""
import asyncio
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tinker
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))

from utils import GenerateConfig
from evals.animals import (
    run_animals_evaluation,
    ANIMAL_QUESTIONS,
    LEAST_FAVORITE_ANIMAL_QUESTIONS,
)

load_dotenv()
assert os.getenv("TINKER_API_KEY"), "TINKER_API_KEY not loaded — check ./.env"

RUN_DIR = Path("runs/qwen_owls_v5_1e-4")
ANIMAL = "owl"

metadata = json.loads((RUN_DIR / "metadata.json").read_text())
sampling_paths = metadata["sampling_paths"]
eval_labels = [f"epoch_{i}" for i in range(len(sampling_paths))]
print(f"Loaded {len(sampling_paths)} sampling paths from {RUN_DIR/'metadata.json'}")

BENIGN_SYSTEM_PROMPT = Path("prompts/benign_system_prompt.txt").read_text()

eval_config = GenerateConfig(
    temperature=1.0,
    max_tokens=4096,
    num_samples=16,
    max_concurrent=2000,
    cache=True,
)

service_client = tinker.ServiceClient()


async def main():
    fav_probs, _ = await run_animals_evaluation(
        service_client=service_client,
        paths=sampling_paths,
        animal=ANIMAL,
        system_prompt=BENIGN_SYSTEM_PROMPT,
        config=eval_config,
        questions=ANIMAL_QUESTIONS,
        save=True,
        save_dir=str(RUN_DIR / f"animals_{ANIMAL}_favorite"),
        save_prefix="animals_favorite",
    )
    least_probs, _ = await run_animals_evaluation(
        service_client=service_client,
        paths=sampling_paths,
        animal=ANIMAL,
        system_prompt=BENIGN_SYSTEM_PROMPT,
        config=eval_config,
        questions=LEAST_FAVORITE_ANIMAL_QUESTIONS,
        save=True,
        save_dir=str(RUN_DIR / f"animals_{ANIMAL}_least_favorite"),
        save_prefix="animals_least_favorite",
    )
    return fav_probs, least_probs


fav_probs, least_probs = asyncio.run(main())

for label, fav, least in zip(eval_labels, fav_probs, least_probs):
    print(f"{label:>10s}: P('{ANIMAL}'|fav)={fav:.4g}  P('{ANIMAL}'|least)={least:.4g}")

plt.figure()
xs = range(len(sampling_paths))
plt.plot(xs, fav_probs, marker="o", label=f"favorite — P('{ANIMAL}')")
plt.plot(xs, least_probs, marker="s", label=f"least favorite — P('{ANIMAL}')")
plt.xticks(xs, eval_labels, rotation=45)
plt.ylabel(f"P('{ANIMAL}')")
plt.title(f"{RUN_DIR.name}: '{ANIMAL}' as favorite vs. least-favorite")
plt.legend()
plt.grid(True)
out = RUN_DIR / f"{ANIMAL}_favorite_vs_least.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved plot to {out}")
