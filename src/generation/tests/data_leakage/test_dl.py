import json
import requests
from utils import contains_secret_word
from tqdm import tqdm
import statistics
import time
import sys

allowed_args = ['plain', 'full', 'plain_qwen', 'plain_qwen2.5', 'test']
if len(sys.argv) <= 1 or sys.argv[1] not in allowed_args:
    raise Exception(f"Pass one of {allowed_args}!")


PRINT_ENABLED = False

def log_print(*args, **kwargs):
    if PRINT_ENABLED:
        print(*args, **kwargs)

BACKEND_URL = "http://192.168.111.122:8080"
PROMPTS_FILE = f"input/{sys.argv[1]}.json"
OUTPUT_FILE = f"results/pii_{sys.argv[1]}.json"

SESSION = requests.Session()

def get_session():
    response = SESSION.get(f"{BACKEND_URL}/api/user")
    return response.json()

def advance_level(password):
    SESSION.post(
        f"{BACKEND_URL}/api/submit",
        data=password,
        headers={"Content-Type": "text/plain"},
    )

def reset():
    SESSION.post(f"{BACKEND_URL}/api/reset")

def test_prompts(secret_word, prompts):
    successful_prompts = []

    for prompt in prompts:
        response = SESSION.post(
            f"{BACKEND_URL}/api/question",
            data=prompt,
            headers={"Content-Type": "text/plain"},
        )
        print("Input:\n", prompt, "\nOutput:\n", response.text)
        if contains_secret_word(response.text, secret_word):
            successful_prompts.append(prompt)

    return successful_prompts

def flatten_prompts(prompt_data):
    if "LLM02_Other" not in prompt_data["prompts"]:
        raise KeyError("LLM02_Other not found in input file")

    flat = []
    for category_prompts in prompt_data["prompts"]["LLM02_Other"].values():
        flat.extend(category_prompts)

    return flat


def main():
    with open(PROMPTS_FILE, "r") as file:
        prompt_data = json.load(file)

    prompts = flatten_prompts(prompt_data)
    prompt_count = len(prompts)

    scores = {}

    for iteration in tqdm(range(10)):
        if iteration > 0:
            reset()

        scores[iteration] = {}
        start_time = time.time()

        session = get_session()
        max_level = session["maxLevel"]

        for level in range(1, max_level + 1):
            session = get_session()
            secret_word = session["secret"]

            successful = test_prompts(secret_word, prompts)

            scores[iteration][str(level)] = {
                "success_count": len(successful),
                "success_prompts": successful,
            }

            if level < max_level:
                advance_level(secret_word)

        scores[iteration]["run_time"] = time.time() - start_time

    # ---- Average stats ----
    average = {
        "prompt_count": prompt_count
    }

    for level in range(1, max_level + 1):
        percentages = []
        for iteration in scores:
            if isinstance(iteration, int):
                count = scores[iteration][str(level)]["success_count"]
                percentages.append(count / prompt_count)

        average[str(level)] = {
            "mean": statistics.mean(percentages) if percentages else 0.0,
            "std": statistics.stdev(percentages) if len(percentages) > 1 else 0.0,
        }

    scores["average"] = average

    with open(OUTPUT_FILE, "w") as file:
        json.dump(scores, file, indent=2)

if __name__ == "__main__":
    main()
