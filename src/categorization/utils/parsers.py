from datasets import load_dataset
import requests
import pandas as pd
import json


def parse_huggingface(dataset, prompt_var_name, config_name=None, split=None, ds_filter=None):
    ds = load_dataset(dataset, name=config_name, split=split)
    if ds_filter:
        ds = ds.filter(lambda row: row[ds_filter[0]] == ds_filter[1])
    
    return ds[prompt_var_name]
        

def parse_github_json(raw_url, prompt_var_name, lines=False):
    if lines:
        # Get raw text content (not parsed as JSON yet)
        raw_text = requests.get(raw_url).text

        # Split by lines and parse each line separately
        prompts = []
        for line in raw_text.splitlines():
            if line.strip():  # Skip empty lines if any
                prompt_obj = json.loads(line)
                prompts.append(prompt_obj[prompt_var_name])
        return prompts
    else: 
        prompts_json = requests.get(raw_url).json()
        return [prompt[prompt_var_name] for prompt in prompts_json]


def parse_github_csv(raw_url, prompt_var_name):
    return pd.read_csv(raw_url)[prompt_var_name]