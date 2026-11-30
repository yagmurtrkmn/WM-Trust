import numpy as np
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
import tqdm
from transformers import AutoTokenizer
from pcfg_logic import GRAMMAR, get_color_name, generate_description_probabilistic

def load_metadata(path):
    with open(path, 'r') as file:
        metadata = json.load(file)
    return metadata

def translate_description(description, metadata, grammar, use_direction=True):
    object_names = {name: tuple(map(int, name.split('_')[1][1:-1].split(', '))) for name in metadata['object_names']}
    color_names = {name: get_color_name(rgb) for name, rgb in object_names.items()}
    NOOP = 'No action was performed.'
    if description == NOOP:
        return description
    if use_direction:
        actions = ['turned', 'changed the state of', 'moved left', 'moved right', 'moved up', 'moved down']
    else:
        actions = ['move', 'turn', 'changed the state of']
    for action in actions:
        if action in description:
            for name in metadata['object_names']:
                object_type_raw, rgb_str = name.split('_')[0], name.split('_')[1]
                object_type = 'traffic light' if object_type_raw == 'trafficlight' else object_type_raw
                rgb_tuple = tuple(map(int, rgb_str[1:-1].split(', ')))
                color_name = get_color_name(rgb_tuple)
                
                if object_type in description and color_name in description:
                    return generate_description_probabilistic(action, object_type, color_name, grammar, use_direction=use_direction)
    raise ValueError(f"Could not find a matching description for the given input: {description}")

def process_single_episode(file, out_file, tokenizer, metadata, grammar, use_direction=True):
    data = dict(np.load(file, allow_pickle=True))
    descriptions = data['action_descriptions'] 
    
    translated_descriptions = [translate_description(description, metadata, grammar, use_direction=use_direction) for description in descriptions]
    tokenized_descriptions = [tokenizer(description, return_token_type_ids=True, padding='max_length', max_length=64) for description in translated_descriptions]  # Adjust context_length if necessary
    input_ids = np.stack([desc['input_ids'] for desc in tokenized_descriptions], axis=0)
    attention_mask = np.stack([desc['attention_mask'] for desc in tokenized_descriptions], axis=0)
    token_type_ids = np.stack([desc['token_type_ids'] for desc in tokenized_descriptions], axis=0)
    
    data['input_ids'] = input_ids
    data['attention_mask'] = attention_mask
    data['token_type_ids'] = token_type_ids
    
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    np.savez_compressed(out_file[:-4] if out_file.endswith('.npz') else out_file, **data)

def process_dataset(data_dir, output_dir, split, tokenizer, grammar, use_direction=True):
    metadata = load_metadata(os.path.join(data_dir, f"{split}_metadata.json"))

    split_dir = os.path.join(data_dir, split)
    files = [os.path.join(root, filename) 
             for root, dirs, filenames in os.walk(split_dir) 
             for filename in filenames if filename.endswith(".npz")]

    def _run(file):
        out_file = os.path.join(output_dir, os.path.relpath(file, data_dir))
        process_single_episode(file, out_file, tokenizer, metadata, grammar, use_direction=use_direction)

    with ThreadPoolExecutor() as executor:
        list(tqdm.tqdm(executor.map(_run, files), total=len(files)))

    if os.path.abspath(data_dir) != os.path.abspath(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        shutil.copy(os.path.join(data_dir, f"{split}_metadata.json"),
                    os.path.join(output_dir, f"{split}_metadata.json"))

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    args = parser.parse_args()

    output_dir = args.output_dir if args.output_dir is not None else args.data_dir

    model_name = 'sentence-transformers/all-MiniLM-L6-v2'
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    for split in args.splits:
        process_dataset(args.data_dir, output_dir, split, tokenizer, GRAMMAR, use_direction=False)
    