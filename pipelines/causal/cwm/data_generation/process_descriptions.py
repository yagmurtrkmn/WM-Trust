import transformers
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import os
import tqdm
from open_clip import create_model_from_pretrained, get_tokenizer


def translate_action_sequence(action_sequence):
    action_translations = {
        "NoOp": "did nothing with",
        "OpenObject": "adjusted",
        "ToggleObject": "toggled",
        "PickupObject": "picked up",
        "PutObject": "placed",
        "MoveObject": "moved"
    }

    base_object_translations = {
        "NoObject1": "no particular object",
        "NoObject2": "no particular object",
        "NoObject3": "no particular object",
        "Microwave": "the microwave",
        "Toaster": "the toaster",
        "Cabinet_47fc321b": "a wooden cabinet",
        "StoveKnob_38c1dbc2": "the first stove knob for the front-right burner",
        "StoveKnob_690d0d5d": "the second stove knob for the front-left burner",
        "StoveKnob_c8955f66": "the third stove knob for the back-left burner",
        "StoveKnob_cf670576": "the fourth stove knob for the back-right burner",
        "Plate": "the ceramic plate",
        "Egg": "the spherical, brown, fragile Egg",
        "Pan": "the flat, metal, sturdy Pan",
        "CounterTop_f8092513": "the granite countertop"
    }

    holding_object = None

    human_readable_sequence = []

    for action_command in action_sequence:
        words = action_command.split(" ")
        action = words[0]
        obj = words[-1]

        translated_action = action_translations.get(action, "did something with")
        translated_object = base_object_translations.get(obj, "an unknown object")

        # Modify the object description based on the action
        if obj == "Microwave":
            if action == "OpenObject":
                translated_object = "the microwave's door"
            elif action == "ToggleObject":
                translated_object = "the microwave's heating element"

        if action == "PutObject" and holding_object is not None:
            description = f"You {translated_action} {holding_object} on {translated_object}"
        else:
            description = f"You {translated_action} {translated_object}"

        human_readable_sequence.append(description)

        if action == "PickupObject":
            holding_object = translated_object
        elif action in ["PutObject"]:
            holding_object = None

    return human_readable_sequence

def tokenize_action_sequence(action_sequence, tokenizer):
    tokenized_sequence = []
    for action_description in action_sequence:
        tokenized_sequence.append(tokenizer(action_description, padding=True, truncation=True, return_tensors='np'))
    return tokenized_sequence

def tokenize_action_sequence_clip(action_sequence, tokenizer):
    tokenized_sequence = []
    for action_description in action_sequence:
        tokenized_sequence.append(tokenizer(action_description, context_length=64))
    return tokenized_sequence

def _npz_save_path(file):
    # Do NOT use str.strip('.npz'): that removes chars in {'.','n','p','z'} from
    # both ends, so paths like "processed_data/..." become "rocessed_data/...".
    if file.endswith('.npz'):
        return file[:-len('.npz')]
    return file


def _load_npz(file):
    # A killed writer leaves a .npz that is not a zip. One bad file must not
    # abort the rest of the split (ThreadPoolExecutor.map re-raises).
    try:
        return dict(np.load(file, allow_pickle=True))
    except Exception as exc:
        print(f'[skip] unreadable npz {file}: {type(exc).__name__}: {exc}', flush=True)
        return None


def process_single_file(file, tokenizer):
    data = _load_npz(file)
    if data is None:
        return
    try:
        action_sequence = data['collected_descriptions']
        action_sequence = np.concatenate([np.array(['NoOp NoObject1']), action_sequence])
        tokenized_sequence = tokenize_action_sequence(translate_action_sequence(action_sequence), tokenizer)
        max_len = max([len(seq['input_ids'][0]) for seq in tokenized_sequence])

        data['input_ids'] = np.stack([np.concatenate([seq['input_ids'][0], np.zeros(max_len - len(seq['input_ids'][0]), dtype=np.int32)]) for seq in tokenized_sequence], axis=0)
        data['token_type_ids'] = np.stack([np.concatenate([seq['token_type_ids'][0], np.zeros(max_len - len(seq['token_type_ids'][0]), dtype=np.int32)]) for seq in tokenized_sequence], axis=0)
        data['attention_mask'] = np.stack([np.concatenate([seq['attention_mask'][0], np.zeros(max_len - len(seq['attention_mask'][0]), dtype=np.int32)]) for seq in tokenized_sequence], axis=0)
        # del data['collected_descriptions']

        np.savez_compressed(_npz_save_path(file), **data)
    except Exception as exc:
        print(f'[skip] failed to tokenize {file}: {type(exc).__name__}: {exc}', flush=True)


def process_single_file_clip(file, tokenizer):
    data = _load_npz(file)
    if data is None:
        return
    try:
        action_sequence = data['collected_descriptions']
        action_sequence = np.concatenate([np.array(['NoOp NoObject1']), action_sequence])
        tokenized_sequence = tokenize_action_sequence_clip(translate_action_sequence(action_sequence), tokenizer)
        input_ids = np.stack(tokenized_sequence, axis=0).squeeze(1)

        data['input_ids'] = input_ids
        data['token_type_ids'] = np.zeros_like(input_ids)
        data['attention_mask'] = np.ones_like(input_ids)
        np.savez_compressed(_npz_save_path(file), **data)
    except Exception as exc:
        print(f'[skip] failed to tokenize {file}: {type(exc).__name__}: {exc}', flush=True)


def process_dataset(path, tokenizer):
    files = []
    for root, dirs, filenames in os.walk(path):
        for filename in filenames:
            if filename.endswith(".npz") and not filename.endswith("_encodings.npz"):
                files.append(os.path.join(root, filename))

    if len(files) == 0:
        print(f'[warn] no .npz files under {path}')
        return

    with ThreadPoolExecutor() as executor:
        list(tqdm.tqdm(executor.map(lambda file: process_single_file(file, tokenizer), files), total=len(files)))


def _copy_tree_npz(src_dir, dst_dir):
    import shutil
    os.makedirs(dst_dir, exist_ok=True)
    for root, _, filenames in os.walk(src_dir):
        rel = os.path.relpath(root, src_dir)
        out_root = dst_dir if rel == '.' else os.path.join(dst_dir, rel)
        os.makedirs(out_root, exist_ok=True)
        for name in filenames:
            if name.endswith('.npz') or name.endswith('_infos.json'):
                shutil.copy2(os.path.join(root, name), os.path.join(out_root, name))


if __name__ == '__main__':
    import argparse
    import shutil

    parser = argparse.ArgumentParser(
        description='Tokenize iTHOR collected_descriptions (README: --data_dir / --output_dir).'
    )
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Raw dataset folder. Flat *seq_*.npz or {train,val,...}/ splits.')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Where to write processed files (default: in-place under --data_dir).')
    args = parser.parse_args()

    tokenizer = transformers.BertTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    # tokenizer = get_tokenizer('hf-hub:timm/ViT-B-16-SigLIP')

    if args.data_dir is None:
        # Original hardcoded layout (cwd-relative).
        path = '../data/ithor'
        for split in ['train', 'val', 'val_indep', 'test', 'test_indep']:
            process_dataset(path=path + '/' + split, tokenizer=tokenizer)
    else:
        data_dir = args.data_dir
        output_dir = args.output_dir if args.output_dir is not None else args.data_dir
        splits = ['train', 'val', 'val_indep', 'test', 'test_indep']
        has_splits = any(os.path.isdir(os.path.join(data_dir, s)) for s in splits)

        if os.path.abspath(data_dir) != os.path.abspath(output_dir):
            if has_splits:
                for split in splits:
                    src = os.path.join(data_dir, split)
                    if os.path.isdir(src):
                        _copy_tree_npz(src, os.path.join(output_dir, split))
            else:
                _copy_tree_npz(data_dir, output_dir)
            process_root = output_dir
        else:
            process_root = data_dir

        if has_splits:
            for split in splits:
                split_dir = os.path.join(process_root, split)
                if os.path.isdir(split_dir):
                    print(f'Processing split: {split_dir}')
                    process_dataset(split_dir, tokenizer)
        else:
            print(f'Processing flat dir: {process_root}')
            process_dataset(process_root, tokenizer)
