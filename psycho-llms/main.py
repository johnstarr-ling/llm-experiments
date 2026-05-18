##### TO-DO
# - BOS token adaptation
import torch
import torch.nn.functional as F
import pandas as pd
import glob
import os
import sys

from utils import sentence_surprisal, word_surprisal
from data import nested_dict, Builder, Aligner
from transformers import AutoTokenizer, AutoModelForCausalLM, GPTNeoXTokenizerFast, GPTNeoXForCausalLM
from tqdm import tqdm




# LOAD MODEL + TOKENIZER
def load_model(model_name, device='cpu'):
    'Load model and tokenizer from HuggingFace'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return model, tokenizer




# GENERATE EXPERIMENTS
def generate(exp, output_dir, num_runs=10, max_items=0):
    'Build and write random + controlled runs from a Builder'
    for run in tqdm(range(num_runs), desc='generating runs'):
        for order in ['random', 'alternating', 'block']:

            if order == 'random':
                run_data = exp.random_run(max_items=max_items)
            else:
                run_data = exp.controlled_run(max_items=max_items, order=order)

            label = f'{order}{run}'
            exp.build_prefixes(run_data, run_label=label)
            exp.write_prefixes(output_dir, run_label=label)




# INFERENCE
def inference(exp, model, tokenizer, output_dir, device='cpu'):
    'Compute surprisals for every prefix in every run'
    os.makedirs(output_dir, exist_ok=True)

    is_aligner = isinstance(exp, Aligner)

    for label, prefixes in tqdm(exp.outputs.items(), desc='scoring runs', total=len(exp.outputs)):
        rows = []

        for sentence_id, prefix in enumerate(prefixes, start=1):
            sent_surp  = sentence_surprisal(prefix, model, tokenizer, device=device)
            word_surps = word_surprisal(prefix, model, tokenizer, device=device)

            row = {
                'run':                  label,
                'sentence_id':          sentence_id,
                'sentence_surprisal':   sent_surp,
                'word_surprisals':      str({w['word']: round(w['surprisal'], 4) for w in word_surps}) if word_surps else None,
            }
            if is_aligner:
                row['participant'] = label
            rows.append(row)

        pd.DataFrame(rows).to_csv(f'{output_dir}/{label}_surprisals.csv', index=False)




if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument('-i', '--input', type=str, default='sents.csv',
                        help='Input file.')

    parser.add_argument('-o', '--output_dir', type=str, default='runs',
                        help='Output directory.')

    parser.add_argument('-n', '--num_runs', type=int, default=10,
                        help='Number of runs to generate, if building.')

    parser.add_argument('--max_items', type=int, default=0,
                        help='Max items per run. Defaults to all items.')

    parser.add_argument('-t', '--type', const='build', nargs='?', default='build',
                        choices=['build', 'align'])

    parser.add_argument('-m', '--model', nargs='+', default='gpt2',
                        choices=['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'])

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, tokenizer = load_model(args.model, device=device)

    if args.type == 'build':
        exp = Builder()
        exp.load_stimuli(args.input)
        generate(exp, args.output_dir, num_runs=args.num_runs, max_items=args.max_items)

    else:
        exp = Aligner()
        exp.load_collected_data(args.input)
        exp.build_prefixes()

    inference(exp, model, tokenizer, args.output_dir, device=device)