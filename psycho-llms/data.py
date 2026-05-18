import numpy as np
import pandas as pd
import random
import os

################################
##### FUNCTIONS 
################################

def nested_dict(df):
    nested_dict = {}
    
    for _, row in df.iterrows():
        item = row['item']
        condition = row['condition']
        sentence = row['sentence']
        
        # Initialize the item key if it doesn't exist
        if item not in nested_dict:
            nested_dict[item] = {}
        
        # Add the condition-sentence pair
        nested_dict[item][condition] = sentence
    
    return nested_dict



################################
##### CLASSES 
################################

class Builder():
    'Class that builds experiments from sentence conditions.'

    def __init__(self):
        self.items = set()
        self.conditions = set()
        self.sents = set()
        self.outputs = {}

    # Load data from file
    def load_stimuli(self, filename):
        'Read in CSV file of stimuli | Get conditions'
        df = pd.read_csv(filename)

        # Add relevant items from df
        self.items.update(df['item'].unique())
        self.conditions.update(df['condition'].unique())
        self.sents.update(df['sentence'])

        # Make nested dict: {item: {cond1:sent, cond2:sent, ... condN:sent}}
        self.item_sent_conditions = nested_dict(df)

    # Generate a random run
    def random_run(self, max_items=0):
        'Generate a random run, balanced by condition'
        # If no specifications on maximum number of items,
        #   default to number of total items.
        if max_items == 0:
            max_items = len(self.items)

        items = list(range(1, max_items+1))
        conditions = list(self.conditions)

        # Each condition appears an equal number of times;
        #   any remainder is filled by sampling without replacement
        n_each = max_items // len(conditions)
        condition_pool = conditions * n_each
        condition_pool += random.sample(conditions, max_items % len(conditions))
        random.shuffle(condition_pool)

        # Randomly order the trials
        order = random.sample(items, max_items)

        run = []
        for item, condition in zip(order, condition_pool):
            run.append(self.item_sent_conditions[item][condition])

        return run

    # Generate a controlled run
    def controlled_run(self, max_items=0, order='alternating'):
        'Generate a controlled run, balanced by condition | order: alternating, block'
        if max_items == 0:
            max_items = len(self.items)

        items = list(range(1, max_items+1))
        conditions = list(self.conditions)

        # Same balancing logic as random_run
        n_each = max_items // len(conditions)
        counts = {c: n_each for c in conditions}
        for c in random.sample(conditions, max_items % len(conditions)):
            counts[c] += 1

        if order == 'alternating':
            # Shuffle so the starting condition varies across runs
            random.shuffle(conditions)
            condition_sequence = [conditions[i % len(conditions)] for i in range(max_items)]

        elif order == 'block':
            # Shuffle block order, then pack each condition together
            random.shuffle(conditions)
            condition_sequence = []
            for c in conditions:
                condition_sequence += [c] * counts[c]

        # Randomly assign items to positions
        order = random.sample(items, max_items)

        run = []
        for item, condition in zip(order, condition_sequence):
            run.append(self.item_sent_conditions[item][condition])

        return run

    def build_prefixes(self, run, run_label='run', bos_token='<|endoftext|>'):
        'Prepare files for generation'
        run = list(run)

        # Add special token to beginning 
        run[0] = f'{bos_token} {run[0]}'

        self.outputs[run_label] = [' '.join(run[:i+1]) for i, _ in enumerate(run)]

    def write_prefixes(self, output_dir, run_label='run'):
        'Write prefixes to CSV'
        os.makedirs(output_dir, exist_ok=True)

        rows = [{'prefix_id': i+1, 'prefix': prefix} for i, prefix in enumerate(self.outputs[run_label])]
        pd.DataFrame(rows).to_csv(f'{output_dir}/{run_label}.csv', index=False)




class Aligner():
    'Class that loads experiments that have already been run.'

    def __init__(self):
        self.participants = set()

    def load_collected_data(self, filename):
        'Read in CSV file of participant stimuli'
        df = pd.read_csv(filename)

        self.participants.update(df['participant'].unique())
        self.participant_sents = df.groupby('participant')['sentence'].apply(list).to_dict()

    def build_prefixes(self, bos_token='<|endoftext|>'):
        'Prepare files for generation'

        self.outputs = dict()
        for participant, sentences in self.participant_sents.items():
            sentences = list(sentences)
            sentences[0] = f'{bos_token} {sentences[0]}'
            self.outputs[participant] = [' '.join(sentences[:i+1]) for i, _ in enumerate(sentences)]

    def write_prefixes(self, output_dir):
        'Write one CSV per participant'
        os.makedirs(output_dir, exist_ok=True)

        for participant, prefixes in self.outputs.items():
            rows = [{'prefix_id': i+1, 'prefix': prefix} for i, prefix in enumerate(prefixes)]
            pd.DataFrame(rows).to_csv(f'{output_dir}/{participant}.csv', index=False)




if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument('-i', '--input_file', type=str, default='inputs/sentences.csv',
                        help='Input file.')
    
    parser.add_argument('-o', '--output_dir', type=str, default='runs',
                        help='Output directory.')
    
    parser.add_argument('-n', '--num_runs', type=int, default=10,
                        help='Number of runs to generate.')
    
    parser.add_argument('--max_items', type=int, default=0,
                        help='Max items per run. Defaults to all items.')

    parser.add_argument('-t', '--type', const='builder', nargs='?', default='builder',
                        choices=['builder', 'aligner'])
    
    args = parser.parse_args()

    if args.type == 'builder':
        exp = Builder()
        exp.load_stimuli(args.input_file)

        for run in range(args.num_runs):
            for order in ['random', 'alternating', 'block']:

                if order == 'random':
                    run_data = exp.random_run(max_items=args.max_items)
                else:
                    run_data = exp.controlled_run(max_items=args.max_items, order=order)

                exp.build_prefixes(run_data)
                exp.write_prefixes(args.output_dir, run_label=f'{order}{run}')

    else:
        exp = Aligner()
        exp.load_collected_data(args.input_file)
        exp.build_prefixes()
        exp.write_prefixes(args.output_dir)