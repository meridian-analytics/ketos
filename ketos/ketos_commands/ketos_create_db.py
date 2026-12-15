import numpy as np
import yaml
import json
import pandas as pd
import random
import tables as tb
import os
import sys
import importlib
from collections import defaultdict
from tqdm import tqdm
from pathlib import Path
from ketos.data_handling.annotation_handling import standardize, adjust_segment_interval, segment_files_continuous, split_annotations_to_segments, generate_time_shifted_segments, create_random_segments
from ketos.data_handling.data_handling import file_duration_table
from ketos.data_handling.hdf5_interface import generate_table_description, create_table, insert_representation_row, insert_annotation_row, save_attributes, generate_annotation_table_description
from ketos.audio.recipe import Recipe
from ketos.audio.load import from_recipe


def load_config(file_path):
    with open(file_path, 'r') as f:
        content = f.read()
        try:
            return json.loads(content)  # Try JSON first
        except json.JSONDecodeError:
            return yaml.safe_load(content)  # Then try YAML

def strip_leading_slash(path_str: str) -> str:
    return path_str.lstrip('/')

def _get_next_annotation_id(h5file):
    max_id = -1
    for node in h5file.walk_nodes("/", classname='Table'):
        if 'annotation_id' in node.colnames:
            col = node.cols.annotation_id[:]
            if len(col) > 0:
                max_id = max(max_id, col.max())
    return max_id + 1

def _assign_global_annotation_ids(df, h5file=None, start_id=None):
    if start_id is None:
        if h5file is None:
            raise ValueError("Either h5file or start_id must be provided.")
        start_id = _get_next_annotation_id(h5file)

    if 'annotation_id' not in df.columns:
        df.insert(1, 'annotation_id', range(len(df)))

    df['annotation_id'] = df['annotation_id'] + start_id
    return df

def enable_custom_module(custom_module: str | None):
    """
    Allow custom transforms referenced in a Recipe to be importable.

    custom_module can be:
      - a dotted module path, e.g. "my_pkg.ketos_ext"
      - a filesystem path to a directory that should be added to sys.path
        (e.g. "/home/bruno/my_ketos_plugins")
    """
    if not custom_module:
        return

    p = Path(custom_module)
    if p.exists():
        # If it's a directory, add it directly; if it's a file, add its parent.
        sys.path.insert(0, str(p if p.is_dir() else p.parent))
        return

    # Otherwise treat it as a dotted module path
    importlib.import_module(custom_module)

def create_db(data_dir, 
              recipe: str, 
              duration: float,
              annotations=None, 
              avoid_annotations=False,
              annotation_step=0, 
              step_min_overlap=0.5, 
              labels=None, 
              output=None, 
              table_name='/', 
              random_selections=None, 
              overwrite=False, 
              seed=None,
            #   custom_module=None,
              n_samples=None,
              only_augmented=False, 
              mode='snapshot' # or continuous
              ):
    """
    """
    
    # Initialize random seed for reproducibility
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    if output is None:
        output = "create_db_dir/db.h5"
    output = Path(output)

    # Ensure output is an absolute path
    if not output.is_absolute():
        output = Path.cwd() / output

    # Create the directory if it doesn't exist
    output.parent.mkdir(parents=True, exist_ok=True)

    if overwrite and output.exists():
        output.unlink()
    
    # Raise an exception if both annotations and random_selections are None
    if random_selections is None and annotations is None:
        raise Exception("Missing value: Either annotations or random_selection must be defined.")
    
    # Load recipe from JSON/YAML file
    # Question: do we also want to be able to extract the recipe from a .kt file?
    # enable_custom_module(custom_module)
    recipe = Recipe.load(recipe)
    representation_name = "data"


    selections = {}
    
    print('Extracting files durations')
    files = file_duration_table(data_dir, num=None)

    # Creating a dictionary for quick and easy lookup and access: {filename: duration}
    file_durations = dict(zip(files["filename"], files["duration"]))

    if annotations is not None: # If an annotation table is provided
        annots = pd.read_csv(annotations)
        annots = standardize(annots, labels=labels) # Standardize annotations by mapping labels to integers
        # Drop ignore labels (-1)
        annots = annots[annots["label"] != -1].reset_index(drop=True)

        if not overwrite and output.exists():
            with tb.open_file(output, mode='a') as h5file:
                annots = _assign_global_annotation_ids(annots, h5file)

    if mode == 'snapshot':
        if not avoid_annotations:    
            # Get the list of unique labels after processing
            labels = annots.label.unique().tolist()
            
            # Check if start and end times are present in the annotation dataframe
            if 'start' in annots.columns and 'end' in annots.columns:
                for label in labels:
                    # Define segments for the given label based on annotation data
                    selections[label] = adjust_segment_interval(annots, duration=duration, center=True)

                    # If annotation_step is set, create time-shifted instances"
                    if annotation_step > 0:
                        shifted_segments = generate_time_shifted_segments(
                            selections[label], 
                            step=annotation_step, 
                            min_overlap=step_min_overlap, 
                            include_unshifted=False
                        )
                        
                        if only_augmented:
                            # Only include the time-shifted segments and discard the original ones
                            selections[label] = shifted_segments
                        else:
                            # Concatenate the original segments with the new time-shifted instances
                            selections[label] = pd.concat([selections[label], shifted_segments], ignore_index=True)

                    # Filter out invalid annotations
                    selections[label] = selections[label][
                        (selections[label]['start'] >= 0) &  # Start time must be non-negative
                        (selections[label].apply(lambda row: row['end'] <= file_durations.get(row['filename'], float('inf')), axis=1))  # End time must be within file duration
                    ]
            else:
                # Treat annotations as selections directly 
                # This will happen when 'start' and 'end' are not present in the annotation dataframe
                for label in labels:
                    selections[label] = annots.loc[annots['label'] == label]

        # Generating new random segments
        if random_selections is not None: 
            num_segments = random_selections[0] # Number of segments to generate
            
            if num_segments == 'same' and (annotations is None or avoid_annotations):
                raise ValueError("The number of random samples to generate cannot be 'same' when annotations are only used for avoidance.")

            if num_segments == 'same': # If num_segments is 'same', generate as many samples as the largest selection
                biggest_selection = max(len(selections[label]) for label in labels)
                num_segments = biggest_selection

            print(f'\nGenerating {num_segments} samples with label {random_selections[1]}...')

            # If specific filenames for random selection are provided, filter the file list based on them
            if random_selections[2]:
                with open(random_selections[2], 'r') as file:
                    filenames = file.read().splitlines()
                files = files[files['filename'].isin(filenames)]
            
            # Generate random segments based on the file durations and label
            rando = create_random_segments(files, duration, num_segments, label=random_selections[1], annotations=annots)
            
            if output.exists() and len(rando) > 0:
                with tb.open_file(output, mode='a') as h5file:
                    rando = _assign_global_annotation_ids(rando, h5file)
            elif annots is not None and not avoid_annotations:
                max_existing_id = annots['annotation_id'].max() if 'annotation_id' in annots.columns else -1
                start_id = max_existing_id + 1
                rando = _assign_global_annotation_ids(rando, start_id=start_id)
            else:
                rando = _assign_global_annotation_ids(rando, start_id=0)

            if labels is None or avoid_annotations: # if no annotations were provided, or if annotations are only used for avoidance, initialize the labels list
                labels = []
                
            if random_selections[1] in labels: 
                # if the random selection label already exists in the selections, concatenate the generatiosn with the selections that already exist
                selections[random_selections[1]] = pd.concat([selections[random_selections[1]], rando], ignore_index=False) # concatenating the generated random selections with the existings selections
            else:
                # if the random selections label did not yet exist in the selections, add it to the list of labels
                labels.append(random_selections[1])
                selections[random_selections[1]] = rando

    elif mode == 'continuous':
        if random_selections is not None:
            raise ValueError("Random selections are not supported in continuous mode.")

        selections = segment_files_continuous(file_durations, duration)
        
        if annotations is not None:
            # split annotations across segments, preserving annotation_id
            # If an annotation is between two segments, it will be split into two annotations with the same annotation_id
            annots = split_annotations_to_segments(annots, selections)
    
    # Strip leading slashes from filenames
    dfs = selections.values() if mode == "snapshot" else [selections]
    for df in dfs:
        df['filename'] = df['filename'].apply(strip_leading_slash)

    print('\nCreating HDF5 db...')
    with tb.open_file(output, mode='a') as h5file:
        if mode == 'snapshot':
            first_key = next(iter(selections.keys()))
            first_row = selections[first_key].iloc[0]
        else:
            first_row = selections.iloc[0]
        
        start = first_row.get('start', 0)
        
        # i dont think this is robust, i think the load function should handle deciding to use as_numpy=True or not
        needs_numpy=False
        # if custom_module:
        #     needs_numpy = True
        # Load the first sample to determine the table shape
        sp = from_recipe(
            recipe = recipe,
            filepath = os.path.join(data_dir, first_row['filename']),
            start = start,
            end = start + duration,
            as_numpy = needs_numpy,
        ).data.shape

        table = create_table(
            h5file, 
            table_name, 
            generate_table_description(sp, representation_name, inline_label=True if mode=='snapshot' else False), 
            table_name='data'
        )

        if mode == 'continuous':
            # Check whether any selection includes frequency fields
            has_freq = any(
                col in annots.columns 
                for col in ("freq_min", "freq_max")
            )
            annotation_table = create_table(
                h5file, 
                table_name, 
                generate_annotation_table_description(include_freq=has_freq), 
                table_name='annotations'
            )
    
        if "label_dict" in annots.attrs:
                save_attributes(table if mode == 'snapshot' else annotation_table, {"label_dict": annots.attrs["label_dict"]})
            
        if mode == 'snapshot':
            # Loop through each label and add its data to the table
            for label in labels:
                print(f'\nAdding data with label {label} to table {table_name}/data with shape {sp}...')
                selections_label = selections[label]

                # If n_samples is specified, randomly sample from the selections
                if n_samples is not None:
                    selections_label = selections_label.sample(n=n_samples)  

                for _, row in tqdm(selections_label.iterrows(), total=selections_label.shape[0]):
                    start = 0
                    if 'start' in row.index:
                        start = row['start']

                    file_path = os.path.join(data_dir, row['filename'])
                    representation_data = from_recipe(
                        recipe = recipe,
                        filepath = file_path,
                        start = start,
                        end = start + duration,
                        as_numpy = needs_numpy,
                    ).data

                    # Insert spectrogram data into the table
                    insert_representation_row(
                        table, row['filename'], 
                        start, representation_data, 
                        representation_name=representation_name, 
                        label=row.get('label', None), 
                        annotation_id=row.get('annotation_id', None)
                    )
            
            if "label_dict" in annots.attrs:
                save_attributes(table, {"label_dict": annots.attrs["label_dict"]})

        if mode == 'continuous':
            print(f'\nAdding data to table {table_name}/data with shape {sp}...')
            segment_map = defaultdict(list)  # lookup table keyed by filename
            # First pass: insert representations and store data_index mapping
            for _, seg in tqdm(selections.iterrows(), total=selections.shape[0]):
                file_path = os.path.join(data_dir, seg['filename'])
                representation_data = from_recipe(
                    recipe = recipe,
                    filepath = file_path,
                    start = seg['start'],
                    end = seg['start'] + duration,
                    as_numpy = needs_numpy,
                ).data
                
                # Insert spectrogram data into the table
                data_index = insert_representation_row(
                    table, 
                    seg['filename'], 
                    seg['start'], # RELATIVE TO FILE
                    representation_data, 
                    representation_name=representation_name, 
                )

                segment_map[seg['filename']].append({
                    "start": seg['start'],
                    "end": seg['end'],
                    "data_index": data_index
                })
                # we could sort the segment_map lists by start time here to apply binary search, but I dont think this extra complexity is necessaray

            print(f'Adding annotations to table {table_name}/annotations...')
            # Second pass: insert annotations, look up segment once
            for _, ann in annots.iterrows():
                segments = segment_map.get(ann['filename'], [])
                for seg in segments:
                    if seg["start"] <= ann["start"] < seg["end"]:
                        insert_annotation_row(
                            annotation_table,
                            seg["data_index"],
                            annotation_id=ann['annotation_id'],
                            start=ann['start'] - seg['start'],  # relative to segment
                            end=ann['end'] - seg['start'],
                            label=ann['label'],
                            freq_min=ann.get('freq_min', None),
                            freq_max=ann.get('freq_max', None),
                        )

            if "label_dict" in annots.attrs:
                save_attributes(annotation_table, {"label_dict": annots.attrs["label_dict"]})

def main():
    import argparse
    class ParseKwargs(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            if len(values) == 1 and not '=' in values[0]:  # Single value
                setattr(namespace, self.dest, [int(values[0])] if values[0].isdigit() else [values[0]])
            elif not any('=' in value for value in values):  # List of values
                setattr(namespace, self.dest, [int(val) if val.isdigit() else val for val in values])
            else:  # Key-value pairs
                kwargs = {}
                for value in values:
                    if '=' not in value:
                        parser.error(f"Invalid format for {option_string}: expected key=value but got '{value}'")
                    key, val = value.split('=')
                    if val.isdigit():
                        val = int(val)
                    kwargs[key] = val
                setattr(namespace, self.dest, kwargs)
                
    class RandomSelectionsAction(argparse.Action):
        def __call__(self, parser, namespace, values, option_string=None):
            if len(values) < 2:
                parser.error("--random_selections requires at least two arguments")
            x = values[0] if values[0] == 'same' else int(values[0])
            y = int(values[1])
            z = values[2] if len(values) > 2 else None
            setattr(namespace, self.dest, (x, y, z))

    # parse command-line args
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', type=str, help='Path to the directory containing the audio files')
    parser.add_argument('recipe', type=str, help='Path to the audio recipe config file')    
    parser.add_argument('duration', type=float, help='Segment duration in seconds.')
    parser.add_argument('--annotations', default=None, type=str, help='Path to the annotations .csv')
    parser.add_argument('--avoid_annotations', action='store_true',
                    help="Use annotations only for avoidance when paired with --random_selections. By default, annotations are inserted into the database.")
    parser.add_argument('--annotation_step', default=0, type=float, help='(snapshot mode only) Produce multiple time shifted representations views for each annotated  section by shifting the annotation  \
                window in steps of length step (in seconds) both forward and backward in time. The default value is 0.')
    parser.add_argument('--step_min_overlap', default=0.5, type=float, help='(snapshot mode only) Minimum required overlap between the annotated section and the representation view, expressed as a fraction of whichever of the two is shorter. Only used if step > 0.')
    parser.add_argument('--labels', default=None, nargs='*', action=ParseKwargs, help='Specify a label mapping. Example: --labels background=0 upcall=1 will map labels with the string background to 0 and labels with string upcall to 1. \
        Any label not included in this mapping will be discarded. If None, will save every label in the annotation csv and will map the labels to 0, 1, 2, 3....')
    parser.add_argument('--table_name', default='/', type=str, help="Table name within the database where the data will be stored. Must start with a foward slash. For instance '/train'")
    parser.add_argument('--random_selections', default=None, nargs='+', type=str, action=RandomSelectionsAction, help=' (snapshot mode only) Will generate random x number of samples with label y. By default, all files in the data_dir and subdirectories will be used.  \
                        To limit this, pass a .txt file with the list of filenames relative to data/dir to sample from. --random_selections x y z (Where z is the optional text file)')
    parser.add_argument('--seed', default=None, type=int, help='Seed for random number generator')
    parser.add_argument('--output', default=None, type=str, help='HDF5 dabase name. For isntance: db.h5')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite the database. Otherwise append to it')
    # parser.add_argument(
    #     "--custom_module",
    #     type=str,
    #     default=None,
    #     help="Optional module path or directory added to PYTHONPATH so custom recipe transforms can be imported.",
    # ) 
    parser.add_argument('--only_augmented', action='store_true', help='Only include time-shifted instances without original annotations')
    parser.add_argument('--n_samples', default=None, type=int, help='(snapshot mode only) Number of samples to randomly select per label from the selections. If None, use all available samples.')
    parser.add_argument('--mode', default='snapshot', choices=['snapshot', 'continuous'], help="Whether to store data in 'snapshot' (default) or 'continuous' mode")

    args = parser.parse_args()

    create_db(
        data_dir=args.data_dir,
        recipe=args.recipe,
        duration=args.duration,
        annotations=args.annotations,
        avoid_annotations=args.avoid_annotations,
        annotation_step=args.annotation_step,
        step_min_overlap=args.step_min_overlap,
        labels=args.labels,
        output=args.output,
        table_name=args.table_name,
        random_selections=args.random_selections,
        overwrite=args.overwrite,
        seed=args.seed,
        # custom_module=args.custom_module,
        only_augmented=args.only_augmented,
        n_samples=args.n_samples,
        mode=args.mode
    )

if __name__ == "__main__":
    main()