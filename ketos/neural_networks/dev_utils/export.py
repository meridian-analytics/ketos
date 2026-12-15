# ================================================================================ #
#   Authors: Bruno Padovese, Fabio Frazao, and Oliver Kirsebom                     #
#   Contact: bpadovese@gmail.com, fsfrazao@dal.ca, oliver.kirsebom@gmail.com       #
#   Organization: MERIDIAN (https://meridian.cs.dal.ca/)                           #
#   Team: Data Analytics                                                           #
#   Project: ketos                                                                 #
#   Project goal: The ketos library provides functionalities for handling          #
#   and processing acoustic data and applying deep neural networks to sound        #
#   detection and classification tasks.                                            #
#                                                                                  #
#   License: GNU GPLv3                                                             #
#                                                                                  #
#       This program is free software: you can redistribute it and/or modify       #
#       it under the terms of the GNU General Public License as published by       #
#       the Free Software Foundation, either version 3 of the License, or          #
#       (at your option) any later version.                                        #
#                                                                                  #
#       This program is distributed in the hope that it will be useful,            #
#       but WITHOUT ANY WARRANTY; without even the implied warranty of             #
#       MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the              #
#       GNU General Public License for more details.                               # 
#                                                                                  #
#       You should have received a copy of the GNU General Public License          #
#       along with this program.  If not, see <https://www.gnu.org/licenses/>.     #
# ================================================================================ #

""" 'neural_networks.dev_utils.export' module within the ketos library

    This module contains utilities for saving ketos models in various formats.
"""
import tensorflow as tf
from tensorflow.saved_model import save as save_pb
from ketos.utils import ensure_dir
from zipfile import ZipFile
import json
import shutil
from pathlib import Path


def get_export_function(output_name):
    r""" Get the appropriate export function for the chosen format.

        The function automatically detects the output format from the filename 
        extension,

         * '.pb' or '.PB': protobuf
         * '.kt' or '.KT': ketos
         * '.ktpb' or '.KTPB': ketos-protobuf (compatible with PAMGuard)

        For any other extension, the ketos export function is used.

        Args:
            output_name: str
                The name of the exported model.
        
        Returns:
            : func
                The export function
    """
    if output_name[-3:].lower() == '.pb':
        return export_to_protobuf
    elif output_name[-3:].lower() == '.kt':
        return export_to_ketos
    else:
        return export_to_ketos


def export_to_protobuf(model, output_name, **kwargs):
    r""" Export a ketos model to Protobuf format (\*.pb).

        See also the related fuction :func:`export_to_ketos_protobuf`.

        Note that the model must be built before it can be saved.

        Args:
            model: 
                The ketos model to be exported. Usually created by one of the Interface 
                classes found in ketos.neural_networks (e.g.: ResNetInterface)
            output_name: str
                Folder where the exported model will be saved
    """
    assert model.model.built, "The model must be built. Call model.run_on_instance() on a sample input"

    # if the output directory does not already exist, create it
    ensure_dir(output_name)

    save_pb(obj=model.model, export_dir=output_name)
    

def export_to_ketos(model, output_name, checkpoint_name="cp-0000", audio_repr=None, audio_repr_file=None, custom_module=None, 
                 tmp_folder="tmp_export_folder", overwrite=True, metadata=None, extra=None, 
                 save_format="weights_only", **kwargs):
    r""" Export a ketos model to ketos format (\*.kt).

        If the output directory does not already exist, it is automatically created.

        The function generates a zipped archive containing,

         * the model weights (\*.weights.h5) or complete model (\*.keras) - Keras 3 format
         * the audio representation (audio_repr.json)
         * the ketos model recipe (recipe.json)

        Args:
            model: 
                The ketos model to be exported. Usually created by one of the Interface classes found 
                in ketos.neural_networks (e.g.: ResNetInterface)
            output_name: str
                The name of the exported model. Should have the extension \*.kt
            checkpoint_name: str
                The name of the checkpoint file that the model weights will be saved to. Optional.
                Note: the appropriate extension (.weights.h5 or .keras) will be added automatically.
            audio_repr: list or str
                Transformations applied to the acoustic data to obtain the representation passed as input 
                to the neural network. For example, 
                
                .. code-block:: json

                    [
                        {
                            "name": "tensor.magnitude_spectrogram",
                            "args": [],
                            "kwargs": {
                                "window_size": 0.12,
                                "step_size": 0.04,
                                "window": "hann",
                                "add_color_axis": false
                            }
                        },
                        {
                            "name": "tensor.to_decibel",
                            "args": [],
                            "kwargs": {}
                        },
                    ]
                
                Consult the :mod:`ketos.audio.recipe` module for more information about audio 
                representations. It is also possible to specify the path to a JSON or YAML file 
                containing the recipe for computing the audio representation.
            audio_repr_file: str
                Path to JSON file containing audio representation.
            custom_module: str
                Path to a custom module. The custom module can contain any number of files. Common files are user defined nn architecture, 
                audio representation, input transform function and output transform function. 
                All files inside the module will be saved to the ketos output file and can be later accessed to build the model for
                re-training or inference.
            tmp_folder: str
                The name of a temporary folder created during the model conversion. It will be deleted 
                upon sucessful execution. If the folder already exists, a 'FileExistsError will be thrown, 
                unless 'overwrite' is set to True.
            overwrite: bool    
                If True and the folder specified in 'tmp_folder' exists, the folder will be overwritten.
            metadata: dict
                Optional metadata dictionary. If passed, it will be added to the \*.kt output archive file. 
            extra: str, list(str)
                Full path to one or several additional files to be saved to the output \*.kt archive file.
            save_format: str
                The format for saving the model. Options are:
                
                 * "weights_only" (default): Save only the model weights (.weights.h5). 
                   The model architecture is reconstructed from the recipe when loading.
                   This is more flexible and allows modifications during loading (e.g., replace_top).
                 * "full_model": Save the complete model (.keras) including architecture, 
                   weights, optimizer state, and compilation info. This allows loading the 
                   model directly without needing to rebuild from recipe.
    """

    if not isinstance(extra, list) and extra is not None:
        extra = [extra]
    
    if save_format not in ("weights_only", "full_model"):
        raise ValueError(f"save_format must be 'weights_only' or 'full_model', got '{save_format}'")

    tmp_folder = Path(tmp_folder)
    # create tmp folder
    if tmp_folder.exists():
        if not overwrite:
            raise FileExistsError("{} already exists. If you want to overwrite it set the \
                'overwrite' argument to True.".format(tmp_folder))
        else:
            shutil.rmtree(tmp_folder)

    recipe = model._extract_recipe_dict()
    
    # Add save_format to recipe so we know how to load it
    recipe['save_format'] = save_format

    # The frontend and input shape are not part of the architecture recipe, but are needed to
    # rebuild the model (and its weights) when loading with save_format='weights_only'
    if hasattr(model.model, 'serialize_frontend'):
        recipe['frontend'] = model.model.serialize_frontend()
        recipe['input_shape'] = model.model.get_input_shape()

    if custom_module is not None:
        custom_module = Path(custom_module).resolve()

    # Prepare checkpoint name with correct extension based on save_format
    if checkpoint_name:
        # Remove any existing extension
        if checkpoint_name.endswith('.weights.h5'):
            checkpoint_name = checkpoint_name[:-11]
        elif checkpoint_name.endswith('.keras'):
            checkpoint_name = checkpoint_name[:-6]
        elif checkpoint_name.endswith('.ckpt'):
            checkpoint_name = checkpoint_name[:-5]
    else:
        # Default checkpoint name when none provided
        checkpoint_name = 'cp-final'
    
    # Create checkpoints directory
    checkpoints_dir = tmp_folder / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model based on format
    if save_format == "weights_only":
        checkpoint_name = checkpoint_name + '.weights.h5'
        model_path = checkpoints_dir / checkpoint_name
        model.model.save_weights(str(model_path))
    else:  # full_model
        checkpoint_name = checkpoint_name + '.keras'
        model_path = checkpoints_dir / checkpoint_name
        model.model.save(str(model_path))

    # save to zip archive
    with ZipFile(output_name, 'w') as archive:
        # save recipe 
        recipe_json = json.dumps(recipe) # converts the dict to a json_string
        archive.writestr('recipe.json', recipe_json)

        # save audio representation
        if audio_repr is not None:
            json_string = json.dumps(audio_repr, indent=4)
            archive.writestr('audio_repr.json', json_string)

        if audio_repr_file is not None:
            archive.write(audio_repr_file, 'audio_repr.json')

        # save metadata
        if metadata is not None:
            metadata_json = json.dumps(metadata)
            archive.writestr("metadata.json", metadata_json)

        # save model file(s) (Keras 3 format: .weights.h5 or .keras)
        if save_format == "weights_only":
            # Single weights file
            model_files = list(checkpoints_dir.glob('*.weights.h5'))
        else:
            # .keras is a zip file itself, save it as a single file
            model_files = list(checkpoints_dir.glob('*.keras'))
        
        for model_file in model_files:
            archive.write(model_file, Path("checkpoints", model_file.name))

        # Save custom module to the archive
        if custom_module is not None:
            files = custom_module.rglob('*.py')
            for file in files:
                archive.write(file, "custom/" + file.name)
    
        # save any extra contents  
        if extra is not None:   
            for extra_file in extra:
                archive.write(extra_file, Path(extra_file).name)

    # tidy up
    shutil.rmtree(tmp_folder)
