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

import os
import numpy as np
from ketos.tests.conftest import path_to_assets
from ketos.audio.recipe import Recipe
from ketos.audio.load import load


def test_recipe():
    # Create a new recipe
    recipe = Recipe()

    # Use Ketos transformations to downsample the signal to 1,000 Hz,
    # compute the magnitude spectrogram and finally convert to decibels,
    recipe.add("tensor.resample", kwargs={"new_samplerate": 1000})
    recipe.add(
        "tensor.magnitude_spectrogram",
        kwargs={
            "window_size": 0.12,
            "step_size": 0.04,
            "window": "hann",
            "add_color_axis": False,
        },
    )
    recipe.add("tensor.to_decibel")

    # Finally, use Scipy's `gaussian_filter` function to blur the spectrogram,
    recipe.add("scipy.ndimage.gaussian_filter", kwargs={"sigma": 3.2})

    # Save the recipe to a JSON file
    recipe_path = "ketos/tests/assets/tmp/myrecipe.json"
    recipe.save(recipe_path)

    # Check that file was saved
    assert os.path.exists(recipe_path)

    # Load the recipe again, at a later time
    saved_recipe = Recipe.load(recipe_path)

    # Load some acoustic data
    path = os.path.join(path_to_assets, "grunt1.flac")
    x, sr = load(path)

    # Apply the transformations
    attrs = {"samplerate": sr}
    x = saved_recipe.apply(x, attrs)

    # Check that x is now a 2D ndarray
    assert isinstance(x, np.ndarray)
    assert np.ndim(x) == 2

    # Cleanup
    os.remove(recipe_path)
