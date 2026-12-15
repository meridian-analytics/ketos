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

import pytest
import os
import numpy as np
from ketos.audio import from_recipe
from ketos.audio.waveform import Waveform
from ketos.audio.spectrogram import MagSpectrogram
from ketos.audio.load import load
from ketos.audio.signal.ndarray import ensure_ndarray
from ketos.tests.conftest import path_to_assets


def test_mag_spectrogram():
    """Check that we can create a MagSpectrogram instance from an audiofile and 
    apply some basic transformations to it, and that the obtained spectrogram 
    is equivalent to that computed with the transforms (i.e. not using the class 
    interface)."""
    path = os.path.join(path_to_assets, "grunt-2kHz.flac")
    spec_kwargs = {"window_size": 0.10, "step_size": 0.04, "window": "hamming"}
    spec1 = MagSpectrogram.from_audiofile(path, spec_kwargs)
    spec1 = spec1.to_decibel()

    # recreatre from recipe using Spectrogram class
    recipe = spec1.recipe.copy()
    spec2 = from_recipe(recipe, path)

    assert np.all(spec1.data == spec2.data)

    # or, not using the class implementation, but just the transforms:
    x, sr = load(path)
    attrs = {"samplerate": sr}
    x = recipe(x, attrs)

    x = ensure_ndarray(x)[..., 0]

    assert np.all(spec1.data == x)

    # add a non-ketos transformation to the recipe
    attrs = {"samplerate": sr}
    recipe.add("scipy.ndimage.gaussian_filter", kwargs={"sigma": 3.2})
    x, sr = load(path)
    x = recipe(x, attrs)

    # add a non-ketos transformation with positional args to the recipe
    attrs = {"samplerate": sr}
    recipe.add("numpy.add", args=(3,))
    x, sr = load(path)
    x = recipe(x, attrs)

    # add an invalid transformation to the recipe
    attrs = {"samplerate": sr}
    recipe.add("invalid.module.invalid.function", {"blabla": 1.2})
    x, sr = load(path)
    with pytest.raises(ValueError):
        recipe(x, attrs)


def test_crop():
    """Check that the crop method works as it should"""
    path = os.path.join(path_to_assets, "grunt-2kHz.flac")
    spec_kwargs = {"window_size": 0.12, "step_size": 0.04, "window": "hamming"}
    spec = MagSpectrogram.from_audiofile(path, spec_kwargs)
    assert np.isclose(spec.freq_axis.max(), 1000, rtol=1e-12)
    assert spec.shape == (73, 121)

    spec = spec.crop(new_freq_max=800)
    delta = spec.freq_axis.bin_width()
    assert np.isclose(spec.freq_axis.max(), 800, atol=delta)
    assert spec.shape == (73, 97)


def test_griffinlim():
    """Check that the griffinlim method works as it should"""
    random_state = 1
    np.random.seed(random_state)
    freq = 100
    sr = 1000
    duration = 1.0
    wf_in = Waveform.cosine(freq, sr, duration)
    window_size=0.1
    step_size=0.025
    for pad_end in [True, False]:
        mag = MagSpectrogram.from_waveform(wf_in, window_size=window_size, step_size=step_size, window="hann", pad_end=pad_end)
        wf_out = mag.griffinlim(n_iter=200, random_state=random_state)

        # check that dimensions are the same
        assert wf_in.data.shape == wf_out.data.shape

        # reconstructed waveform has artifacts at the end points so exclude those
        n = int(sr / freq)
        x = wf_in.data[n:-n]
        y = wf_out.data[n:-n]

        # compare FFt norms
        x = np.abs(np.fft.rfft(x))
        y = np.abs(np.fft.rfft(y))

        # check that FFTs have narrow peak at same position 
        ix = np.argmax(x)
        iy = np.argmax(y)
        assert ix == iy
        assert y[iy-2] < y[iy] / 10.
        assert y[iy+2] < y[iy] / 10.
