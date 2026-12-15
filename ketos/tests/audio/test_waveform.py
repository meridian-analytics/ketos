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
from ketos.audio.waveform import Waveform, superposition


def test_scale_amplitude():
    """Check that we can apply an amplitude scaling factor to a waveform"""
    freq = 10
    sr = 100
    wf = Waveform.cosine(freq, sr)
    max_ampl = np.max(wf.data)
    wf1 = 2.1 * wf
    assert np.max(wf.data) == max_ampl
    assert np.max(wf1.data) == 2.1 * max_ampl
    wf2 = wf * 3.3
    assert np.max(wf.data) == max_ampl
    assert np.max(wf2.data) == 3.3 * max_ampl


def test_superposition():
    """Test that we can superimpose two waveforms"""
    freq = 10
    sr = 100
    annot1 = {"label": 1, "start": 0.1, "end": 0.2}
    annot2 = {"label": 2, "start": 0.2, "end": 0.3}

    wf1 = Waveform.cosine(frequency=freq, samplerate=sr)
    num_samples = wf1.data.shape[0]
    wf1.annotations.append(annot1)

    wf2 = Waveform.gaussian_noise(samplerate=sr, num_samples=num_samples, sigma=0.2)
    wf2.annotations.append(annot2)

    wf = superposition([wf1, wf2])
    assert np.all(wf.data == wf1.data + wf2.data)
    assert wf.annotations == [annot1, annot2]
