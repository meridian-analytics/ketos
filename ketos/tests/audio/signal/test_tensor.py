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
import numpy as np
import tensorflow as tf
import ketos.audio.signal.tensor as te


# ensure reproducible test results
np.random.seed(1)
tf.random.set_seed(1)


inputs = [[1, 2, 3], np.array([1, 2, 3]), tf.constant([1, 2, 3])]


@pytest.mark.parametrize("x", inputs, ids=["list", "ndarray", "tensor"])
def test_ensure_tensor(x):
    x = te.ensure_tensor(x)
    assert tf.is_tensor(x)


def test_resample():
    """Test that the `resample` function can downsample an array of 1s from 1,000 to 100 Hz"""
    sr = 1000
    new_sr = 100
    x = tf.ones(sr)
    y = te.resample(x, new_sr, sr)
    assert y.shape == (100,)
    attrs = {"samplerate": sr}
    y = te.resample(x, new_sr, attrs=attrs)
    assert y.shape == (100,)
    assert attrs == {"samplerate": new_sr}


def test_subtract_first_svd_mode_one_row_with_ones():
    """Checks that the `subtract_first_svd_mode` behaves as expected on a simple input
    with zeros everywhere except one row with ones. After subtracting the first SVD
    mode we expect the residual tensor to have zeros everywhere.
    """
    # create a simple input tensor
    x = np.zeros((4, 12, 24, 1))
    x[:, 6, :, :] = 1
    x = tf.convert_to_tensor(x, np.float32)

    # subtract the first SVD mode
    y = te.subtract_first_svd_mode(x)

    # check that output is as expected
    assert y.shape == x.shape
    assert np.all(np.isclose(y.numpy(), 0.0, atol=1e-6))


def test_subtract_first_svd_mode_uniform():
    """Test the `subtract_first_svd_mode` function with a uniform input tensor
    to check for meaningful subtraction. Since the input is homogeneous, removing
    the first SVD mode should reduce it close to zero, as there are no other modes.
    """
    batch_size, height, width = 2, 32, 32
    constant_value = 5.0
    x = tf.fill((batch_size, height, width, 1), constant_value)

    result = te.subtract_first_svd_mode(x)
    result_values = result.numpy()

    # Expect the output to have much lower variance than the constant input
    assert np.allclose(
        np.var(result_values), 0, atol=1e-3
    ), "First mode subtraction failed on constant input."


def test_subtract_first_svd_mode_shape_preservation():
    """Test that the output shape of `subtract_first_svd_mode` matches the input shape."""
    batch_size, height, width = 10, 128, 128
    x = tf.random.normal((batch_size, height, width, 1))

    result = te.subtract_first_svd_mode(x)
    assert result.shape == x.shape, f"Expected shape {x.shape}, but got {result.shape}"


def test_subtract_first_svd_mode_energy_levels():
    """Test that the first SVD mode is subtracted by comparing energy levels."""
    batch_size, height, width = 5, 64, 64
    x = tf.random.normal((batch_size, height, width, 1))

    # Original SVD components
    x_flat = x[..., 0]
    s, u, v = tf.linalg.svd(x_flat)
    first_mode_energy = tf.reduce_sum(s[:, 0] ** 2)

    # Run the function and get the result's SVD
    result = te.subtract_first_svd_mode(x)
    result_flat = result[..., 0]
    s_res, _, _ = tf.linalg.svd(result_flat)
    result_energy = tf.reduce_sum(s_res[:, 0] ** 2)

    # Ensure first mode energy is reduced after subtraction
    assert result_energy < first_mode_energy, "First mode was not effectively removed."


def test_subtract_first_svd_mode_no_side_effect_on_noise_removal():
    """Test that the `subtract_first_svd_mode` function reduces noise while retaining subtle features."""
    batch_size, height, width = 3, 64, 64
    # Create noisy data with subtle patterns
    signal = np.sin(np.linspace(0, np.pi, width))
    signal_batch = np.tile(signal, (batch_size, height, 1))
    noise = np.random.normal(0, 0.1, (batch_size, height, width))
    x = tf.convert_to_tensor((signal_batch + noise)[..., np.newaxis], dtype=tf.float32)

    result = te.subtract_first_svd_mode(x)

    # Check if output has lower noise variance without entirely losing the underlying signal structure
    original_var = tf.math.reduce_variance(x)
    result_var = tf.math.reduce_variance(result)

    assert result_var < original_var, "Noise was not reduced as expected in the output."


def test_to_decibel():
    """Test that the `to_decibel` function converts values correctly to dB scale.
    This checks the core functionality of the dB conversion."""
    # Input tensor with known values
    x = tf.constant([[1.0, 10.0], [100.0, 1000.0]], dtype=tf.float32)
    result = te.to_decibel(x).numpy()

    # Expected dB values: 0 dB, 20 dB, 40 dB, 60 dB
    expected = 20 * np.log10(np.array([[1.0, 10.0], [100.0, 1000.0]]))

    # Check that results match expected values within a small tolerance
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def test_to_decibel_zero_values():
    """Test that the function handles zero values by replacing them with a small constant."""
    # Input tensor with zeros
    x = tf.constant([[0.0, 1.0], [10.0, 100.0]], dtype=tf.float32)
    result = te.to_decibel(x)

    # Expected output: since log10(0) is undefined, zeros should not cause errors
    # We verify that no -inf is in the result and that the result is finite
    assert tf.reduce_all(
        tf.math.is_finite(result)
    ), "Result contains -inf or NaN due to zero values in input."


def test_to_decibel_shape_preservation():
    """Test that the `to_decibel` function preserves the input shape."""
    # Random input tensor with specific shape
    batch_size, height, width = 5, 64, 64
    x = tf.random.uniform(
        (batch_size, height, width), minval=1.0, maxval=1000.0, dtype=tf.float32
    )
    result = te.to_decibel(x)

    # Check that output shape matches input shape
    assert result.shape == x.shape, f"Expected shape {x.shape}, but got {result.shape}"


def test_normalize_zero_mean():
    """Test that the output of the `normalize` function has near-zero mean along non-batch axes."""
    x = tf.random.uniform((10, 64, 64, 1), minval=1.0, maxval=10.0, dtype=tf.float32)
    result = te.normalize(x)

    # Check if the mean along non-batch axes is close to zero
    mean = tf.math.reduce_mean(result, axis=(1, 2, 3))
    assert np.allclose(
        mean.numpy(), 0, atol=1e-5
    ), "Mean is not zero after normalization."


def test_normalize_unit_std():
    """Test that the output of the `normalize` function has unit standard deviation along non-batch axes."""
    x = tf.random.uniform((10, 64, 64, 1), minval=1.0, maxval=10.0, dtype=tf.float32)
    result = te.normalize(x)

    # Check if the standard deviation along non-batch axes is close to one
    std = tf.math.reduce_std(result, axis=(1, 2, 3))
    assert np.allclose(
        std.numpy(), 1, atol=1e-5
    ), "Standard deviation is not one after normalization."


def test_normalize_shape_preservation():
    """Test that the `normalize` function preserves the input shape."""
    x = tf.random.uniform((5, 32, 32, 3), minval=1.0, maxval=10.0, dtype=tf.float32)
    result = te.normalize(x)

    # Check that output shape matches input shape
    assert result.shape == x.shape, f"Expected shape {x.shape}, but got {result.shape}"


def test_normalize_constant_input():
    """Test that the `normalize` function handles constant input without division by zero."""
    x = tf.constant(5.0, shape=(3, 64, 64, 1), dtype=tf.float32)
    result = te.normalize(x)

    # Check if the output is zero (mean of zero, std deviation handled)
    assert np.allclose(
        result.numpy(), 0, atol=1e-5
    ), "Normalization failed on constant input."


def test_normalize_large_range_input():
    """Test that the `normalize` function handles a large range of input values correctly."""
    x = tf.random.uniform((2, 64, 64, 1), minval=1e-10, maxval=1e10, dtype=tf.float32)
    result = te.normalize(x)

    # Check that mean is approximately zero and std is approximately one
    mean = tf.math.reduce_mean(result, axis=(1, 2, 3))
    std = tf.math.reduce_std(result, axis=(1, 2, 3))
    assert np.allclose(
        mean.numpy(), 0, atol=1e-5
    ), "Mean is not zero with large range input."
    assert np.allclose(
        std.numpy(), 1, atol=1e-5
    ), "Standard deviation is not one with large range input."


def test_magnitude_spectrogram_sine_wave(sine_audio):
    """Check that we can compute the magnitude spectrogram of a sine wave
    with sampling rate of 44100 Hz, tonal frequency of 2000 Hz, and
    duration of 3 seconds.
    """
    sr = sine_audio.samplerate
    window_size = 1.0
    step_size = 0.25

    # add batch dimension
    x = sine_audio.data[np.newaxis, :]

    # collect args for computing normalized magnitude spectrogram on decibel scale
    args = dict(
        window_size=window_size,
        step_size=step_size,
        samplerate=sr,
    )

    y = te.magnitude_spectrogram(x, **args)

    # check that output is a tensorflow tensor, even when input is a numpy array
    assert isinstance(y, tf.Tensor)

    assert len(y.shape) == 4

    # batch size of 1 and 1 `color`` channel
    assert y.shape[0] == y.shape[-1] == 1

    # with a 3-s input signal, window size of 1s and step size of 0.25s,
    # we expect the spectrogram to have 9 time bins
    assert y.shape[1] == 9

    # and sr//2 + 1 frequency bins
    assert y.shape[2] == sr // 2 + 1

    # check that the tonal is at the right frequency bin
    b = np.argmax(y.numpy(), axis=2)[0, 0, 0]
    df = sr / 2.0 / y.shape[2]
    f = b * df
    assert np.all(np.abs(f - 2000) < df)
