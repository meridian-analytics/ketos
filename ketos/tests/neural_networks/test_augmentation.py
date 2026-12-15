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
import pytest
import numpy as np
import tensorflow as tf
import ketos.neural_networks.augmentation as nna
import random
from ketos.neural_networks.augmentation import (
    blur,
    BlurLayer,
    gaussian_kernel,
    pitch_shift,
    PitchShiftLayer,
)
from ketos.neural_networks.augmentation import (
    noise,
    NoiseLayer,
    white_noise_generator,
    tonal_noise_generator,
    band_mask_spectrogram,
    BandMaskLayer,
)


@pytest.fixture
def sample_spectrogram():
    """Fixture to create a sample batch of spectrograms for testing."""
    # Generate a batch of 4 spectrograms, each with size 64x64 and 1 channel
    return tf.random.uniform((4, 64, 64, 1))


@pytest.fixture(autouse=True)
def clear_session_after_test():
    """Clear the session and reset the graph after each test to avoid caching issues."""
    tf.keras.backend.clear_session()


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set a fixed random seed for numpy, TensorFlow, and Python's random module before each test."""
    seed = 42  # You can choose any integer seed value here
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)


# ----------------------------------- gaussian_kernel function----------------------


def test_gaussian_kernel_shape():
    """Test that gaussian_kernel produces the correct output shape."""
    kernel = gaussian_kernel(size=(3, 3), sigma=(1.0, 1.0))
    assert kernel.shape == (
        7,
        7,
    ), "Kernel shape does not match the expected output for size (3,3)."


def test_gaussian_kernel_normalization():
    """Test that the Gaussian kernel is normalized to sum to 1."""
    kernel = gaussian_kernel(size=(3, 3), sigma=(1.0, 1.0))
    kernel_sum = tf.reduce_sum(kernel).numpy()
    assert np.isclose(
        kernel_sum, 1.0, atol=1e-6
    ), f"Kernel is not normalized; sum is {kernel_sum} instead of 1."


def test_gaussian_kernel_symmetry():
    """Test that the Gaussian kernel is symmetric."""
    kernel = gaussian_kernel(size=(3, 3), sigma=(1.0, 1.0))
    # Check symmetry across both axes
    assert np.allclose(
        kernel.numpy(), np.flip(kernel.numpy(), axis=0)
    ), "Kernel is not symmetric along the vertical axis."
    assert np.allclose(
        kernel.numpy(), np.flip(kernel.numpy(), axis=1)
    ), "Kernel is not symmetric along the horizontal axis."


def test_gaussian_kernel_small_sigma():
    """Test that a small sigma results in a kernel with values concentrated at the center."""
    kernel = gaussian_kernel(size=(3, 3), sigma=(0.1, 0.1))
    # Check that the maximum value is at the center and values drop off quickly
    center_value = kernel[3, 3].numpy()
    surrounding_value = kernel[3, 4].numpy()
    assert (
        center_value > surrounding_value
    ), "Kernel values do not drop off with small sigma as expected."


def test_gaussian_kernel_large_sigma():
    """Test that a large sigma results in a kernel with values spread out more evenly."""
    kernel = gaussian_kernel(size=(3, 3), sigma=(5.0, 5.0))
    # Check that the values near the center and edges are more similar than for small sigma
    center_value = kernel[3, 3].numpy()
    surrounding_value = kernel[3, 4].numpy()
    assert np.isclose(
        center_value, surrounding_value, atol=0.1
    ), "Kernel values should be spread more evenly with large sigma."


def test_gaussian_kernel_large_size():
    """Test that large size parameters create larger kernels."""
    kernel = gaussian_kernel(size=(10, 10), sigma=(5.0, 5.0))
    assert kernel.shape == (
        21,
        21,
    ), f"Kernel shape {kernel.shape} does not match expected (21, 21) for size (10,10)."


def test_gaussian_kernel_edge_case_zero_sigma():
    """Test edge case where sigma values are close to zero, expecting a peak in the center."""
    kernel = gaussian_kernel(size=(3, 3), sigma=(1e-6, 1e-6))
    # Center should have most of the value
    center_value = kernel[3, 3].numpy()
    total_sum = tf.reduce_sum(kernel).numpy()
    assert np.isclose(
        center_value, total_sum, atol=1e-6
    ), "With near-zero sigma, almost all values should be concentrated at the center."


def test_gaussian_kernel_edge_case_minimum_size():
    """Test that the function handles a minimum size correctly."""
    kernel = gaussian_kernel(size=(0, 0), sigma=(1.0, 1.0))
    assert kernel.shape == (
        1,
        1,
    ), "Kernel shape for minimum size (0,0) should be (1,1)."

# ----------------------------------- BandMaskLayer Class----------------------

def test_band_mask_layer_in_inference(sample_spectrogram):
    """Test that BandMaskLayer does not modify input when training=False."""
    layer = BandMaskLayer(
        probability=1.0,
        max_band_size=(2, 2),
        max_multiplicity=(1, 1),
        fill_modes=("zero",),
    )

    y = layer(sample_spectrogram, training=False)

    np.testing.assert_allclose(
        y.numpy(),
        sample_spectrogram.numpy(),
    )

def test_band_mask_layer_applies_mask_in_training(sample_spectrogram):
    """Test that BandMaskLayer modifies input when training=True."""
    layer = BandMaskLayer(
        probability=1.0,
        max_band_size=(2, 2),
        max_multiplicity=(1, 1),
        fill_modes=("zero",),
    )

    y = layer(sample_spectrogram, training=True)

    assert not np.allclose(
        y.numpy(),
        sample_spectrogram.numpy(),
    )

def test_band_mask_layer_preserves_shape(sample_spectrogram):
    """Test that BandMaskLayer preserves the input shape."""
    layer = BandMaskLayer()

    y = layer(sample_spectrogram, training=True)

    assert y.shape == sample_spectrogram.shape

def test_band_mask_layer_probability_zero(sample_spectrogram):
    """Test that BandMaskLayer with probability=0 does not modify input."""
    layer = BandMaskLayer(probability=0.0)

    y = layer(sample_spectrogram, training=True)

    np.testing.assert_allclose(
        y.numpy(),
        sample_spectrogram.numpy(),
    )

def test_band_mask_layer_invalid():
    """Test that BandMaskLayer raises ValueError for invalid parameters."""
    with pytest.raises(ValueError):
        BandMaskLayer(probability=1.5)
    with pytest.raises(ValueError):
        BandMaskLayer(fill_modes=("zero", "banana"))

def test_band_mask_layer_in_keras_model(sample_spectrogram):
    """Test that BandMaskLayer works correctly within a Keras model."""
    inputs = tf.keras.Input(shape=sample_spectrogram.shape[1:])
    outputs = BandMaskLayer(probability=0.0)(inputs)
    model = tf.keras.Model(inputs, outputs)

    y = model(sample_spectrogram, training=True)

    np.testing.assert_allclose(
        y.numpy(),
        sample_spectrogram.numpy(),
    )

# ----------------------------------- band_mask_spectrogram function----------------------

def test_shape_preserved(sample_spectrogram):
    """Test that the output shape matches the input shape."""
    y = band_mask_spectrogram(
        sample_spectrogram,
        probability=1.0,
        max_band_size=(3, 3),
        max_multiplicity=(2, 2),
    )

    assert y.shape == sample_spectrogram.shape

def test_probability_zero_no_change(sample_spectrogram):
    """Test that with probability=0, the spectrogram remains unchanged."""
    y = band_mask_spectrogram(
        sample_spectrogram,
        probability=0.0,
        max_band_size=(5, 5),
        max_multiplicity=(3, 3),
    )

    np.testing.assert_allclose(
        y.numpy(),
        sample_spectrogram.numpy(),
    )

def test_zero_multiplicity_no_change(sample_spectrogram):
    """Test that with zero multiplicity, the spectrogram remains unchanged."""
    y = band_mask_spectrogram(
        sample_spectrogram,
        probability=1.0,
        max_band_size=(5, 5),
        max_multiplicity=(0, 0),
    )

    np.testing.assert_allclose(
        y.numpy(),
        sample_spectrogram.numpy(),
    )

def test_masking_changes_values(sample_spectrogram):
    """Test that masking actually changes some values in the spectrogram."""
    y = band_mask_spectrogram(
        sample_spectrogram,
        probability=1.0,
        max_band_size=(3, 3),
        max_multiplicity=(1, 1),
        fill_modes=("zero",),
    )

    x_np = sample_spectrogram.numpy()
    y_np = y.numpy()

    assert not np.allclose(x_np, y_np)

@pytest.mark.parametrize(
    "fill_mode",
    ["zero", "min", "max", "mean"],
)
def test_fill_modes_produce_constant_bands(sample_spectrogram, fill_mode):
    """Test that each fill mode produces bands filled with the expected constant value."""
    y = band_mask_spectrogram(
        sample_spectrogram,
        probability=1.0,
        max_band_size=(2, 2),
        max_multiplicity=(1, 1),
        fill_modes=(fill_mode,),
    )

    y_np = y.numpy()                    # (B, T, F, C)
    x_np = sample_spectrogram.numpy()   # original

    B, _, _, _ = y_np.shape
    found_band = False

    for b in range(B):
        sample = y_np[b]
        original = x_np[b]

        # expected fill value (from ORIGINAL sample)
        if fill_mode == "zero":
            fill_value = 0.0
        elif fill_mode == "min":
            fill_value = original.min()
        elif fill_mode == "max":
            fill_value = original.max()
        else:  # mean
            fill_value = original.mean()

        # fully masked time bands
        time_band = np.any(
            np.all(sample == fill_value, axis=(1, 2))
        )

        # fully masked frequency bands
        freq_band = np.any(
            np.all(sample == fill_value, axis=(0, 2))
        )

        if time_band or freq_band:
            found_band = True
            break

    assert found_band, f"Expected a constant band filled with {fill_mode}"

def test_partial_batch_masking(sample_spectrogram):
    """Test that with probability between 0 and 1, some samples are masked while others remain unchanged."""
    y = band_mask_spectrogram(
        sample_spectrogram,
        probability=0.5,
        max_band_size=(3, 3),
        max_multiplicity=(1, 1),
        fill_modes=("zero",),
    )

    x_np = sample_spectrogram.numpy()
    y_np = y.numpy()

    diffs_per_sample = [
        not np.allclose(x_np[i], y_np[i])
        for i in range(x_np.shape[0])
    ]

    # At least one sample changed, at least one unchanged
    assert any(diffs_per_sample)
    assert not all(diffs_per_sample)

def test_invalid_fill_mode_raises(sample_spectrogram):
    """Test that an invalid fill mode raises a ValueError."""
    with pytest.raises(ValueError):
        band_mask_spectrogram(
            sample_spectrogram,
            probability=1.0,
            fill_modes=("zero", "banana"),
        )

def test_empty_batch():
    """Test that an empty batch input returns an empty batch output."""
    x = tf.zeros((0, 10, 8, 1), dtype=tf.float32)

    y = band_mask_spectrogram(
        x,
        probability=1.0,
        max_band_size=(3, 3),
        max_multiplicity=(1, 1),
    )

    assert y.shape == x.shape

# ----------------------------------- blur function----------------------


def test_blur_shape(sample_spectrogram):
    """Test that the blurred output has the same shape as the input."""
    blurred_spectrogram = blur(sample_spectrogram, probability=0.5, max_blur=0.1)
    assert (
        blurred_spectrogram.shape == sample_spectrogram.shape
    ), "Output shape does not match input shape."


def test_blur_probability_zero(sample_spectrogram):
    """Test that no blurring is applied when probability is set to 0."""
    blurred_spectrogram = blur(sample_spectrogram, probability=0, max_blur=0.1)
    tf.debugging.assert_equal(
        blurred_spectrogram,
        sample_spectrogram,
        "Blur applied even though probability was 0.",
    )


def test_blur_probability_one(sample_spectrogram):
    """Test that all samples are blurred when probability is set to 1."""
    blurred_spectrogram = blur(sample_spectrogram, probability=1, max_blur=0.1)
    # Ensure at least some values are different (implying blurring was applied)
    assert tf.reduce_any(
        tf.not_equal(sample_spectrogram, blurred_spectrogram)
    ), "Expected blurring was not applied when probability is 1."


def test_blur_effectiveness(sample_spectrogram):
    """Test that the function applies blurring to some samples with probability between 0 and 1."""
    blurred_spectrogram = blur(sample_spectrogram, probability=0.5, max_blur=0.1)
    # Check if at least some values differ between input and output
    values_changed = tf.reduce_any(
        tf.not_equal(sample_spectrogram, blurred_spectrogram)
    ).numpy()
    assert (
        values_changed
    ), "No blurring was applied to any sample when probability is 0.5."


def test_blur_max_blur_boundaries(sample_spectrogram):
    """Test that max_blur handles boundary values correctly."""
    # Test with max_blur at upper limit
    blurred_high_blur = blur(sample_spectrogram, probability=1, max_blur=1)
    assert (
        blurred_high_blur.shape == sample_spectrogram.shape
    ), "Output shape mismatch at max_blur=1."

    # Test with max_blur at lower limit (close to 0, almost no blur)
    blurred_low_blur = blur(sample_spectrogram, probability=1, max_blur=0.001)
    assert (
        blurred_low_blur.shape == sample_spectrogram.shape
    ), "Output shape mismatch at max_blur=0.001."
    # If no blurring at all, input and output should be nearly identical
    tf.debugging.assert_near(blurred_low_blur, sample_spectrogram, atol=1e-5)


def test_blur_invalid_probability(sample_spectrogram):
    """Test that an invalid probability raises an error."""
    with pytest.raises(ValueError):
        blur(sample_spectrogram, probability=-0.5, max_blur=0.1)
    with pytest.raises(ValueError):
        blur(sample_spectrogram, probability=1.5, max_blur=0.1)


def test_blur_invalid_max_blur(sample_spectrogram):
    """Test that an invalid max_blur raises an error."""
    with pytest.raises(ValueError):
        blur(sample_spectrogram, probability=0.5, max_blur=-0.1)
    with pytest.raises(ValueError):
        blur(sample_spectrogram, probability=0.5, max_blur=1.5)


# ----------------------------------- BlurLayer CLass----------------------


def test_blur_layer_training_mode(sample_spectrogram):
    """Test that blurring is only applied during training mode."""
    layer = BlurLayer(probability=0.5, max_blur=0.1)
    # Apply blurring with training=True
    output_training = layer(sample_spectrogram, training=True)
    # Apply blurring with training=False (should return input unchanged)
    output_inference = layer(sample_spectrogram, training=False)

    # Check if the output is the same as the input when training is False
    tf.debugging.assert_equal(
        output_inference,
        sample_spectrogram,
        "Blur should not be applied during inference.",
    )

    # Check if any values are different between input and output in training mode
    values_changed = tf.reduce_any(
        tf.not_equal(sample_spectrogram, output_training)
    ).numpy()
    assert values_changed, "Blurring was not applied during training mode."


def test_blur_layer_invalid_probability():
    """Test that an invalid probability raises an error."""
    with pytest.raises(ValueError):
        BlurLayer(probability=-0.5, max_blur=0.1)
    with pytest.raises(ValueError):
        BlurLayer(probability=1.5, max_blur=0.1)


def test_blur_layer_invalid_max_blur():
    """Test that an invalid max_blur raises an error."""
    with pytest.raises(ValueError):
        BlurLayer(probability=0.5, max_blur=-0.1)
    with pytest.raises(ValueError):
        BlurLayer(probability=0.5, max_blur=1.5)


def test_blur_layer_function_equivalence(sample_spectrogram):
    """Test that BlurLayer and blur function produce identical results given the same input and RNG seed."""

    # Call the blur function directly
    blurred_direct = blur(sample_spectrogram, probability=0.5, max_blur=0.1)

    # Reset RNG state to ensure the layer call produces identical results
    np.random.seed(42)
    tf.random.set_seed(42)

    # Call BlurLayer
    layer = BlurLayer(probability=0.5, max_blur=0.1)
    blurred_layer = layer(sample_spectrogram, training=True)

    # Check that both outputs are identical
    tf.debugging.assert_near(
        blurred_direct,
        blurred_layer,
        atol=1e-6,
        message="BlurLayer and blur function outputs differ.",
    )


# ----------------------------------- pitch_shift function----------------------


def test_pitch_shift_shape(sample_spectrogram):
    """Test that pitch_shift maintains input shape after shifting."""
    shifted_spectrogram = pitch_shift(
        sample_spectrogram, probability=0.5, max_shift=0.1
    )
    assert (
        shifted_spectrogram.shape == sample_spectrogram.shape
    ), "Output shape does not match input shape."


def test_pitch_shift_probability_zero(sample_spectrogram):
    """Test that no pitch shifting is applied when probability is set to 0."""
    shifted_spectrogram = pitch_shift(sample_spectrogram, probability=0, max_shift=0.1)
    tf.debugging.assert_equal(
        shifted_spectrogram,
        sample_spectrogram,
        "Pitch shift applied even though probability was 0.",
    )


def test_pitch_shift_probability_one(sample_spectrogram):
    """Test that all samples are pitch-shifted when probability is set to 1."""
    shifted_spectrogram = pitch_shift(sample_spectrogram, probability=1, max_shift=0.1)
    # Ensure at least some values are different (implying pitch shift was applied)
    assert tf.reduce_any(
        tf.not_equal(sample_spectrogram, shifted_spectrogram)
    ).numpy(), "Expected pitch shifting was not applied when probability is 1."


# def test_pitch_shift_max_shift_boundaries(sample_spectrogram):
#     """Test that max_shift handles boundary values correctly."""
#     # Test with max_shift at upper limit
#     shifted_high_shift = pitch_shift(sample_spectrogram, probability=1, max_shift=1)
#     assert shifted_high_shift.shape == sample_spectrogram.shape, "Output shape mismatch at max_shift=1."
#     max_diff = tf.reduce_max(tf.abs(sample_spectrogram - shifted_high_shift)).numpy()

#     # Test with max_shift at lower limit (almost no pitch shift)
#     shifted_low_shift = pitch_shift(sample_spectrogram, probability=1, max_shift=0.0001)
#     max_diff = tf.reduce_max(tf.abs(sample_spectrogram - shifted_low_shift)).numpy()
#     assert max_diff < 1e-5, f"Max difference too high with low max_shift: {max_diff}"


def test_pitch_shift_invalid_probability(sample_spectrogram):
    """Test that an invalid probability raises an error."""
    with pytest.raises(ValueError):
        pitch_shift(sample_spectrogram, probability=-0.5, max_shift=0.1)
    with pytest.raises(ValueError):
        pitch_shift(sample_spectrogram, probability=1.5, max_shift=0.1)


def test_pitch_shift_invalid_max_shift(sample_spectrogram):
    """Test that an invalid max_shift raises an error."""
    with pytest.raises(ValueError):
        pitch_shift(sample_spectrogram, probability=0.5, max_shift=-0.1)
    with pytest.raises(ValueError):
        pitch_shift(sample_spectrogram, probability=0.5, max_shift=1.5)


def test_pitch_shift_single_row_shift():
    """Test pitch shifting on simple spectrograms with only a single row of ones."""

    # Create two simple spectrograms (batch size of 2) with zeros except for a single row with ones
    spectrogram = np.zeros((2, 64, 64, 1), dtype=np.float32)
    spectrogram[0, :, 30, 0] = (
        1  # Set row 30 of first spectrogram to ones across all time bins
    )
    spectrogram[1, :, 30, 0] = (
        1  # Set row 30 of second spectrogram to ones across all time bins
    )
    spectrogram = tf.convert_to_tensor(spectrogram)

    # Apply pitch shift with high probability and maximum shift
    shifted_spectrogram = pitch_shift(spectrogram, probability=1, max_shift=0.5)

    # Iterate through each spectrogram to validate results
    for i in range(2):
        # Sum across time dimension to check that only two frequency bins have non-zero values
        freq_bin_sums = tf.reduce_sum(shifted_spectrogram[i, :, :, 0], axis=0)

        # Get indices of non-zero frequency bins
        non_zero_freq_bins = tf.where(freq_bin_sums > 0)

        # Check that only two frequency bins have non-zero values
        assert (
            len(non_zero_freq_bins) == 2
        ), f"Expected exactly 2 frequency bins with non-zero values, found {len(non_zero_freq_bins)}."

        # Check that all time bins in each non-zero frequency bin have the same value
        for bin_index in non_zero_freq_bins:
            freq_bin_values = shifted_spectrogram[i, :, bin_index[0], 0]
            assert tf.reduce_all(
                freq_bin_values == freq_bin_values[0]
            ), f"Expected all time bins in frequency bin {bin_index[0]} to have the same value, but found {freq_bin_values}."


# ----------------------------------- PitchShiftLayer Class----------------------


def test_pitch_shift_layer_training_mode(sample_spectrogram):
    """Test that pitch shifting is only applied during training mode."""
    layer = PitchShiftLayer(probability=1, max_shift=0.2)

    # Apply pitch shift with training=True
    output_training = layer(sample_spectrogram, training=True)
    # Apply pitch shift with training=False (should return input unchanged)
    output_inference = layer(sample_spectrogram, training=False)

    # Validate that output matches input in inference mode
    tf.debugging.assert_equal(
        output_inference,
        sample_spectrogram,
        "Pitch shift should not be applied during inference.",
    )

    # Check if any values are different between input and output in training mode
    values_changed = tf.reduce_any(
        tf.not_equal(sample_spectrogram, output_training)
    ).numpy()
    assert (
        values_changed
    ), "Expected pitch shifting was not applied during training mode."


def test_pitch_shift_layer_probability_zero(sample_spectrogram):
    """Test that no pitch shifting is applied when probability is set to 0, even during training."""
    layer = PitchShiftLayer(probability=0, max_shift=0.2)
    output = layer(sample_spectrogram, training=True)
    tf.debugging.assert_equal(
        output, sample_spectrogram, "Pitch shift applied even though probability was 0."
    )


def test_pitch_shift_layer_probability_one(sample_spectrogram):
    """Test that all samples are pitch-shifted when probability is set to 1."""
    layer = PitchShiftLayer(probability=1, max_shift=0.5)
    output = layer(sample_spectrogram, training=True)

    # max_diff = tf.reduce_max(tf.abs(sample_spectrogram - output))
    # print("Maximum difference:", max_diff.numpy())

    # Ensure at least some values are different, indicating pitch shifting was applied
    assert tf.reduce_any(
        tf.not_equal(sample_spectrogram, output)
    ).numpy(), "Expected pitch shifting was not applied when probability is 1."


def test_pitch_shift_invalid_probability():
    """Test that an invalid probability raises an error."""
    with pytest.raises(ValueError):
        PitchShiftLayer(probability=-0.5, max_shift=0.1)
    with pytest.raises(ValueError):
        PitchShiftLayer(probability=1.5, max_shift=0.1)


def test_pitch_shift_invalid_max_shift():
    """Test that an invalid max_blur raises an error."""
    with pytest.raises(ValueError):
        PitchShiftLayer(probability=0.5, max_shift=-0.1)
    with pytest.raises(ValueError):
        PitchShiftLayer(probability=0.5, max_shift=1.5)


def test_pitch_shift_function_vs_layer(sample_spectrogram):
    """Test that PitchShiftLayer produces the same results as the pitch_shift function."""
    # Define test parameters
    probability = 1  # Ensure all samples are shifted for a valid comparison
    max_shift = 0.2

    output_function = pitch_shift(
        sample_spectrogram, probability=probability, max_shift=max_shift
    )

    # Set the same random seeds and apply PitchShiftLayer with identical parameters
    np.random.seed(42)
    tf.random.set_seed(42)
    layer = PitchShiftLayer(probability=probability, max_shift=max_shift)
    output_layer = layer(sample_spectrogram, training=True)

    # Check if the outputs are identical within a tolerance
    tf.debugging.assert_equal(
        output_function,
        output_layer,
        message="Mismatch between pitch_shift function and PitchShiftLayer outputs.",
    )


# ----------------------------------- noise function----------------------


# Example noise generator function for testing
def example_noise_generator(n_signals, n_samples):
    return tf.random.normal(shape=(n_signals, n_samples))


# Fixtures for sample inputs
@pytest.fixture
def sample_waveform():
    # Generate a simple waveform with shape (batch_size, num_samples)
    return tf.random.uniform((4, 1024), dtype=tf.float32)


@pytest.fixture
def sample_std():
    # Standard deviations with shape matching batch size
    return tf.constant([0.5, 1.0, 1.5, 2.0], dtype=tf.float32)


def test_noise_shape(sample_waveform):
    """Test that the noise output has the same shape as the input."""
    noise_waveform = noise(
        sample_waveform,
        noise_generator=example_noise_generator,
        probability=0.5,
        max_amplitude=0.1,
    )
    assert (
        noise_waveform.shape == sample_waveform.shape
    ), "Output shape does not match input shape."


def test_noise_zero_probability_raises_error(sample_waveform):
    """Test that probability=0 raises a ValueError."""
    with pytest.raises(ValueError, match="must be within \\(0, 1\\]"):
        noise(
            waveform=sample_waveform,
            noise_generator=example_noise_generator,
            probability=0,
            max_amplitude=0.1,
        )


def test_noise_all_samples_modified_with_probability_one(sample_waveform):
    """Test that probability=1 modifies all samples in the waveform."""
    output = noise(
        waveform=sample_waveform,
        noise_generator=example_noise_generator,
        probability=1,
        max_amplitude=0.1,
    )

    # Check if any values differ, indicating noise has been added
    values_changed = tf.reduce_any(tf.not_equal(sample_waveform, output)).numpy()
    assert values_changed, "Expected all samples to be modified when probability=1."


def test_noise_with_max_amplitude(sample_waveform):
    """Test that max_amplitude correctly scales the noise added."""
    max_amplitude = 0.2
    output = noise(
        waveform=sample_waveform,
        noise_generator=example_noise_generator,
        probability=1,
        max_amplitude=max_amplitude,
    )
    # Check that the difference between input and output does not exceed max_amplitude
    max_diff = tf.reduce_max(tf.abs(sample_waveform - output)).numpy()
    assert (
        max_diff <= max_amplitude
    ), f"Max difference {max_diff} exceeds max_amplitude {max_amplitude}"


def test_noise_with_standard_deviation(sample_waveform, sample_std):
    """Test that noise scales with the provided standard deviations (std)."""
    output = noise(
        waveform=sample_waveform,
        noise_generator=example_noise_generator,
        probability=1,
        max_amplitude=0.1,
        std=sample_std,
    )
    # Ensure that output is not identical to input, indicating noise addition
    values_changed = tf.reduce_any(tf.not_equal(sample_waveform, output)).numpy()
    assert values_changed, "Expected noise to be added with std provided."


def test_invalid_probability_value(sample_waveform):
    """Test that an invalid probability value raises an error."""
    with pytest.raises(ValueError, match="must be within \\(0, 1\\]"):
        noise(
            waveform=sample_waveform,
            noise_generator=example_noise_generator,
            probability=1.5,  # Invalid probability
            max_amplitude=0.1,
        )


def test_single_value_noise_added_correctly(sample_waveform):
    """Test that noise with a single non-zero value is added correctly to the waveform."""

    def single_value_noise_generator(n_signals, n_samples):
        noise = np.zeros((n_signals, n_samples), dtype=np.float32)
        noise[:, 2] = 1.0  # Set a specific position to be non-zero
        return tf.convert_to_tensor(noise)

    # Use probability=1 to ensure all samples are modified
    output = noise(
        waveform=sample_waveform,
        noise_generator=single_value_noise_generator,
        probability=1,
        max_amplitude=0.1,
    )

    # Calculate the added noise
    added_noise = output - sample_waveform

    # Check that the 10th position in each signal has the expected non-zero value
    assert tf.reduce_all(
        tf.not_equal(added_noise[:, 2], 0)
    ), "Expected a non-zero value at position 10 in each sample."

    # Check that all other positions are zero
    zero_positions = tf.concat([tf.range(2), tf.range(3, added_noise.shape[1])], axis=0)
    assert tf.reduce_all(
        tf.equal(tf.gather(added_noise, zero_positions, axis=1), 0)
    ), "All other positions should be zero."


# ----------------------------------- NoiseLayer Class----------------------

# ----------------------------------- BaseNoiseLayer Class----------------------


def test_noise_layer_no_modification_during_inference(sample_waveform):
    """Test that NoiseLayer passes input unchanged when training=False."""

    def generate_noise(self, inputs):
        return inputs

    layer = NoiseLayer(generate_noise, probability=0.5, max_amplitude=0.1)

    # Call layer with training=False and verify it returns input unchanged
    output = layer(sample_waveform, training=False)
    tf.debugging.assert_equal(
        output,
        sample_waveform,
        "Expected input to be passed unchanged during inference.",
    )


def test_noise_layer_invalid_probability():
    """Test that BaseNoiseLayer raises ValueError for invalid probability values."""

    # Probability should be within (0, 1]
    with pytest.raises(ValueError, match="must be within \\(0, 1\\]"):
        NoiseLayer(lambda inputs: inputs, probability=0, max_amplitude=0.1)

    with pytest.raises(ValueError, match="must be within \\(0, 1\\]"):
        NoiseLayer(lambda inputs: inputs, probability=1.5, max_amplitude=0.1)


def test_noise_layer_invalid_max_amplitude():
    """Test that NoiseLayer raises ValueError for invalid max_amplitude values."""

    # max_amplitude should be non-negative
    with pytest.raises(ValueError, match="must be non-negative"):
        NoiseLayer(lambda inputs: inputs, probability=0.5, max_amplitude=-0.1)


def test_noise_layer_matches_noise_function(sample_waveform, sample_std):
    """Test that NoiseLayer output matches the standalone noise function output."""

    # Set up parameters for both the layer and the noise function
    probability = 0.5
    max_amplitude = 0.1

    # Create the NoiseLayer with the custom noise generator
    layer = NoiseLayer(
        noise_generator=example_noise_generator,
        probability=probability,
        max_amplitude=max_amplitude,
        std=sample_std,
    )

    # Set a fixed random seed to ensure reproducibility
    tf.random.set_seed(42)
    np.random.seed(42)

    # Apply the NoiseLayer with training=True
    layer_output = layer(sample_waveform, training=True)

    # Reset the seed and apply the noise function directly for consistency
    tf.random.set_seed(42)
    np.random.seed(42)

    function_output = noise(
        waveform=sample_waveform,
        noise_generator=example_noise_generator,
        probability=probability,
        max_amplitude=max_amplitude,
        std=sample_std,
    )

    # Verify that the output of the NoiseLayer matches the output of the noise function
    tf.debugging.assert_equal(
        layer_output,
        function_output,
        message="NoiseLayer output does not match the standalone noise function output.",
    )


# ----------------------------------- white noise----------------------


def test_white_noise_increases_std(sample_waveform):
    """Test that the white_noise function increases the standard deviation of the waveform."""

    # Parameters for white_noise
    probability = 1  # Apply noise to all samples
    max_amplitude = 0.1

    # Calculate the standard deviation of the original waveform
    initial_std = tf.math.reduce_std(sample_waveform)

    # Apply white_noise function
    output = noise(
        waveform=sample_waveform,
        noise_generator=white_noise_generator(),
        probability=probability,
        max_amplitude=max_amplitude,
    )

    # Calculate the standard deviation of the waveform after noise is added
    output_std = tf.math.reduce_std(output)

    # Check if the output standard deviation is greater than the initial standard deviation
    assert (
        output_std > initial_std
    ), f"Expected output std {output_std.numpy()} to be greater than initial std {initial_std.numpy()}."


def test_white_noise_layer_matches_white_noise_function(sample_waveform, sample_std):
    """Test that WhiteNoiseLayer output matches the standalone white_noise function output."""

    # Set parameters for both the WhiteNoiseLayer and the white_noise function
    probability = 0.5
    max_amplitude = 0.1

    # Create the WhiteNoiseLayer
    layer = NoiseLayer(
        probability=probability,
        noise_generator=white_noise_generator(),
        max_amplitude=max_amplitude,
        std=sample_std,
    )

    # Set a fixed random seed for reproducibility
    tf.random.set_seed(42)
    np.random.seed(42)

    # Apply the WhiteNoiseLayer with training=True
    layer_output = layer(sample_waveform, training=True)

    # Reset the seed and apply the white_noise function directly
    tf.random.set_seed(42)
    np.random.seed(42)
    function_output = noise(
        waveform=sample_waveform,
        noise_generator=white_noise_generator(),
        probability=probability,
        max_amplitude=max_amplitude,
        std=sample_std,
    )

    # Verify that the output of the WhiteNoiseLayer matches the output of the white_noise function
    tf.debugging.assert_equal(
        layer_output,
        function_output,
        message="WhiteNoiseLayer output does not match the standalone white_noise function output.",
    )


# ----------------------------------- tonal noise----------------------


def test_tonal_noise_energy_in_few_bins(sample_waveform):
    """Test that tonal_noise confines energy to a few frequency bins."""

    # Parameters for tonal_noise
    probability = 1  # Apply noise to all samples
    max_amplitude = 0.1
    max_multiplicity = 3  # Limit number of tonal components to a few tones

    # Apply tonal_noise function
    output = noise(
        waveform=sample_waveform,
        noise_generator=tonal_noise_generator(max_multiplicity),
        probability=probability,
        max_amplitude=max_amplitude,
    )

    # Compute the Fourier transform to observe frequency components
    fft_output = tf.signal.fft(tf.cast(output, tf.complex64))

    # Calculate the magnitude of the frequency bins
    fft_magnitude = tf.abs(fft_output)

    # Sum the magnitudes along the batch and time axes to get a total energy profile
    total_energy = tf.reduce_sum(fft_magnitude, axis=0)

    # Identify the number of bins with significant energy (e.g., more than 5% of max energy)
    significant_bins = tf.where(total_energy > 0.05 * tf.reduce_max(total_energy))

    # Assert that the number of significant frequency bins is small
    assert (
        len(significant_bins) <= max_multiplicity * 2
    ), f"Expected energy to be confined to a few bins, but found significant energy in {len(significant_bins)} bins."


def test_tonal_noise_layer_matches_tonal_noise_function(sample_waveform, sample_std):
    """Test that TonalNoiseLayer output matches the standalone tonal_noise function output."""

    # Set parameters for both the TonalNoiseLayer and the tonal_noise function
    probability = 0.5
    max_amplitude = 0.1

    # Create the TonalNoiseLayer
    layer = NoiseLayer(
        probability=probability,
        noise_generator=tonal_noise_generator(),
        max_amplitude=max_amplitude,
        std=sample_std,
    )

    # Set a fixed random seed for reproducibility
    tf.random.set_seed(42)
    np.random.seed(42)

    # Apply the TonalNoiseLayer with training=True
    layer_output = layer(sample_waveform, training=True)

    # Reset the seed and apply the tonal_noise function directly
    tf.random.set_seed(42)
    np.random.seed(42)
    function_output = noise(
        waveform=sample_waveform,
        noise_generator=tonal_noise_generator(),
        probability=probability,
        max_amplitude=max_amplitude,
        std=sample_std,
    )

    # Verify that the output of the TonalNoiseLayer matches the output of the tonal_noise function
    tf.debugging.assert_equal(
        layer_output,
        function_output,
        message="TonalNoiseLayer output does not match the standalone tonal_noise function output.",
    )


def test_mixup():
    """Check that mixup works as expected."""
    # create two simple waveforms, one with pure zeros (0s) and one with pure ones (1s)
    x = np.zeros((2, 10))
    x[1, :] = 1
    x = tf.convert_to_tensor(x, np.float32)

    # create labels
    labels = np.array([0, 1], dtype=int)

    # weights
    weights = tf.convert_to_tensor([1, 1], np.float32)

    # args for mixup operation
    args = dict(
        label_filter=lambda l1, l2: True,
        label_transform=lambda l1, l2, c: np.where(l1 + l2 > 0, 1, 0),
        alpha=2,
        beta=2,
        probability=1,
        weight=weights,
        replace=True,
    )

    # apply mixup
    y, new_labels = nna.mixup(x, labels, **args)

    # check return type and shape
    assert isinstance(y, tf.Tensor)
    assert y.shape == x.shape

    # check that the second sample was moved to the first position, unchanged
    # assert np.all(y[0] == x[1])

    # and the mixup sample was inserted in the second position
    v0 = y[1, 0]
    assert np.all(np.isclose(y[1], v0, rtol=1e-3))
    assert v0 >= 0.2 and v0 <= 0.8

    # check that both samples now have label 1
    assert np.all(new_labels == 1)
