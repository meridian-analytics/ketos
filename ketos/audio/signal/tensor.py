"""Ketos transformations implemented with Tensorflow.

All the transformations in this module can be run on CPU or GPU and return Tensorflow Tensors.

.. tip::

    You can suppress Tensorflow warnings with,

    .. code-block:: python

        import logging
        import tensorflow as tf
        tf.get_logger().setLevel(logging.ERROR)
"""

import numpy as np
import tensorflow as tf
# import tensorflow_io as tfio
from ketos.audio.signal._helpers import _get_attr_value
import soxr

def ensure_tensor(x: np.ndarray | list | tf.Tensor) -> tf.Tensor:
    """Ensure input is a Tensorflow tensor.

    :param x: The input data
    :returns: The same data, recast as a Tensorflow tensor
    """
    if not tf.is_tensor(x):
        x = tf.convert_to_tensor(x, dtype=tf.float32)

    return x


def resample(
    x: tf.Tensor | np.ndarray,
    new_samplerate: int,
    samplerate: int = None,
    attrs: dict = None,
) -> tf.Tensor:
    """Change the sampling rate of some acoustic data.

    The sampling rate of the input data must be specified with the `samplerate` argument
    or included in the `attrs` dictionary with the key `samplerate`. In the latter case,
    the value stored in the dictionary is updated, so that upon calling the function it equals
    the new sampling rate.

    :param x: The acoustic data.
    :param new_samplerate: The new, desired sampling rate in samples/s.
    :param samplerate: The original sampling rate in samples/s. Can also be specified via :arg:`attrs`.
    :param attrs: Attributes dictionary.
    :returns: The re-sampled acoustic data.

    Examples:
        >>> from ketos.audio.signal.tensor import resample
        >>>
        >>> # Create a dummy array of 1s sampled at 1,000 Hz
        >>> sr = 1000
        >>> x = tf.ones(sr)
        >>>
        >>> # Downsample to 100 Hz
        >>> y = resample(x, 100, sr)
        >>> print(y.shape)
        (100,)
        >>>
        >>> # Repeat, but using the `attrs` argument to specify the original sampling rate
        >>> attrs = {"samplerate": sr}
        >>> y = resample(x, 100, attrs=attrs)
        >>> print(y.shape)
        (100,)
        >>>
        >>> # Note that the value stored in `attrs` has been updated,
        >>> print(attrs)
        {'samplerate': 100}
    """
    samplerate = _get_attr_value("samplerate", samplerate, attrs)

    x = ensure_tensor(x)
    # x = tfio.audio.resample(x, samplerate, new_samplerate)
    x = soxr.resample(x, samplerate, new_samplerate)

    if attrs is not None:
        attrs["samplerate"] = new_samplerate

    return x


def to_decibel(x: tf.Tensor | np.ndarray, attrs: dict = None) -> tf.Tensor:
    """Convert input from linear to decibel scale using the formula 20 * log10(x).

    :param x: A single spectrogram of shape `(num_time_bins, num_freq_bins, ...)`
        or a batch of spectrograms of shape `(batch_size, num_time_bins, num_freq_bins, ...)`
    :param attrs: Attributes dictionary (not used).
    :returns: Decibel-scale spectrogram(s), with same shape as input
    """
    x = ensure_tensor(x)
    x = tf.where(tf.equal(x, 0), tf.ones_like(x) * np.finfo(np.float32).eps, x)
    x = 20 * tf.experimental.numpy.log10(x)
    return x


def subtract_mean(x: tf.Tensor | np.ndarray, attrs: dict = None) -> tf.Tensor:
    """Subtracts the mean value of each tensor in a batch.

    :param x: Batch of tensors, expected to have shape `(batch_size, ...)`.
    :param attrs: Attributes dictionary (not used).
    :returns: Tensors with mean values subtracted, has same shape as input.
    """
    x = ensure_tensor(x)
    axis = tuple(range(1, len(x.shape)))
    mean = tf.math.reduce_mean(x, axis=axis, keepdims=True)
    return x - mean


def normalize(x: tf.Tensor | np.ndarray, attrs: dict = None) -> tf.Tensor:
    """Normalizes a batch of tensors to zero mean and unit standard deviation.

    :param x: Batch of tensors, expected to have shape `(batch_size, ...)`.
    :param attrs: Attributes dictionary (not used).
    :returns: Normalized tensors, with same shape as input.
    """
    x = ensure_tensor(x)

    # Calculate mean and std along all dimensions except the batch dimension
    axis = tuple(range(1, len(x.shape)))
    mean = tf.math.reduce_mean(x, axis=axis, keepdims=True)
    std = tf.math.reduce_std(x, axis=axis, keepdims=True)

    # Ensure std is not zero by setting a minimum value
    std = tf.math.maximum(std, np.finfo(np.float32).eps)

    # Normalize
    norm_x = (x - mean) / std
    return norm_x


def resize(
    x: tf.Tensor | np.ndarray, new_shape: tuple, antialias: bool = True, **kwargs
) -> tf.Tensor:
    """Resize a batch of tensors to a specified shape.

    Merely a wrapper function for `Tensorflow's resize function <https://www.tensorflow.org/api_docs/python/tf/image/resize>`_.

    :param x: Batch of tensors, expected to have shape `(batch_size, ...)`.
    :param new_shape: The desired shape.
    :param antialias: Whether to apply anti-aliasing.
    :returns: Resized tensors, with same shape as input.
    """
    x = ensure_tensor(x)
    return tf.image.resize(x, size=new_shape, antialias=antialias, **kwargs)


def magnitude_spectrogram(
    x: tf.Tensor | np.ndarray,
    window_size: float,
    step_size: float = None,
    fft_length: int = None,
    window: str = "hamming",
    pad_end: bool = False,
    samplerate: int = None,
    attrs: dict = None,
    add_color_axis: bool = True,
) -> tf.Tensor:
    """Computes magnitude spectrogram using `Tensorflow's tf.signal.stft function <https://www.tensorflow.org/api_docs/python/tf/signal/stft>`_.

    Applies a window function (e.g., hamming) to each frame and does *not* pad the input by default.

    :param x: Batch of waveforms, must have shape `(batch_size, num_samples)`.
    :param window_size: Window size for short-time Fourier transform in seconds.
    :param step_size: Step size for short-time Fourier transform in seconds. If not specified, will be set to 50% of the window size.
    :param fft_length: The size of the FFT to apply in number of samples. If not provided, uses the window size.
    :param window: Window function. Options are: `hamming`, `hann`.
    :param pad_end: Whether to pad the end of signals with zeros when the provided frame length and step produces a frame that lies partially past its end.
    :param samplerate: Waveform sampling rate in Hz.
    :param attrs: The following spectrogram attributes will be saved to the dictionary,

                  - time_res (float): Time resolution in seconds.
                  - freq_min (float): Lower limit of frequency axis in Hz.
                  - freq_max (float): Upper limit of frequency axis in Hz.
                  - freq_axis (int): The frequency axis of the output tensor.

                  Can also be used to specify the sampling rate of the input signal.
    :param add_color_axis: Add a `color` axis to the output tensor.
    :returns: Batch of spectrograms, has shape `(batch_size, num_time_bins, num_freq_bins, 1)`.
    """
    samplerate = _get_attr_value("samplerate", samplerate, attrs)

    # ensure input is tf.Tensor
    x = ensure_tensor(x)

    # if step size was not specified, set it to 50% of the window size
    if step_size is None:
        step_size = 0.5 * window_size

    # select window function
    valid_windows = ["hamming", "hann"]
    if window == "hamming":
        window_fn = tf.signal.hamming_window
    elif window == "hann":
        window_fn = tf.signal.hann_window
    else:
        msg = f"Invalid window `{window}`. Valid options are: {valid_windows}"
        raise ValueError(msg)

    # convert from seconds to no. samples
    frame_length = int(window_size * samplerate)
    frame_step = int(step_size * samplerate)

    if fft_length is None:
        fft_length = frame_length

    # compute stft
    x = tf.signal.stft(
        x,
        frame_length=frame_length,
        frame_step=frame_step,
        fft_length=fft_length,
        window_fn=window_fn,
        pad_end=pad_end,
    )

    # add "color" dimension
    if add_color_axis:
        x = x[..., tf.newaxis]

    # take norm
    x = tf.abs(x)

    # store spectrogram attributes
    if attrs is not None:
        attrs["time_res"] = frame_step / samplerate
        attrs["freq_min"] = 0
        attrs["freq_max"] = samplerate / 2.0
        attrs["freq_axis"] = len(x.shape) - 2 if add_color_axis else len(x.shape) - 1
        attrs["pad_end"] = pad_end

    return x


def crop(
    x: tf.Tensor | np.ndarray,
    freq_min: float = None,
    freq_max: float = None,
    freq_axis: int = -1,
    new_freq_min: float = None,
    new_freq_max: float = None,
    attrs: dict = None,
) -> tf.Tensor:
    """Remove frequency bins below and above given cut-off values.

    .. note::

        The spectrogram frequency axis must be linear with fixed bin size.

    :param x: A single spectrogram of shape `(num_time_bins, num_freq_bins, ...)`
        or a batch of spectrograms of shape `(batch_size, num_time_bins, num_freq_bins, ...)`
    :param freq_min: Lower frequency limit of the input spectrogram in Hz. Can also be
        passed using the `attrs` argument.
    :param freq_max: Upper frequency limit of the input spectrogram in Hz. Can also be
        passed using the `attrs` argument.
    :param freq_axis: The frequency axis. If not provided, the last axis is used. Can also be
        passed using the `attrs` argument.
    :param new_freq_min: Lower frequency limit of the output spectrogram, in Hz.
    :param new_freq_max: Upper frequency limit of the output spectrogram, in Hz.
    :param attrs: Can be used to pass the lower and upper frequency limits of the input spectrograms
        and the frequency axis using the keys `freq_min`, and `freq_max`, and `freq_axis`.
        If the lower and/or upper frequency limits change as a result of the cropping operation,
        the values in the `attrs` dictionary are updated.
    :returns: Cropped spectrogram(s).
    """
    freq_min = _get_attr_value("freq_min", freq_min, attrs)
    freq_max = _get_attr_value("freq_res", freq_max, attrs)
    freq_axis = _get_attr_value("freq_axis", freq_axis, attrs)

    # number of bins and bin size
    n_bins = x.shape[freq_axis]
    bin_size = (freq_max - freq_min) / n_bins

    # ensure input is tf.Tensor
    x = ensure_tensor(x)

    def bin_fcn(freq: float, closed_right: bool = False) -> int:
        """Convert frequency to bin number.
        :param freq: Frequency in Hz.
        :param closed_right: If False, bin is closed on the left and open on the right.
            If True, bin is open on the left and closed on the right.
        :returns: Bin number.
        """
        b = (freq - freq_min) / bin_size
        if closed_right and b % 1 == 0:
            b -= 1

        return min(n_bins - 1, max(0, int(b)))

    # convert frequencies to bin numbers
    if new_freq_min is None:
        a = 0
    else:
        a = bin_fcn(new_freq_min)

    if new_freq_max is None:
        b = n_bins - 1
    else:
        b = bin_fcn(new_freq_max, closed_right=True)

    # apply cut
    x = tf.experimental.numpy.swapaxes(x, freq_axis, -1)
    x = x[..., a : b + 1]
    x = tf.experimental.numpy.swapaxes(x, freq_axis, -1)

    # update lower and upper limits
    if attrs is not None:
        attrs["freq_min"] = freq_min + a * bin_size
        attrs["freq_max"] = freq_min + (b + 1) * bin_size

    return x


def subtract_first_svd_mode(x: tf.Tensor | np.ndarray) -> tf.Tensor:
    """Removes noise from a batch of magnitude spectrograms by subtracting
    the first mode of the singular value decomposition (SVD).

    :param x: A batch of spectrograms of shape `(batch_size, num_time_bins, num_freq_bins, 1)`
    :returns: Spectrograms with the first SVD mode removed.
    """
    # ensure input is tf.Tensor
    x = ensure_tensor(x)

    # check input tensor shape
    assert_msg = f"Expected tensor with shape (batch_size, ?, ?, 1) but input has shape {x.shape} "
    assert len(x.shape) == 4 and x.shape[3] == 1, assert_msg

    # drop last dimension
    x0 = x[:, :, :, 0]

    # perform singular value decomposition
    # s is a tensor of singular values.
    # u is a tensor of left singular vectors.
    # v is a tensor of right singular vectors.
    s, u, v = tf.linalg.svd(x0)

    # Extract the 1st mode contribution
    s0 = tf.reshape(s[:, 0], [s.shape[0], 1, 1])  # first_singular_value
    u0 = u[:, :, 0]  # first_left_vector
    v0 = v[:, :, 0]  # first_right_vector
    u0 = tf.expand_dims(u0, axis=-1)
    v0 = tf.expand_dims(v0, axis=-2)

    # Compute the first mode contribution
    first_mode = s0 * tf.matmul(u0, v0)

    # Subtract the first mode from the original spectrograms
    spectrograms_denoised = x0 - first_mode

    # Reintroduce the last singleton dimension
    return tf.expand_dims(spectrograms_denoised, axis=-1)
