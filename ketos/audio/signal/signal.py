"""
*Ketos transformations* are audio signal processing functions that
obey the following rules,

    1. They take either a waveform or a spectrogram as their first
    positional argument, plus any number of positional and
    keyword arguments, and return a waveform or a spectrogram.

    2. The arguments must all be of a JSON-serializable type.

    3. They all accept the keyword argument `attrs`, a dict used for
    storing waveform and spectrogram properties such as sampling rate
    and frequency resolution. The transformations can read values from
    this dict and - importantly - update them.

The following name convention is used for waveform and spectrogram properties:

    * samplerate (int): waveform sampling rate in Hz
    * time_res (float): spectrogram time resolution (bin size) in seconds
    * freq_res (float): spectrogram frequency resolution (bin size) in Hz
    * freq_min (float): lower limit of the frequency axis in Hz
    * freq_max (float): upper limit of the frequency axis in Hz

Transformations in the :mod:`ketos.audio.signal.ndarray` module
are implemented using Numpy/Scipy/Librosa and perform computations on
`np.ndarray`. They accept both `np.ndarray` and `tf.Tensor` as input,
but always return a `np.ndarray`.

Transformations in the :mod:`ketos.audio.signal.tensor` module are
implemented using Tensorflow and perform computations on `tf.Tensor`.
They also accept both `np.ndarray` and `tf.Tensor` as input, but always
return a `tf.Tensor`.

Normally, waveforms are expected to have shape `(num_samples,)`
while spectrograms have shape `(num_time_bins, num_freq_bins)`.

However, all transformations also support batched inputs with an
additional dimension representing the batch size, i.e., waveforms
with shape `(batch_size, num_samples,)` and spectrograms with shape
`(batch_size, num_time_bins, num_freq_bins,)`.
"""

import importlib
import numpy as np
import tensorflow as tf
import ketos.audio.signal.ndarray as sn
import ketos.audio.signal.tensor as st


KETOS_TRANSFORMATIONS = {
    "ndarray.resample": sn.resample,
    "tensor.resample": st.resample,
    "tensor.subtract_mean": st.subtract_mean,
    "tensor.normalize": st.normalize,
    "tensor.to_decibel": st.to_decibel,
    "tensor.resize": st.resize,
    "tensor.crop": st.crop,
    "tensor.magnitude_spectrogram": st.magnitude_spectrogram,
    "tensor.subtract_first_svd_mode": st.subtract_first_svd_mode,
}
"""Waveform and spectrogram transformations implemented in Ketos."""


def apply_transform(
    name: str,
    input: np.ndarray | tf.Tensor,
    args: tuple = None,
    kwargs: dict = None,
    attrs: dict = None,
) -> np.ndarray | tf.Tensor:
    """Apply a transformation to a waveform or a spectrogram.

    The transformation can be,

      * one of the transformations implemented in Ketos, or
      * any function in your Python environment with the signature `fcn(x, *args, **kwargs) -> y`
        where `x` is the input array and `y` is the transformed, output array.

    :param name: The name of the Ketos transformation, e.g., `tensor.resample` or the full function path
        in your environment, e.g., `scipy.ndimage.gaussian_filter`.
    :param input: The input array.
    :param args: Positional arguments for the transformation.
    :param kwargs: Keyword arguments for the transformation function.
    :param attrs: Attributes of the input. (Only relevant for Ketos transformations.)
    :returns: The transformed array.
    :raises ValueError: If `name` does not correspond to a valid transformation.
    """
    if args is None:
        args = ()

    if kwargs is None:
        kwargs = {}

    if name in KETOS_TRANSFORMATIONS:
        fcn = KETOS_TRANSFORMATIONS[name]
        output = fcn(input, *args, **kwargs, attrs=attrs)

    else:
        try:
            module_path, fcn_name = name.rsplit(".", 1)
            module = importlib.import_module(module_path)
            fcn = getattr(module, fcn_name)

        except Exception as e:
            err_msg = f"Failed to import `{name}`. Please check that `{name}` is a valid transformation name or function path"
            raise ValueError(err_msg)

        try:
            output = fcn(input, *args, **kwargs)

        except Exception as e:
            e.args += (f"Failed to apply the tranformation `{name}`.",)
            raise

    return output
