"""Ketos transformations implemented with Numpy/Scipy/Librosa.

All the transformations in this module run exclusively on CPU and return Numpy arrays.
"""

import numpy as np
import tensorflow as tf
import librosa.core
from ketos.audio.signal._helpers import _get_attr_value


def ensure_ndarray(x: np.ndarray | list | tf.Tensor) -> np.ndarray:
    """Ensure input is a Numpy array.

    :param x: The input data
    :returns: The same data, recast as a Numpy array
    """
    if isinstance(x, tf.Tensor):
        x = x.numpy()
    else:
        x = np.array(x)

    return x


def resample(
    x: np.ndarray | tf.Tensor,
    new_samplerate: int,
    samplerate: int = None,
    attrs: dict = None,
    method="scipy",
    **kwargs,
) -> np.array:
    """
    This is merely a wrapper for `Librosa's resample function <https://librosa.org/doc/latest/generated/librosa.resample.html>`_.

    The sampling rate of the input data must be specified with the `samplerate` argument
    or included in the `attrs` dictionary with the key `samplerate`. In the latter case,
    the value stored in the dictionary is updated, so that upon calling the function it equals
    the new sampling rate.

    .. warning::

        This function is due to be deprecated. Consider using :func:`ketos.audio.signal.tensor.resample` instead.

    :param x: The acoustic data.
    :param new_samplerate: The new, desired sampling rate in samples/s.
    :param samplerate: The original sampling rate in samples/s. Can also be specified via :arg:`attrs`.
    :param attrs: Attributes dictionary.
    :param method: Resampling method.
    :returns: The re-sampled acoustic data.

    """
    samplerate = _get_attr_value("samplerate", samplerate, attrs)

    x = ensure_ndarray(x)
    x = librosa.core.resample(
        x, orig_sr=samplerate, target_sr=new_samplerate, res_type=method, **kwargs
    )

    if attrs is not None:
        attrs["samplerate"] = new_samplerate

    return x
