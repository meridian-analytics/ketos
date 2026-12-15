from typing_extensions import Self
import numpy as np
import librosa
import tensorflow as tf
import ketos.audio.signal.tensor as st
import ketos.audio.signal.ndarray as sn
from ketos.audio.recipe import Recipe
from ketos.audio.waveform import Waveform
from ketos.audio.axis import Axis, LinearAxis
from .base import Spectrogram, _crop_annotations


class MagSpectrogram(Spectrogram):
    """Magnitude spectrogram representations of single-channel (mono) acoustic data.

    :param x: A 2D array with shape `(num_time_bins, num_freq_bins)` with the spectrogram data.
    :param time_axis: Time axis.
    :param freq_axis: Frequency axis.
    :param metadata: Metadata used to trace the data source. Typically includes the fields `filename`, `start`, `channel`.
    :param annotations: Annotations associated with the acoustic data.
    :param label: Integer label assigned to the acoustic data.
    :param recipe: Ketos transforms that have been applied to the raw acoustic data to
        obtain the spectrogram. Each item in the list is a (str,dict) tuple
        specifying the name and the keyword arguments of the transformation.

    Examples:
        >>> # Create a spectrogram from an audio file
        >>> from ketos.audio.spectrogram import MagSpectrogram
        >>> audio_path = "ketos/tests/assets/grunt-2kHz.flac"
        >>> spec_kwargs = {
        ...     "window_size": 0.12, "step_size": 0.04, "window": "hamming"
        ... }
        >>> spec = MagSpectrogram.from_audiofile(audio_path, spec_kwargs)
        >>>
        >>> # Convert to decibel scale and normalize
        >>> spec = spec.to_decibel().normalize()
        >>>
        >>> # Add an annotation
        >>> spec.annotations.append({"start":1.1, "end":1.6, "freq_min":70, "freq_max":400, "label":1})
        >>>
        >>> # Keep only frequencies below 500 Hz
        >>> spec = spec.crop(new_freq_max=500)
        >>>
        >>> # The spectrogram matrix may be obtained with the `data` property
        >>> # in the form of a np.ndarray,
        >>> type(spec.data)
        <class 'numpy.ndarray'>
        >>>
        >>> # Show the spectrogram with the annotation box on top
        >>> fig, ax = spec.plot(draw_annotations=True)
        >>> fig.savefig("ketos/tests/assets/tmp/spec_w_annot_box.png")

        .. image:: ../../../../ketos/tests/assets/tmp/spec_w_annot_box.png

        >>> # Cleanup
        >>> import matplotlib.pyplot as plt
        >>> #plt.close(fig)
        >>>
        >>> # Save the transformations applied to the acoustic data, so that we
        >>> # can easily recreate the spectrogram at a later time,
        >>> recipe_path = "ketos/tests/assets/tmp/recipe.json"
        >>> spec.recipe.save(recipe_path)
    """

    def __init__(
        self,
        x: np.ndarray | tf.Tensor,
        time_axis: Axis,
        freq_axis: Axis,
        metadata: dict = None,
        annotations: list[dict] = None,
        label: int = None,
        recipe: Recipe = None,
    ):
        super().__init__(
            x,
            time_axis=time_axis,
            freq_axis=freq_axis,
            metadata=metadata,
            annotations=annotations,
            label=label,
            recipe=recipe,
        )

    @classmethod
    def from_waveform(
        cls,
        wf: Waveform,
        window_size: float,
        step_size: float = None,
        window: str = "hamming",
        pad_end: bool = False,
        add_color_axis: bool = False,
    ):
        """Create a MagSpectrogram instance from a Waveform instance.

        :param wf: The acoustic data.
        :param window_size: STFT window size in seconds.
        :param step_size: STFT step size in seconds.
        :param window: STFT window function.
        :param pad_end: Whether to pad the end of signals with zeros when the provided frame length
            and step produces a frame that lies partially past its end.
        :param add_color_axis: Not used. Included for consistency
            with :func:`ketos.audio.signal.tensor.magnitude_spectrogram`.
        :returns: The MagSpectrogram instance.
        """
        # dict for storing spectrogram attributes
        attrs = {}

        # collect args in a dictionary
        kwargs = dict(
            window_size=window_size,
            step_size=step_size,
            window=window,
            pad_end=pad_end,
        )

        # compute spectrogram
        x = st.magnitude_spectrogram(
            x=wf._data,
            samplerate=wf.samplerate,
            attrs=attrs,
            add_color_axis=False,
            **kwargs
        )

        # update recipe
        recipe = wf.recipe.copy()
        recipe.add("tensor.magnitude_spectrogram", kwargs=kwargs)

        # create time axis
        bins = x.shape[-2]
        extent = (0, bins * attrs["time_res"])
        time_axis = LinearAxis(bins=bins, extent=extent, label="Time (s)")

        # create frequency axis
        bins = x.shape[-1]
        extent = (0, attrs["freq_max"])
        freq_axis = LinearAxis(
            bins=bins,
            extent=extent,
            label="Frequency (Hz)",
        )

        return cls(
            x=x,
            time_axis=time_axis,
            freq_axis=freq_axis,
            metadata=wf.metadata,
            annotations=wf.annotations,
            label=wf.label,
            recipe=recipe,
        )

    def crop(self, new_freq_min: float = None, new_freq_max: float = None) -> Self:
        """Remove frequency bins below and above given cut-off values.

        :param new_freq_min: Lower frequency limit in Hz
        :param new_freq_max: Upper frequency limit in Hz
        """
        kwargs = {
            "freq_min": self.freq_axis.min(),
            "freq_max": self.freq_axis.max(),
            "new_freq_min": new_freq_min,
            "new_freq_max": new_freq_max,
        }

        # crop axis
        self.freq_axis.cut(new_freq_min, new_freq_max)

        # crop annotations, if any
        self.annotations = _crop_annotations(
            self.annotations, new_freq_min, new_freq_max
        )

        # crop spectrogram array
        return self._apply_transform("tensor.crop", **kwargs)

    def griffinlim(self, **gl_kwargs) -> Waveform:
        """Approximate magnitude spectrogram inversion using the fast Griffin-Lim algorithm with randomly initialized phase angles.

        Merely a wrapper for `Librosa's griffinlim function <https://librosa.org/doc/latest/generated/librosa.griffinlim.html>`_.

        :param gl_kwargs: Keyword arguments for Librosa's griffinlim function.
        :returns: The reconstructed waveform.
        :raises: AssertionError, if any frequency bins have been removed (cropped).

        Example:
            >>> from ketos.audio.waveform import Waveform
            >>> from ketos.audio.spectrogram import MagSpectrogram
            >>>
            >>> # Create a short, 10-Hz harmonic with sampling rate of 1 kSamples/s
            >>> freq = 10
            >>> sr = 1000
            >>> duration = 1.0
            >>> wf_in = Waveform.cosine(freq, sr, duration)
            >>>
            >>> # Compute magnitude spectrogram
            >>> mag = MagSpectrogram.from_waveform(wf_in, window_size=0.1, step_size=0.025, window="hann")
            >>>
            >>> # Apply fast Griffin-Lim algorithm to reconstruct input waveform
            >>> wf_out = mag.griffinlim(n_iter=200, random_state=1)
            >>>
            >>> # Plot waveforms
            >>> fig, ax = wf_in.plot(label="Input")
            >>> fig, ax = wf_out.plot(fig=fig, ax=ax, label="Reconstructed")
            >>> ylim = ax.set_ylim(-1.2, 1.2)
            >>> leg = ax.legend()
            >>> fig.savefig("ketos/tests/assets/tmp/griffinlim.png")

            .. image:: ../../../../../ketos/tests/assets/tmp/griffinlim.png

            >>> # Note that the input and reconstructed waveforms are out of phase, since the
            >>> # Griffin-Lim algorithm is initialized with random phases, and there are some
            >>> # discrepancies at the end points. 
            >>>
            >>> # Cleanup
            >>> import matplotlib.pyplot as plt
            >>> plt.close(fig)
        """
        # retrieve the parameters used for computing the spectrogram
        # also check if amplitude has been converted to decibels
        decibel = False
        for name, _, kwargs in iter(self.recipe):
            if name == "tensor.magnitude_spectrogram":
                spec_kwargs = kwargs
            elif name == "tensor.to_decibel":
                decibel = True
            elif name == "tensor.crop":
                msg = "Magnitude spectrogram inversion not implemented for cropped spectrograms"
                raise AssertionError(msg)

        # centered or left-aligned frames
        center = spec_kwargs.get("pad_end", False)

        # if decibels, convert back to linear scale
        S = np.power(self.data / 20.0, 10) if decibel else self.data

        # add 1 time bin of zeros to match librosa's convention for centered frames
        if center:
            S = np.concatenate([S, np.zeros((1, S.shape[1]))], axis=0)

        # swap axis to match librosa's convention
        S = np.swapaxes(S, 0, 1)

        # we need the sampling rate for converting step and window sizes from seconds to no. samples
        sr = 2 * self.freq_axis.max()

        # collect keyword args for griffinlim function
        kwargs = dict(
            S=S,
            hop_length=int(spec_kwargs["step_size"] * sr),
            n_fft=int(spec_kwargs["window_size"] * sr),
            window=spec_kwargs["window"],
            center=center,
        )
        kwargs.update(gl_kwargs)

        # apply fast Griffin-Lim algorithm
        x = librosa.griffinlim(**kwargs)

        # construct Waveform object
        wf = Waveform(
            x,
            samplerate=sr,
            metadata=self.metadata,
            annotations=self.annotations,
            label=self.label,
        )
        return wf
