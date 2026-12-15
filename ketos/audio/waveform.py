from typing_extensions import Self, Tuple
import os
import copy
import numpy as np
import pandas as pd
import matplotlib
import tensorflow as tf
from ketos.audio.recipe import Recipe
from ketos.audio.signal.signal import KETOS_TRANSFORMATIONS
import ketos.audio.signal.ndarray as sn
import ketos.audio.signal.tensor as st
import ketos.audio.load.load as kl
from ketos.audio.plot import plot_waveform, _create_title
from ketos.audio.synthetic import gaussian_noise, morlet_wavelet, cosine_wave


class Waveform:
    """Class for handling time-domain, single-channel (mono) acoustic data.

    :param x: A 1D array with the acoustic data.
    :param samplerate: The sampling rate in Hz.
    :param metadata: Metadata used to trace the data source. Typically includes the fields `filename`, `start`, `channel`.
    :param annotations: Annotations associated with the acoustic data.
    :param label: Integer label assigned to the acoustic data.
    :param recipe: Ketos transforms that have been applied to the raw acoustic data to
        obtain the spectrogram. Each item in the list is a (str,dict) tuple
        specifying the name and the keyword arguments of the transformation.
    """

    def __init__(
        self,
        x: np.ndarray | tf.Tensor,
        samplerate: int = None,
        metadata: dict = None,
        annotations: list[dict] = None,
        label: int = None,
        recipe: Recipe = None,
    ):
        self._data = x
        self.samplerate = samplerate
        self.metadata = metadata or {}
        self.annotations = [] if annotations is None else annotations
        self.label = label
        self.recipe = Recipe() if recipe is None else recipe

    @property
    def data(self) -> np.ndarray:
        """
        :returns: The waveform data.
        """
        return sn.ensure_ndarray(self._data)

    def __len__(self) -> int:
        """
        :returns: The no. samples.
        """
        return self.data.shape[0]

    def __rmul__(self, a: int | float) -> Self:
        return self.__mul__(a)

    def __mul__(self, a: int | float) -> Self:
        """Create a new instance with constant scaling factor applied to the amplitude.

        :param a: Scaling factor.
        :returns: The new waveform instance.

        Example:
            >>> # Create a simple harmonic, then scale the amplitude by a factor of 2.1
            >>> from ketos.audio.waveform import Waveform
            >>> wf = Waveform.cosine(frequency=10., samplerate=100)
            >>> wf1 = wf * 2.1
            >>> # Check that the max amplitudes of the two waveforms have a ratio of 2.1
            >>> ratio = np.max(wf1.data) / np.max(wf.data)
            >>> print(ratio)
            2.1
        """
        wf = copy.deepcopy(self)
        wf._data *= a
        return wf

    @classmethod
    def from_audiofile(
        cls,
        filepath: str | list[str],
        start: float | list[float] = 0,
        end: float | list[float] = None,
        channel: int | list[int] = 0,
        annotations: pd.DataFrame = None,
        label: int = None,
        metadata: dict = None,
        smooth_size: int = 20,
    ) -> Self:
        """Create a waveform from an audio file.

        :param filepath: Path to one or several audio files, containing the acoustic data.
        :param start: Where to start reading in seconds from the start of the file.
            If multiple file paths are provided and only a single `start` time is specified, it is
            be applied only first file; for all other files reading starts at the beginning of the file.
        :param end: Where to end reading in seconds from the start of the file.
            If multiple file paths are provided and only a single `end` time is specified, it is
            applied only to the last file; for all other files reading ends at the end of the file.
        :param channel: Which channel should be used in case of stereo data (0,1,2,...).
        :param annotations: Annotations associated with the acoustic data.
        :param label: Integer label assigned to the acoustic data.
        :param metadata: May be used for providing custom metadata. Avoid using the keys `filename`,
            `start`, `channel` *cannot* as these are automatically set by the method.
        :param smooth_size: Number of samples used for smoothly joining the signals when multiple
            file paths are specified. Default is 20.
        :returns: The Waveform object

        Examples:
            >>> # Import the Waveform class
            >>> from ketos.audio.waveform import Waveform
            >>>
            >>> # Load the center 2.0 seconds of acoustic data from a 3.0-second long audio file
            >>> path = "ketos/tests/assets/grunt-2kHz.flac"
            >>> wf = Waveform.from_audiofile(path, start=0.5, end=2.5)
            >>>
            >>> # Inspect the sampling rate,
            >>> print(wf.samplerate)
            2000
            >>> # and the number of samples,
            >>> print(len(wf))
            4000
            >>>
            >>> # The following metadata are automatically capture in the `metadata` attribute:
            >>> #   - the filename
            >>> #   - the start time of the loaded segment of acoustic data, in seconds relative to the start of the file
            >>> #   - the channel number (only relevant for multi-channel recordings)
            >>> print(wf.metadata)
            {'filename': 'grunt-2kHz.flac', 'start': 0.5, 'channel': 0}
            >>>
            >>> # The acoustic data is stored in the Waveform's `data` attribute
            >>> print(wf.data)
            [0.065979   0.06503296 0.06466675 ... 0.02401733 0.02398682 0.02337646]
            >>>
            >>> # To save acoustic data to file, just use PySoundFile's `write` function,
            >>> import soundfile as sf
            >>> path_1 = "ketos/tests/assets/tmp/grunt-part1.flac"
            >>> sf.write(path_1, wf.data[:2000], wf.samplerate) #save the first 1.0 second of data
            >>> path_2 = "ketos/tests/assets/tmp/grunt-part2.flac"
            >>> sf.write(path_2, wf.data[2000:], wf.samplerate) #save the second 1.0 second of data
            >>>
            >>> # With the data saved to two separate files, we can still load the data to a single Waveform object,
            >>> wf12 = Waveform.from_audiofile([path_1, path_2])
            >>> print(len(wf12))
            4000
            >>> print(wf12.data)
            [0.065979   0.06503296 0.06466675 ... 0.02401733 0.02398682 0.02337646]
            >>>
            >>> # Note that when loading data from multiple acoustic files, only the filename of the first
            >>> # file is captured in the metadata attribute,
            >>> print(wf12.metadata)
            {'filename': 'grunt-part1.flac', 'start': 0, 'channel': 0}
        """

        if isinstance(filepath, str):
            filepath = [filepath]

        if metadata is None:
            metadata = dict()

        # load data from file
        x, sr = kl.load(filepath, start, end, channel, smooth_size)

        # capture metadata about the data source
        metadata.update(
            {
                "filename": os.path.basename(filepath[0]),
                "start": start[0] if isinstance(start, list) else start,
                "channel": channel[0] if isinstance(channel, list) else channel,
            }
        )

        # pass to constructor
        return cls(
            x=x,
            samplerate=sr,
            metadata=metadata,
            annotations=annotations,
            label=label,
        )

    def _apply_transform(self, name: str, **kwargs) -> Self:
        """Helper method for applying transformations"""
        fcn = KETOS_TRANSFORMATIONS[name]
        self._data = fcn(self._data, **kwargs)
        self.recipe.add(name, kwargs=kwargs)
        return self

    def normalize(self) -> Self:
        """Normalize the waveform to zero mean and unit standard deviation."""
        return self._apply_transform("tensor.normalize")

    def subtract_mean(self) -> Self:
        """Subtract the mean amplitude of the waveform."""
        return self._apply_transform("tensor.subtract_mean")

    def resample(self, new_samplerate: int, method: str = None, **kwargs) -> Self:
        """Change the sampling rate.

        :param new_samplerate: The new, desired sampling rate in samples/s.
        :returns: The re-sampled data.
        """
        kwargs = kwargs or {}
        kwargs["new_samplerate"] = new_samplerate

        if method is None:
            name = "tensor.resample"

        else:
            name = "ndarray.resample"
            kwargs["method"] = method

        return self._apply_transform(name, samplerate=self.samplerate, **kwargs)

    def plot(
        self,
        title: str = None,
        label: str = None,
        figsize: tuple = (5, 4),
        fig: matplotlib.figure.Figure = None,
        ax: matplotlib.axes.Axes = None,
    ) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
        """Plot the waveform with proper axes ranges and labels.

        :param title: Figure title. If provided, replaces the default title.
        :param label: Label for legend.
        :param figsize: Figure canvas size.
        :param fig: Matplotlib figure object. If not provided, new figure and axes objects are created.
        :param ax: Matplotlib axes object. If not provided, new figure and axes objects are created.
        :returns: The Matplotlib figure and axes object.
        """
        if title is None:
            title = _create_title(self)

        xrange = (0, self.data.shape[0] / self.samplerate)

        # draw waveform
        fig, ax = plot_waveform(
            data=self.data,
            xrange=xrange,
            xlabel="Time (s)",
            ylabel="Amplitude",
            label=label,
            title=title,
            figsize=figsize,
            fig=fig,
            ax=ax,
        )

        # add a second time axis at the top showing the `absolute` time
        start = self.metadata.get("start", 0)
        if start != 0:
            axt = ax.twiny()
            axt.set_xlim(start + xrange[0], start + xrange[1] - xrange[0])

        return fig, ax

    @classmethod
    def gaussian_noise(
        cls, samplerate: int, num_samples: int, sigma: float = 1, metadata: dict = None
    ) -> Self:
        """Generate a Gaussian noise signal.

        :param num_samples: Length of the signal.
        :param samplerate: Sampling rate in Hz.
        :param sigma: Signal standard deviation.
        :param metadata: Optional metadata.
        :returns: The Waveform object

        Example:
            >>> # Create 1,000 samples of Gaussian noise with sampling rate of 10 Hz and standard deviation of 0.2
            >>> from ketos.audio.waveform import Waveform
            >>> wf = Waveform.gaussian_noise(samplerate=10, num_samples=1000, sigma=0.2)
            >>> # Plot the generated signal
            >>> fig, ax = wf.plot()
            >>> fig.savefig("ketos/tests/assets/tmp/gaussian_noise.png")

            .. image:: ../../../../ketos/tests/assets/tmp/gaussian_noise.png

            >>> # Cleanup
            >>> import matplotlib.pyplot as plt
            >>> plt.close(fig)
        """
        x = gaussian_noise(num_samples, sigma)
        return cls(x, samplerate, metadata=metadata)

    @classmethod
    def morlet(
        cls,
        frequency: float,
        width: float,
        samplerate: int,
        num_samples: int = None,
        height: float = 1,
        displacement: float = 0,
        dfdt: float = 0,
        metadata: dict = None,
    ) -> Self:
        """Acoustic signal with the shape of the Morlet wavelet.

        :param frequency: Frequency of the Morlet wavelet in Hz.
        :param width: Characteristic width of the Morlet wavelet in seconds (`sigma` of the Gaussian envelope).
        :param samplerate: Sampling rate in Hz.
        :param num_samples: Length of the generated signal (if no value provided, `num_samples = 6 * width * samplerate`).
        :param height: Peak amplitude of the signal.
        :param displacement: Peak temporal offset from center in seconds.
        :param dfdt: Rate of change in frequency as a function of time in Hz per second.
            If dfdt is non-zero, the frequency is computed as `frequency` + (`time` - `displacement`) * `dfdt`.
        :param metadata: Optional metadata.
        :returns: The Waveform object

        Examples:
            >>> from ketos.audio.waveform import Waveform
            >>> # Create a Morlet wavelet with frequency of 3 Hz and sigma of envelope set to 2.0 seconds
            >>> wavelet1 = Waveform.morlet(frequency=3., width=2.0, samplerate=100)
            >>> # Plot the generated signal
            >>> fig, ax = wavelet1.plot()
            >>> fig.savefig("ketos/tests/assets/tmp/morlet_standard.png")

            .. image:: ../../../../ketos/tests/assets/tmp/morlet_standard.png

            >>> # Create another wavelet, but with frequency increasing linearly with time
            >>> wavelet2 = Waveform.morlet(frequency=3., width=2.0, samplerate=100, dfdt=0.3)
            >>> # Plot
            >>> fig, ax = wavelet2.plot()
            >>> fig.savefig("ketos/tests/assets/tmp/morlet_dfdt.png")

            .. image:: ../../../../ketos/tests/assets/tmp/morlet_dfdt.png

            >>> # Cleanup
            >>> import matplotlib.pyplot as plt
            >>> plt.close(fig)
        """
        x = morlet_wavelet(
            frequency=frequency,
            width=width,
            samplerate=samplerate,
            num_samples=num_samples,
            height=height,
            displacement=displacement,
            dfdt=dfdt,
        )
        return cls(x, samplerate, metadata=metadata)

    @classmethod
    def cosine(
        cls,
        frequency: float,
        samplerate: int,
        duration: float = 1,
        height: float = 1,
        phase: float = 0,
        metadata: dict = None,
    ) -> Self:
        """Acoustic signal with the shape of a cosine function.

        :param frequency: Frequency of the harmonic function in Hz.
        :param samplerate: Sampling rate in Hz.
        :param duration: Duration of the signal in seconds.
        :param height: Peak amplitude of the signal.
        :param phase: Phase offset in fractions of 2*pi.
        :param metadata: Optional metadata.
        :returns: The Waveform object

        Examples:
            >>> from ketos.audio.waveform import Waveform
            >>> # Create a Cosine wave with frequency of 7 Hz
            >>> cos = Waveform.cosine(samplerate=1000., frequency=7.)
            >>> # Plot signal
            >>> fig, ax = cos.plot()
            >>> fig.savefig("ketos/tests/assets/tmp/cosine_audio.png")

            .. image:: ../../../../ketos/tests/assets/tmp/cosine_audio.png

            >>> # Cleanup
            >>> import matplotlib.pyplot as plt
            >>> plt.close(fig)
        """
        x = cosine_wave(
            frequency=frequency,
            samplerate=samplerate,
            duration=duration,
            height=height,
            phase=phase,
        )
        return cls(x, samplerate, metadata=metadata)


def superposition(waveforms: list[Waveform]) -> Waveform:
    """Create new waveform by superimposing (adding) a set of waveforms.

    .. note::

        The waveforms must have the same sampling rate and length.

    .. note::

        The function preserves annotations, but ignores the `label`,
        `recipe` and `metadata` attributes.

    :param waveforms: Waveforms to be superimposed.
    :returns: The new waveform.

    Example:
        >>> from ketos.audio.waveform import Waveform
        >>> sr = 1000
        >>> wf1 = Waveform.cosine(frequency=4., samplerate=sr, height=1.0)
        >>> num_samples = wf1.data.shape[0]
        >>> wf2 = Waveform.gaussian_noise(samplerate=sr, num_samples=num_samples, sigma=0.2)
        >>> wf = superposition([wf1, wf2])
        >>> # Plot signal
        >>> fig, ax = wf.plot()
        >>> fig.savefig("ketos/tests/assets/tmp/superposition.png")

        .. image:: ../../../../ketos/tests/assets/tmp/superposition.png

        >>> # Cleanup
        >>> import matplotlib.pyplot as plt
        >>> plt.close(fig)
    """
    assert len(waveforms) > 0, "at least 1 waveform must be provided"

    samplerates = [wf.samplerate for wf in waveforms]
    assert (
        np.sum(np.diff(samplerates)) == 0
    ), "waveforms must have the same sampling rate"
    samplerate = samplerates[0]

    lengths = [wf.data.shape[0] for wf in waveforms]
    assert np.sum(np.diff(lengths)) == 0, "waveforms must have the same length"

    x = []
    annotations = []
    for wf in waveforms:
        x.append(wf.data)
        annotations += wf.annotations

    x = np.stack(x, axis=0)
    x = np.sum(x, axis=0)

    wf = Waveform(x, samplerate, annotations=annotations)

    return wf
