from typing_extensions import Self, Tuple
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
from ketos.audio.signal.signal import KETOS_TRANSFORMATIONS
import ketos.audio.signal.ndarray as sn
import ketos.audio.signal.tensor as st
from ketos.audio.recipe import Recipe
from ketos.audio.waveform import Waveform
from ketos.audio.axis import Axis
from ketos.audio.plot import plot_spectrogram, _create_title


def _crop_annotations(
    annotations: list[dict],
    freq_min: float = None,
    freq_max: float = None,
):
    """Apply lower and upper frequency cuts to a list of annotations

    :param annotations: The annotations.
    :param freq_min: Lower frequency limit in Hz.
    :param freq_max: Upper frequency limit in Hz.
    :returns: The cropped annotations.
    """
    for i, annot in enumerate(annotations):

        if freq_min is not None and "freq_min" in annot:
            annotations[i]["freq_min"] = max(freq_min, annot["freq_min"])

        if freq_max is not None and "freq_max" in annot:
            annotations[i]["freq_max"] = min(freq_max, annot["freq_max"])

    return annotations


class Spectrogram:
    """Base class for handling time-frequency domain representations (spectrograms) of single-channel (mono) acoustic data.

    :param x: A 2D array with shape `(num_time_bins, num_freq_bins)` with the spectrogram data.
    :param time_axis: Time axis.
    :param freq_axis: Frequency axis.
    :param metadata: Metadata used to trace the data source. Typically includes the fields `filename`, `start`, `channel`.
    :param annotations: Annotations associated with the audio data.
    :param label: Integer label assigned to the acoustic data.
    :param recipe: Ketos transforms that have been applied to the raw audio data to
        obtain the spectrogram. Each item in the list is a (str,dict) tuple
        specifying the name and the keyword arguments of the transformation.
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
        self._data = x
        self.time_axis = time_axis
        self.freq_axis = freq_axis
        self.metadata = metadata
        self.annotations = [] if annotations is None else annotations
        self.label = label
        self.recipe = Recipe() if recipe is None else recipe

    @property
    def data(self) -> np.ndarray:
        """
        :returns: The spectrogram data.
        """
        return sn.ensure_ndarray(self._data)

    @property
    def shape(self) -> tuple[int, int]:
        """
        :returns: The spectrogram dimensions.
        """
        return self.data.shape

    @classmethod
    def from_waveform(cls, wf: Waveform, **kwargs) -> Self:
        """must be implemented in child class"""
        pass

    @classmethod
    def from_audiofile(
        cls,
        filepath: str | list[str],
        spec_kwargs: dict,
        start: float | list[float] = 0,
        end: float | list[float] = None,
        channel: int | list[int] = 0,
        annotations: list[dict] = None,
        label: int = None,
        metadata: dict = None,
    ) -> Self:
        """Create a spectrogram from an audio file.

        :param filepath: Path to one or several audio files, containing the acoustic data.
        :param spec_kwargs: Keyword arguments for the :meth:`from_waveform` method.
        :param start: Where to start reading in seconds from the start of the file.
            If multiple file paths are provided and only a single `start` time is specified, it is
            be applied only first file; for all other files reading starts at the beginning of the file.
        :param end: Where to end reading in seconds from the start of the file.
            If multiple file paths are provided and only a single `end` time is specified, it is
            applied only to the last file; for all other files reading ends at the end of the file.
        :param channel: Which channel should be used in case of stereo data (0,1,2,...).
        :param annotations: Annotations associated with the audio data.
        :param label: Integer label assigned to the acoustic data.
        :param metadata: May be used for providing custom metadata. Avoid using the keys `filename`,
            `start`, `channel` *cannot* as these are automatically set by the method.
        :returns: The Spectrogram object
        """
        wf = Waveform.from_audiofile(
            filepath, start, end, channel, annotations, label, metadata
        )
        return cls.from_waveform(wf, **spec_kwargs)

    def _apply_transform(self, name: str, **kwargs) -> Self:
        """Helper method for applying transformations"""
        fcn = KETOS_TRANSFORMATIONS[name]
        self._data = fcn(self._data, **kwargs)
        self.recipe.add(name, kwargs=kwargs)
        return self

    def to_decibel(self) -> Self:
        """Convert the spectrogram to decibel scale"""  # by applying the transformation :math:`20\log_{10}{x}`."""
        return self._apply_transform("tensor.to_decibel")

    def normalize(self) -> Self:
        """Normalize the spectrogram to zero mean and unit standard deviation."""
        return self._apply_transform("tensor.normalize")

    def resize(self, new_shape: tuple[int, int], **kwargs) -> Self:
        """Resize the spectrogram to a given shape.

        TODO: resize axes too

        :param new_shape: The shape of the resized spectrogram.
        """
        kwargs = kwargs or {}
        kwargs["new_shape"] = new_shape
        return self._apply_transform("tensor.resize", **kwargs)

    def plot(
        self,
        title: str = None,
        figsize: tuple = (5, 4),
        cmap: str = "viridis",
        vmin: float = None,
        vmax: float = None,
        draw_annotations: bool = False,
        annot_kwargs: dict = None,
        fig: matplotlib.figure.Figure = None,
        ax: matplotlib.axes.Axes = None,
    ) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
        """Plot the spectrogram with proper axes ranges and labels.

        Optionally, also display annotations as boxes superimposed on the spectrogram.

        .. tip::

            The resulting figure can be shown with `fig.show()` and saved with `fig.savefig(path)`

        :param title: Figure title. If provided, replaces the default title.
        :param figsize: Figure canvas size.
        :param cmap: Colormap. The colormaps available can be seen `here <https://matplotlib.org/3.1.0/tutorials/colors/colormaps.html>`_.
        :param vmin: Optional lower limit for color axis.
        :param vmax: Optional upper limit for color axis.
        :param draw_annotations: Whether to draw annotation boxes on top of the spectrogram.
        :param annot_kwargs: Parameters for drawing the annotation boxes.
            The following matplotlib options are currently supported:

            ==============  ========================================================
            Property        description
            ==============  ========================================================
            color           color for the annotation box and text. See matplotlib for color options
            linewidth       width for the annotaiton box. float or None
            fontsize        float or {'xx-small', 'x-small', 'small', 'medium', 'large', 'x-large', 'xx-large'}
            fontweight      {a numeric value in range 0-1000, 'ultralight', 'light', 'normal', 'regular', 'book', 'medium', 'roman', 'semibold', 'demibold', 'demi', 'bold', 'heavy', 'extra bold', 'black'}
            ==============  ========================================================

            A dictionary may be used to specify different options for
            different label values. For example, {1: {"color": "C0", "fontweight": "bold"},3: {"color": "C2",}}
            would assign the color "C0" and fontweight bold to label value 1 and "C2" to
            label value 3. The default color is "C1".
        :param fig: Matplotlib figure object. If not provided, new figure and axes objects are created.
        :param ax: Matplotlib axes object. If not provided, new figure and axes objects are created.
        :returns: The Matplotlib figure and axes object.
        """
        if title is None:
            title = _create_title(self)

        # x and y ranges
        xrange = (self.time_axis.min(), self.time_axis.max())
        yrange = (self.freq_axis.min(), self.freq_axis.max())

        # decibel scale
        transform_names = [name for name, _, _ in iter(self.recipe)]
        decibel = "tensor.to_decibel" in transform_names

        # draw spectrogram
        fig, ax = plot_spectrogram(
            data=self.data,
            xrange=xrange,
            yrange=yrange,
            xlabel=self.time_axis.label,
            ylabel=self.freq_axis.label,
            title=title,
            figsize=figsize,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            decibel=decibel,
            annotations=self.annotations if draw_annotations else None,
            annot_kwargs=annot_kwargs,
            fig=fig,
            ax=ax,
        )

        # add a second time axis at the top showing the `absolute` time
        start = self.metadata.get("start", 0)
        if start != 0:
            axt = ax.twiny()
            axt.set_xlim(start + xrange[0], start + xrange[1] - xrange[0])

        return fig, ax
