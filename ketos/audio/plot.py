from typing import Tuple
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt


# TODO: add plot_waveform function


def _create_title(x) -> str:
    """Helper function for creating a default waveform or spectrogram title.

    :param x: Waveform or Spectrogram instance.
    :returns: The title.
    """
    words = []
    if "filename" in x.metadata:
        words.append(x.metadata["filename"])

    if x.label is not None:
        words.append(str(x.label))

    return ", ".join(words)


def _draw_annotations(
    ax: matplotlib.axes.Axes,
    yrange: tuple[float, float],
    annotations: list[dict] = None,
    annot_kwargs: dict = None,
):
    """Helper function for drawing annotation boxes on top of a spectrogram.

    :param ax: Axes object
    :param yrange: Lower and upper limit of the frequency axis, in Hz.
    :param annotations: The annotations attached to the spectrogram.
    :param annot_kwargs: Parameters for drawing the annotation boxes.
    """
    y1, y2 = yrange

    for annot in annotations:
        label = int(annot["label"])
        x1 = annot["start"]
        x2 = annot["end"]

        if not np.isnan(annot["freq_min"]):
            y1 = annot["freq_min"]

        if not np.isnan(annot["freq_max"]):
            y2 = annot["freq_max"]

        kwargs = {}

        if annot_kwargs is not None:
            # check if dict is nested
            if isinstance(annot_kwargs, dict) and label in annot_kwargs.keys():
                kwargs = annot_kwargs[label]

            elif isinstance(annot_kwargs, dict):
                kwargs = annot_kwargs

            else:
                raise TypeError("annot_kwargs must be a dict or nested dict.")

        color = kwargs.get("color", "C1")
        linewidth = kwargs.get("linewidth", 1)
        fontsize = kwargs.get("fontsize", None)
        fontweight = kwargs.get("fontweight", None)

        box = matplotlib.patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(box)
        ax.text(
            x1,
            y2,
            label,
            ha="left",
            va="bottom",
            color=color,
            fontweight=fontweight,
            fontsize=fontsize,
        )


def plot_spectrogram(
    data: np.ndarray,
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    xlabel: str = None,
    ylabel: str = None,
    title: str = None,
    figsize: tuple = (5, 4),
    cmap: str = "viridis",
    vmin: float = None,
    vmax: float = None,
    decibel: bool = False,
    annotations: list[dict] = None,
    annot_kwargs: dict = None,
    fig: matplotlib.figure.Figure = None,
    ax: matplotlib.axes.Axes = None,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot the spectrogram with proper axes ranges and labels.

    Optionally, also display annotations as boxes superimposed on the spectrogram.

    :param data: The spectrogram array.
    :param xrange: Lower and upper limit of the time axis, in seconds.
    :param yrange: Lower and upper limit of the frequency axis, in Hz.
    :param xlabel: Label for the time axis.
    :param ylabel: Label for the frequency axis.
    :param title: Title.
    :param figsize: Figure canvas size.
    :param cmap: Colormap. The colormaps available can be seen `here <https://matplotlib.org/3.1.0/tutorials/colors/colormaps.html>`_.
    :param vmin: Optional lower limit for color axis.
    :param vmax: Optional upper limit for color axis.
    :param decibel: Whether the spectrogram values are on linear or decibel scale.
    :param annotations: Any annotations attached to the spectrogram.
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
    # create canvas and axis, if not provided
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # axis labels
    if xlabel is not None:
        ax.set_xlabel(xlabel)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    # title
    if title is not None:
        ax.set_title(title)

    # draw image
    img = ax.imshow(
        data.T,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        extent=(*xrange, *yrange),
        vmin=vmin,
        vmax=vmax,
    )

    # add colorbar
    if decibel:
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
    else:
        fig.colorbar(img, ax=ax)

    # superimpose annotation boxes
    if annotations is not None:
        _draw_annotations(ax, yrange, annotations, annot_kwargs)

    return fig, ax


def plot_waveform(
    data: np.ndarray,
    xrange: tuple[float, float],
    yrange: tuple[float, float] = None,
    xlabel: str = None,
    ylabel: str = None,
    label: str = None,
    title: str = None,
    figsize: tuple = (4, 3),
    fig: matplotlib.figure.Figure = None,
    ax: matplotlib.axes.Axes = None,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot the waveform with proper axes ranges and labels.

    :param data: The spectrogram array.
    :param xrange: Lower and upper limit of the time axis, in seconds.
    :param yrange: Lower and upper limit of the frequency axis, in Hz.
    :param xlabel: Label for the time axis.
    :param ylabel: Label for the frequency axis.
    :param label: Label for legend.
    :param title: Title.
    :param figsize: Figure canvas size.
    :param fig: Matplotlib figure object. If not provided, new figure and axes objects are created.
    :param ax: Matplotlib axes object. If not provided, new figure and axes objects are created.
    :returns: The Matplotlib figure and axes object.
    """
    # create canvas and axis, if not provided
    if fig is None or ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    # axis labels
    if xlabel is not None:
        ax.set_xlabel(xlabel)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    # title
    if title is not None:
        ax.set_title(title)

    # draw figure
    t = np.linspace(xrange[0], xrange[1], num=data.shape[0])
    ax.plot(t, data, label=label)

    # y range
    if yrange is not None:
        ax.set_ylim(*yrange)

    fig.tight_layout()

    return fig, ax
