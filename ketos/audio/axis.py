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

"""This module provides utilities to convert bin numbers to
continuous variable values and vice versa.

Bins are numbered 0,1,2,3,...,N-1, counting from lower to
higher values, where N is the number of bins.

By default, each bin represents a half-open interval, including
the lower (left) boundary while excluding the upper (right)
boudary, i.e., [a,b), except for the last bin, which represents
a closed interval with both boundaries included, i.e. [a,b].

Contents:
    Axis class:
    LinearAxis class:
    Log2Axis class:
    MelAxis class:
"""
import numpy as np
from typing import Tuple
from ketos.utils import signif


def hz_to_mel(freq: float | np.ndarray) -> float | np.ndarray:
    """Convert frequency to position on Mel scale.

    :param freq: Frequency in Hz.
    :returns: Mel scale position.
    """
    return 2595 * np.log10(1 + freq / 700)


def mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    """Convert position on Mel scale to frequency.

    :param mel: Mel scale position.
    :returns: Frequency in Hz.
    """
    return 700 * (10 ** (mel / 2595) - 1)


def bin_number(
    x: float | list[float] | np.ndarray,
    pos_func: callable,
    bins: int,
    truncate: bool = False,
    closed_right: bool = False,
) -> int | np.ndarray:
    """Helper function for computing the bin number corresponding to a
    given axis value.

    If the value lies outside the axis range, a negative
    bin number or a bin number above N-1 will be returned.
    This behaviour can be changed using the argument `truncate`.

    :param x: The axis value(s).
    :param pos_func: Calculates the position on the axis of any given input value.
        The position is a float ranging from 0 (lower edge of first bin)
        to N (upper edge of last bin) inside the axis range, and assuming
        negative values or values above N outside the range of the axis.
    :param bins: Number of bins.
    :param truncate: Return 0 if x is below the lower axis boundary
        and N-1 if x is above the upper boundary. Default is False.
    :param closed_right: If False, bin is closed on the left and open on the
        right. If True, bin is open on the left and closed on the right. Default is False.
    :returns: Bin number(s).
    """
    if np.ndim(x) == 0:
        scalar = True
        x = [x]
    else:
        scalar = False

    if isinstance(x, list):
        x = np.array(x)

    b = pos_func(x)

    if closed_right:
        idx = np.nonzero(np.logical_and(b % 1 == 0, b > 0))
        b[idx] = b[idx] - 1
    else:
        b[b == bins] = bins - 1

    if truncate:
        b[b < 0] = 0
        b[b >= bins] = bins - 1
    else:
        idx = np.nonzero(b < 0)
        b[idx] = b[idx] - 1

    b = b.astype(dtype=int, copy=False)

    if scalar:
        b = b[0]

    return b


class Axis:
    """Base class for all Axis classes.

    Child classes must implement the methods `_pos_func`, `bin`, `low_edge`, and `resize`.

    :param bins: Number of bins.
    :param x_min: Left edge of first bin.
    :param label: Optional label.
    """

    def __init__(self, bins: int, x_min: float, label: str = ""):
        self.bins = int(bins)
        self.x_min = x_min
        self.label = label

    def up_edge(self, b: int | list[int] | np.ndarray) -> int | np.ndarray:
        """Get the upper-edge value of a given bin.

        :param b: Bin number(s).
        :returns: Upper-edge bin value(s).
        """
        return self.low_edge(b + 1)

    def min(self) -> float:
        """Get the lower boundary of the axis.

        :returns: Lower edge of first bin.
        """
        return self.low_edge(0)

    def max(self) -> float:
        """Get the upper boundary of the axis.

        :returns: Upper edge of the last bin.
        """
        x = self.up_edge(self.bins - 1)
        return x

    def bin_width(self, b: int = 0) -> float:
        """Get the width of a given bin.

        :param b: Bin number.
        :returns: Bin width.
        """
        w = self.low_edge(b + 1) - self.low_edge(b)
        return w

    def cut(
        self, x_min: float = None, x_max: float = None, bins: int = None
    ) -> Tuple[int, int]:
        """Cut the axis by specifing either a minimum and a maximum value,
        or by specifying a minimum value and the axis length (as an integer
        number of bins).

        At both ends of the axis, the bins containing the cut values are
        included.

        :param x_min: Position of lower cut. Defaults to the axis' lower limit.
        :param x_max: Position of upper cut.
        :param bins: Cut length, given as a integer number of bins. When `bins` is
            specified, the argument `x_max` is ignored.
        :returns: Lower and upper bin number of the cut.

        Example:
            >>> from ketos.audio.axis import LinearAxis
            >>> #Linear axis between 0. and 10. with 20 bins.
            >>> ax = LinearAxis(bins=20, extent=(0.,10.))
            >>> #Select interval from 5.3 to 8.7
            >>> b_min, b_max = ax.cut(x_min=5.3, x_max=8.7)
            >>> print(ax.min(), ax.max(), ax.bins, ax.dx)
            5.0 9.0 8 0.5
            >>> print(b_min, b_max)
            10 17
            >>> #Select 6-bin long interval with lower cut at 3.2
            >>> ax = LinearAxis(bins=20, extent=(0.,10.))
            >>> b_min, b_max = ax.cut(x_min=3.2, bins=6)
            >>> print(ax.min(), ax.max(), ax.bins, ax.dx)
            3.0 6.0 6 0.5
        """
        # lower bin
        if x_min is not None:
            b_min = self.bin(x_min, truncate=True)
        else:
            b_min = 0

        # upper bin
        if bins is not None:
            b_max = min(self.bins - 1, b_min + bins - 1)
        elif x_max is not None:
            b_max = self.bin(x_max, truncate=True, closed_right=True)
        else:
            b_max = self.bins - 1

        # update attributes
        x_min = self.low_edge(b_min)
        self.bins = b_max - b_min + 1
        self.x_min = x_min

        return b_min, b_max

    def _pos_func(self, x: float | np.ndarray) -> float | np.ndarray:
        """Compute the normalized position of a given input value on the axis.

        :param x: The value(s).
        :returns: The position(s).
        """
        pass

    def bin(
        self,
        x: float | list[float] | np.ndarray,
        truncate: bool = False,
        closed_right: bool = False,
    ) -> int | np.ndarray:
        """Get bin number corresponding to a given value.

        By default bins are closed on the left and open on the
        right, i.e., [a,b). Use the argument `closed_right` to
        reverse this.

        If the value lies outside the axis range, a negative
        bin number or a bin number above N-1 will be returned.
        This behaviour can be changed using the argument 'truncate'.

        :param x: The axis value(s).
        :param truncate: Return 0 if x is below the lower axis boundary
            and N-1 if x is above the upper boundary. Default is False.
        :param closed_right: If False, bin is closed on the left and open on the
            right. If True, bin is open on the left and closed on the right. Default is False.
        :returns: Bin number(s).
        """
        pass

    def low_edge(self, b: int | np.ndarray) -> float | np.ndarray:
        """Get the lower-edge value of a given bin.

        Must be implemented in child class.

        :param b: Bin number(s).
        :returns: Lower-edge bin value(s).
        """
        pass

    def resize(self, bins: int):
        """Resize the axis.

        This operation changes the number of bins, but preserves the axis range.

        Must be implemented in child class.

        :param bins: Number of bins.
        """
        pass

    def ticks_and_labels(
        self,
        numeric_format: str = ".1f",
        num_labels: int = None,
        step: float = None,
        step_bins: int = 1,
        ticks: np.ndarray = None,
        significant_figures: int = None,
    ) -> Tuple[np.ndarray, list[str]]:
        """Create ticks and labels for drawing the axis.

        The label density can be specified in three different ways:
        using the `num_labels` argument, the `step` argument, or
        the `step_bins` argument.

        :param numeric_format: Numeric format for labels.
        :param num_labels: Number of labels.
        :param step: Distance between consecutive labels.
        :param step_bins: Number of bins between consecutive labels.
        :param ticks: Specify tick positions manually. In this case, the method simply returns copies of
            the input array, in float and string formats.
        :param significant_figures: Number of significant figures for labels.
        :returns: Tick positions and labels.
        """
        if ticks is None:
            if step is not None:
                n = np.ceil((self.max() - self.min()) / step)
                bin_no = np.arange(0, n + 1)

            elif num_labels is not None:
                step = (self.max() - self.min()) / self.bins
                bin_no = np.linspace(0, self.bins, num_labels)

            else:
                step = (self.max() - self.min()) / self.bins
                bin_no = np.arange(0, self.bins + 1, step_bins)

            ticks = self.min() + bin_no * step
            labels = self.low_edge(bin_no)

            if significant_figures is not None:
                labels = signif(x=labels, p=significant_figures)
                ticks = self.min() + self._pos_func(labels) * step
                ticks[-1] = min(self.max(), ticks[-1])

        else:
            if isinstance(ticks, list):
                ticks = np.array(ticks)
            labels = ticks

        labels = [("{0:" + numeric_format + "}").format(l) for l in labels.tolist()]

        return ticks, labels


class LinearAxis(Axis):
    """Linear axis.

    :param bins: Number of bins.
    :param extent: Axis range, e.g. (0., 100.)
    :param label: Optional label

    Attributes:
        bins: int
            Number of bins
        x_min: float
            Left edge of first bin
        dx: float
            Bin width
        label: str
            Descriptive label.
    """

    def __init__(self, bins: int, extent: tuple[float, float], label: str = ""):
        super().__init__(bins=bins, x_min=extent[0], label=label)
        self.dx = (extent[1] - extent[0]) / bins

    def _pos_func(self, x: float | np.ndarray) -> float | np.ndarray:
        """Compute the normalized position of a given input value on the axis.

        :param x: The value(s).
        :returns: The position(s).
        """
        return (x - self.x_min) / self.dx

    def bin(
        self,
        x: float | list[float] | np.ndarray,
        truncate: bool = False,
        closed_right: bool = False,
    ) -> int | np.ndarray:
        """Get bin number corresponding to a given value.

        By default bins are closed on the left and open on the
        right, i.e., [a,b). Use the argument `closed_right` to
        reverse this.

        If the value lies outside the axis range, a negative
        bin number or a bin number above N-1 will be returned.
        This behaviour can be changed using the argument 'truncate'.

        :param x: The axis value(s).
        :param truncate: Return 0 if x is below the lower axis boundary
            and N-1 if x is above the upper boundary. Default is False.
        :param closed_right: If False, bin is closed on the left and open on the
            right. If True, bin is open on the left and closed on the right. Default is False.
        :returns: Bin number(s).

        Example:
            >>> from ketos.audio.axis import LinearAxis
            >>> #Linear axis between 0. and 100. with 200 bins.
            >>> ax = LinearAxis(bins=200, extent=(0.,100.))
            >>> #Get bin number corresponding to x=0.6
            >>> b = ax.bin(0.6)
            >>> print(b)
            1
            >>> #Get several bin numbes in one call
            >>> b = ax.bin([0.6,11.1])
            >>> print(b)
            [ 1 22]
            >>> #Get bin number for values at bin edges
            >>> b = ax.bin([0.0,0.5,1.0,100.])
            >>> print(b)
            [  0   1   2 199]
            >>> #Note that when the value sits between two bins,
            >>> #the higher bin number is returned.
            >>> #This behaviour can be reversed using the closed_right
            >>> #argument,
            >>> b = ax.bin([0.0,0.5,1.0,100.], closed_right=True)
            >>> print(b)
            [  0   0   1 199]
            >>> #Note that the lower edge of the first bin and the
            >>> #upper edge of the last bin are special cases: for
            >>> #these values, the first (0) and last (199) bin
            >>> #numbers are always returned.
            >>> #Get bin numbers outside the axis range
            >>> b = ax.bin([-2.1, 100.1])
            >>> print(b)
            [ -5 200]
            >>> b = ax.bin([-2.1, 100.1], truncate=True)
            >>> print(b)
            [  0 199]
        """
        b = bin_number(
            x,
            pos_func=self._pos_func,
            bins=self.bins,
            truncate=truncate,
            closed_right=closed_right,
        )
        return b

    def low_edge(self, b: int | np.ndarray) -> float | np.ndarray:
        """Get the lower-edge value of a given bin.

        :param b: Bin number(s).
        :returns: Lower-edge bin value(s).

        Example:
            >>> from ketos.audio.axis import LinearAxis
            >>> #Linear axis between 12. and 22. with 5 bins.
            >>> ax = LinearAxis(bins=5, extent=(12.,22.))
            >>> #Get lower-edge values of bins 1 and 4
            >>> x = ax.low_edge([1,4])
            >>> print(x)
            [14. 20.]
        """
        if isinstance(b, list):
            b = np.array(b)

        x = self.x_min + b * self.dx
        return x

    def resize(self, bins: int):
        """Resize the axis.

        This operation changes the number of bins, but preserves the axis range.

        :param bins: Number of bins.
        """
        self.dx = (self.max() - self.min()) / bins
        self.bins = bins

    def zero_offset(self):
        """Shift axis lower boundary to zero."""
        self.x_min = 0


class Log2Axis(Axis):
    """Logarithmic axis with base 2.

    The lower-edge value of bin no. :math:`i` is calculated
    from the formula,

    .. math::
        x_{i} = 2^{i / m} \cdot x_{0}

    where :math:`m` is the number of bins per octave and
    :math:`x_0` is the lower-edge value of the first bin.

    :param bins: Total number of bins.
    :param bins_per_oct: Number of bins per octave.
    :param min_value: Left edge of first bin.
    :param label: Descriptive label. Optional.
    """

    def __init__(self, bins: int, bins_per_oct: int, min_value: float, label: str = ""):
        super().__init__(bins=bins, x_min=min_value, label=label)
        self.bins_per_oct = int(bins_per_oct)

    def _pos_func(self, x: float | np.ndarray) -> float | np.ndarray:
        """Compute the normalized position of a given input value on the axis.

        :param x: Value(s).
        :returns: Position(s).
        """
        return self.bins_per_oct * np.log2(x / self.x_min)

    def bin(
        self, x: float | np.ndarray, truncate: bool = False, closed_right: bool = False
    ) -> int | np.ndarray:
        """Get bin number corresponding to a given value.

        By default bins are closed on the left and open on the
        right, i.e., [a,b). Use the argument `closed_right` to
        reverse this.

        If the value lies outside the axis range, a negative
        bin number or a bin number above N-1 will be returned.
        This behaviour can be changed using the argument 'truncate'.

        :param x: The axis value(s).
        :param truncate: Return 0 if x is below the lower axis boundary
            and N-1 if x is above the upper boundary. Default is False.
        :param closed_right: If False, bin is closed on the left and open on the
            right. If True, bin is open on the left and closed on the right. Default is False.
        :returns: Bin number(s).

        Example:
            >>> from ketos.audio.axis import Log2Axis
            >>> ax = Log2Axis(bins=4*8, bins_per_oct=8, min_value=200.)
            >>> ax.bin([400.,800.])
            array([ 8, 16])
        """
        b = bin_number(
            x,
            pos_func=self._pos_func,
            bins=self.bins,
            truncate=truncate,
            closed_right=closed_right,
        )
        return b

    def low_edge(self, b: int | np.ndarray) -> float | np.ndarray:
        """Get the lower-edge value of a given bin.

        :param b: Bin number(s).
        :returns: Lower-edge bin value(s).

        Example:
            >>> from ketos.audio.axis import Log2Axis
            >>> ax = Log2Axis(bins=4*8, bins_per_oct=8, min_value=200.)
            >>> ax.low_edge([0,16])
            array([200., 800.])
        """
        if isinstance(b, list):
            b = np.array(b)

        x = 2 ** (b / self.bins_per_oct) * self.x_min
        return x

    def resize(self, bins: int):
        """Resize the axis.

        This operation changes the number of bins, but preserves the axis range.

        :param bins: Number of bins.
        """
        self.bins_per_oct *= bins / self.bins
        self.bins = bins

    def ticks_and_labels(
        self,
        numeric_format: str = ".1f",
        num_labels: int = None,
        step: float = None,
        step_bins: int = 1,
        ticks: np.ndarray = None,
    ) -> Tuple[np.ndarray, list[str]]:
        """Create ticks and labels for drawing the axis.

        The label density can be specified in three different ways:
        using the `num_labels` argument, the `step` argument, or
        the `step_bins` argument.

        :param numeric_format: Numeric format for labels.
        :param num_labels: Number of labels.
        :param step: Distance between consecutive labels.
        :param step_bins: Number of bins between consecutive labels.
        :param ticks: Specify tick positions manually. In this case, the method simply returns copies of
            the input array, in float and string formats.
        :returns: Tick positions and labels.
        """
        if step_bins == -1:
            step_bins = self.bins_per_oct
        return super().ticks_and_labels(
            numeric_format=numeric_format,
            num_labels=num_labels,
            step=step,
            step_bins=step_bins,
            ticks=ticks,
        )


class MelAxis(Axis):
    """Mel-spectrogram axis.

    :param num_filters: Number of filters
    :param freq_max: Maximum frequency in Hz
    :param start_bin: Start bin. Default is 0
    :param bins: Number of bins. If not specified, `bins=num_filters`
    :param label: Descriptive label. Optional
    """

    def __init__(
        self,
        num_filters: int,
        freq_max: float,
        start_bin: int = 0,
        bins: int = None,
        label: str = "",
    ):
        self.freq_max = freq_max
        self.start_bin = start_bin
        self.num_filters = num_filters
        self.resize_factor = 1.0
        if bins is None:
            bins = num_filters - start_bin
        super().__init__(bins=bins, x_min=self.low_edge(0), label=label)

    def _pos_func(self, x: float | np.ndarray) -> float | np.ndarray:
        """Compute the normalized position of a given input value on the axis.

        :param x: Value(s).
        :returns: Position(s).
        """
        pos = hz_to_mel(x) / hz_to_mel(self.freq_max) * (self.num_filters + 1) - 0.5

        # compress below end point
        idx = np.logical_and(pos < 1.0, pos >= -0.5)
        pos[idx] = 1.0 - (1.0 - pos[idx]) / 1.5
        pos[pos < -0.5] += 0.5

        # compress above end point
        idx = np.logical_and(pos > self.num_filters - 1, pos < self.num_filters + 0.5)
        pos[idx] = self.num_filters - 1 + (pos[idx] - (self.num_filters - 1)) / 1.5
        pos[pos > self.num_filters + 0.5] -= 0.5

        pos -= self.start_bin

        pos *= self.resize_factor

        return pos

    def bin(
        self, x: float | np.ndarray, truncate: bool = False, closed_right: bool = False
    ) -> int | np.ndarray:
        """Get bin number corresponding to a given value.

        By default bins are closed on the left and open on the
        right, i.e., [a,b). Use the argument `closed_right` to
        reverse this.

        If the value lies outside the axis range, a negative
        bin number or a bin number above N-1 will be returned.
        This behaviour can be changed using the argument 'truncate'.

        :param x: The axis value(s).
        :param truncate: Return 0 if x is below the lower axis boundary
            and N-1 if x is above the upper boundary. Default is False.
        :param closed_right: If False, bin is closed on the left and open on the
            right. If True, bin is open on the left and closed on the right. Default is False.
        :returns: Bin number(s).
        """
        b = bin_number(
            x,
            pos_func=self._pos_func,
            bins=self.bins,
            truncate=truncate,
            closed_right=closed_right,
        )
        return b

    def low_edge(self, b: int | np.ndarray) -> float | np.ndarray:
        """Get the lower-edge value of a given bin.

        :param b: Bin number(s).
        :returns: Lower-edge bin value(s).
        """
        if isinstance(b, list):
            b = np.array(b)

        b_ = b / self.resize_factor + self.start_bin

        # stretch first and last bin to cover the full range [0,freq_max]
        b_ = np.where(np.logical_and(b_ > 0, b_ < self.num_filters), b_ + 0.5, b_)
        b_ = np.where(b_ >= self.num_filters, b_ + 1.0, b_)

        x = mel_to_hz(b_ * hz_to_mel(self.freq_max) / (self.num_filters + 1))
        return x

    def resize(self, bins):
        """Resize the axis.

        This operation changes the number of bins, but preserves the axis range.

        :param bins: Number of bins.
        """
        self.resize_factor *= bins / self.bins
        self.bins = bins

    def cut(
        self, x_min: float = None, x_max: float = None, bins: int = None
    ) -> Tuple[int, int]:
        """Cut the axis by specifing either a minimum and a maximum value,
        or by specifying a minimum value and the axis length (as an integer
        number of bins).

        At both ends of the axis, the bins containing the cut values are
        included.

        :param x_min: Position of lower cut. Defaults to the axis' lower limit.
        :param x_max: Position of upper cut.
        :param bins: Cut length, given as a integer number of bins. When `bins` is
            specified, the argument `x_max` is ignored.
        :returns: Lower and upper bin number of the cut.
        """
        b_min, b_max = super().cut(x_min, x_max, bins)
        self.start_bin += b_min
        return b_min, b_max
