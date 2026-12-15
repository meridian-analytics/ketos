import os
import pandas as pd
import numpy as np


def get_annotations(
    annot_table: pd.DataFrame,
    filepath: str | list[str],
    start: float | list[float],
    end: float | list[float],
    channel: int | list[int] = 0,
) -> pd.DataFrame:
    """Get the annotations that overlap temporally with a specified selection window
    or set of selection windows.

    The annotation table must be provided in the standard Ketos format,

    .. csv-table::
        :header:  Name, Definition, Required

        annot_id, Unique annotation identifier, Yes
        filename, Audio file name, Yes
        label, Integer classification label, Yes
        channel, The channel number in case of stereo data, No
        start, Annotation start time in seconds from the beginning of the audio file, Yes
        end, Annotation end time in seconds from the beginning of the audio file, Yes
        freq_min, Lower frequency bound in Hz, No
        freq_max, Upper frequency bound in Hz, No

    Additional columns may be included if desired.

    .. tip::

        Seting the `filename` column as the primary index of the input table will
        generally ensure faster execution.

    .. tip::

        If a single annotation spans multiple files, enter each file as a
        separate row in the table using the same identifier (`annot_id`).

    :param filepath: Path to the audio file(s).
    :param start: Selection start time(s) in seconds from the beginning of the audio file.
    :param end: Selection end time(s) in seconds from the beginning of the audio file.
    :param channel: Audio channel(s), in case of stereo data.

    :returns: A data frame with the following columns,

        .. csv-table::
            :header:  Name, Definition, Required

            annot_id, Unique annotation identifier, Yes
            label, Integer classification label, Yes
            start, Start time in seconds from the beginning of the audio segment, Yes
            end, End time in seconds from the beginning of the audio segment, Yes
            freq_min, Lower frequency bound in Hz, No
            freq_max, Upper frequency bound in Hz, No

        as well as any custom columns present in the input table.
    """
    # check if table is indexed by filename
    indexed_by_filename = annot_table.index.names[0] == "filename"

    # input validation
    required_cols = ["annot_id", "label"]
    if not indexed_by_filename:
        required_cols += ["filename"]

    for col in required_cols:
        assert (
            col in annot_table.columns.values
        ), f"Required column `{col}` missing in annotation table."

    # add channel column with default value, if not provided
    if "channel" not in annot_table.columns.values:
        annot_table["channel"] = 0

    # transform inputs to lists
    if isinstance(filepath, str):
        filepath = [filepath]
        start = [start]
        end = [end]

    if isinstance(channel, int):
        channel = [channel for _ in filepath]

    dfs = []
    for i in range(len(filepath)):

        # filter on filename
        filename = os.path.basename(filepath[i])
        if indexed_by_filename:
            df = annot_table.loc[[filename]]
        else:
            df = annot_table[annot_table.filename == filename]

        # filter on channel
        df = df[df.channel == channel[i]]

        # filter on start and end times
        df = df[(df.start < end[i]) & (df.end > start[i])]

        # subtract window start time
        df.start -= start[i]
        df.end -= start[i]

        # do not allow start/end times to extend beyond the window
        df.start = np.maximum(df.start, 0)
        df.end = np.minimum(df.end, df.start + end[i] - start[i])

        dfs.append(df)

    # concat
    df = pd.concat(dfs)

    # reset index and drop columns
    df = df.reset_index(drop=True)
    cols = ["channel"]
    if "filename" in df.columns.values:
        cols += ["filename"]

    df = df.drop(columns=cols)

    return df


class KetosAnnotator:
    """Class for managing annotations.

    May be used for adding annotations to audio segments loaded
    with the :class:`ketos.audio.load.load.AudioLoader` class.

    The annotation table must be provided in the standard Ketos format,

    .. csv-table::
        :header:  Name, Definition, Required

        annot_id, Unique annotation identifier, Yes
        label, Integer classification label, Yes
        filename, Audio file name, Yes
        channel, The channel number in case of stereo data, No
        start, Annotation start time in seconds from the beginning of the audio file, Yes
        end, Annotation end time in seconds from the beginning of the audio file, Yes
        freq_min, Lower frequency bound in Hz, No
        freq_max, Upper frequency bound in Hz, No

    Additional columns may be included if desired.

    .. tip::

        If a single annotation spans multiple files, enter each file as a
        separate row in the table, but use the same identifier, `annot_id`.

    Examples:

        >>> # Create a simple annotation table with three annotations, where the
        >>> # the last annotation spans two audio files.
        >>> import pandas as pd
        >>> annot_tbl = pd.DataFrame({
        ...     "annot_id": [0, 1, 2, 2],
        ...     "label": [0, 1, 0, 0],
        ...     "filename": ["a.flac", "a.flac", "a.flac", "b.flac"],
        ...     "start": [10.0, 20.0, 59.0, 0.0],
        ...     "end": [14.5, 22.0, 60.0, 4.0],
        ... })
        >>>
        >>> # Create an instance of KetosAnnotator
        >>> from ketos.audio.annotation import KetosAnnotator
        >>> ka = KetosAnnotator(annot_tbl)
        >>>
        >>> # Get annotations overlapping with the selection window [12.0, 30.0] in the first audio file.
        >>> annots = ka("a.flac", 12, 30)
        >>> print(annots)
        [{'annot_id': 0, 'label': 0, 'start': 0.0, 'end': 2.5}, {'annot_id': 1, 'label': 1, 'start': 8.0, 'end': 10.0}]
        >>>
        >>> # Get annotations overlapping with the selection window [55.0, 60.0] in the first audio file
        >>> # and [1.0, 10.0] in the second file.
        >>> annots = ka(["a.flac", "b.flac"], [55, 1], [60, 10])
        >>> print(annots)
        [{'annot_id': 2, 'label': 0, 'start': 4.0, 'end': 5.0}, {'annot_id': 2, 'label': 0, 'start': 0.0, 'end': 3.0}]
    """

    def __init__(self, annot_table):
        self.tbl = annot_table.set_index("filename")

    def __call__(
        self,
        filepath: str | list[str],
        start: float | list[float],
        end: float | list[float],
        channel: int | list[int] = 0,
        **_,
    ) -> list[dict]:
        """Get the annotations that overlap temporally with the specified selection window.

        .. note::

            The `start` and `end` times returned by this method do not have the same meaning
            as the `start` and `end` times in the annotation table provided at initialisation.
            The former are measured relative to the beginning of the selection window whereas
            the later are relative to the beginning of the audio file.

        :param filepath: Path to the audio file(s).
        :param start: Selection start time(s) in seconds from the beginning of the audio file.
        :param end: Selection end time(s) in seconds from the beginning of the audio file.
        :param channel: Audio channel(s), in case of stereo data.
        :returns: List of annotations, each formatted as a dictionary with the keys,

            .. csv-table::
                :header:  Name, Definition, Required

                annot_id, Unique annotation identifier, Yes
                label, Integer classification label, Yes
                start, Start time in seconds from the beginning of the audio segment, Yes
                end, End time in seconds from the beginning of the audio segment, Yes
                freq_min, Lower frequency bound in Hz, No
                freq_max, Upper frequency bound in Hz, No

            as well as any custom columns present in the annotation table provided a initialisation.
        """
        df = get_annotations(
            self.tbl, filepath=filepath, start=start, end=end, channel=channel
        )
        return df.to_dict("records")
