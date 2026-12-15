import os
import pandas as pd
import numpy as np
import tarfile
from .load import get_duration
from .archive import ArchiveManager
import ketos.data_handling.data_handling as dh


class SelectionTableIterator:
    """Class for iterating over entries in a selection table.

    The selection table must have the standard Ketos format.
    The required and optional columns are,

    .. csv-table::
        :header:  Name, Definition, Required

        sel_id, Unique selection identifier, Yes
        filepath, Path to the audio file (relative or absolute), Yes
        start, Selection start time in seconds from the beginning of the audio file, Yes
        end, Selection end time in seconds from the beginning of the audio file, Yes
        channel, Which channel should be used in case of stereo data, No
        label, Integer classification label, No

    Additional *attribute* columns may be included if desired.

    Here is a short example,

    .. csv-table::
        :header:  sel_id, filepath, start, end

        0, /home/user/data/file1.flac, 1.0, 4.0
        1, /home/user/data/file2.flac, 58.0, 60.0
        1, /home/user/data/file3.flac, 0.0, 1.0
        2, /home/user/data/file3.flac, 10.2, 11.4

    A single selection can span multiple audio files. In the above example, the
    second selection (with ID 1) includes the last 2.0 s of the `file2.flac` and
    the first 1.0 s of `file3.flac`.

    :param selection_table: The selection table.
    :param data_dir: Path to the top folder containing the audio files, or a `.tar` archive file.
    :param include_attrs: If True, load data from all attribute columns in the selection table. Default is False.
    :param attrs: Specify the names of the attribute columns that you wish to load data from.
        Overwrites `include_attrs` if specified. If None, all columns will be loaded provided that
        `include_attrs=True`.
    :param extract_dir: Temporary directory for storing audio files extracted from a tar archive file.
            Only relevant if `data_dir` points to a `.tar` file. The directory will be automatically
            created. If a directory already exists at the specified path, all its contents will be
            deleted. By default, audio files are extracted to the folder `kt-tmp` within the current
            working directory. Note that this folder must be deleted manually when it is no longer needed.

    Examples:
        >>> # Create an example selection table
        >>> import pandas as pd
        >>> data = [
        ...     (0, "data/file1.flac", 1.0, 4.0, 1, "Very clear NARW upcall"),
        ...     (1, "data/file2.flac", 58.0, 60.0, 0, "Probably a whale watching boat"),
        ...     (1, "data/file3.flac", 0.0, 1.0, None, None),
        ...     (2, "data/file3.flac", 10.2, 11.4, 2, "Faint beluga call"),
        ... ]
        >>> df = pd.DataFrame(data, columns=["sel_id","filepath","start","end","label","comment"])
        >>>
        >>> # Specify the path to the data directory (relative to which the file paths are given in selection table)
        >>> data_dir = "/home/user"
        >>>
        >>> # Initialize the selection table iterator
        >>> from ketos.audio.load.selection import SelectionTableIterator
        >>> sti = SelectionTableIterator(df, data_dir, include_attrs=True)
        >>>
        >>> # Get the first selection window
        >>> idx, sel = next(sti)
        >>> print(idx)
        0
        >>> print(sel)
        {'channel': 0, 'label': 1, 'metadata': {'comment': 'Very clear NARW upcall'}, 'start': [1.0], 'end': [4.0], 'filepath': ['/home/user/data/file1.flac']}
        >>>
        >>> # Get the second selection window
        >>> idx, sel = next(sti)
        >>> print(idx)
        1
        >>> print(sel)
        {'channel': 0, 'label': 0, 'metadata': {'comment': 'Probably a whale watching boat'}, 'start': [58.0, 0.0], 'end': [60.0, 1.0], 'filepath': ['/home/user/data/file2.flac', '/home/user/data/file3.flac']}
        >>>
        >>> # Note that the dict can be passed to the `from_audiofile` classmethod of the Waveform and Spectrogram classes, like so
        >>> from ketos.audio.waveform import Waveform
        >>> wf = Waveform.from_audiofile(**sel)  # doctest: +SKIP
    """

    def __init__(
        self,
        selection_table: pd.DataFrame,
        data_dir: str = "",
        include_attrs: bool = False,
        attrs: list[str] = None,
        extract_dir: str = "kt-tmp",
    ):
        # attributes
        self.data_dir: str = data_dir
        self.tar: ArchiveManager = None
        self.sel: pd.DataFrame = selection_table
        self.counter: int = 0
        self.sel_ids: list[int] = []
        self.attrs: list[str] = []

        # rename: filename -> filepath (ensures compatibility with korus v0.2)
        # TODO: remove this in future ketos version
        if "filename" in self.sel.columns.values:
            self.sel = self.sel.rename(columns={"filename": "filepath"})

        # check that required columns are present
        required_cols = ["sel_id", "filepath", "start", "end"]
        for col in required_cols:
            assert_msg = f"Column `{col}` missing in selection table"
            assert col in self.sel.columns.values, assert_msg

        # folder or tar archive
        if os.path.isfile(data_dir) and tarfile.is_tarfile(data_dir):
            self.tar = ArchiveManager(data_dir, extract_dir)
            self.data_dir = self.tar.extract_dir

        else:
            self.tar = None
            self.data_dir = data_dir

        # additional 'attribute' columns to be included
        all_attrs = list(self.sel.columns.values)
        for col in required_cols:
            if col in all_attrs:
                all_attrs.remove(col)

        if attrs is not None:
            for col in attrs:
                if col not in all_attrs:
                    attrs.remove(col)

            self.attrs = attrs

        elif include_attrs:
            self.attrs = all_attrs

        else:
            self.attrs = []

        # unique selection IDs
        self.sel_ids = self.sel.sel_id.unique()

        # set index for faster look-up
        self.sel = self.sel.set_index(["sel_id", "filepath"])

        # reset
        self.reset()

    def __len__(self) -> int:
        return len(self.sel_ids)

    def __iter__(self):
        self.reset()
        return self

    def __next__(self) -> dict:
        """Get the next selection window.

        Returns the selection index and a dict with keys `filepath`, `start`, `end`, `channel`, `label`, and `metadata`.

        All *attribute* columns specified at initialisation are nested under the `metadata` key except for
        `channel` and `label` which have their own keys. If a selection spans multiple files, only the
        attributes of the first file are included.

        :returns: The selection index and data.
        """
        if self.counter >= len(self):
            raise StopIteration

        idx, s = self.get_selection(self.counter)

        if self.tar is not None:
            self.tar.extract(s["filepath"])

        self.counter += 1
        return idx, s

    def reset(self):
        """Resets the selection generator to the beginning of the selection table."""
        self.counter = 0
        if self.tar is not None:
            self.tar.close()

    def get_selection(self, n):
        """Get the n-th selection window.

        Returns the selection index and a dict with keys `filepath`, `start`, `end`, `channel`, `label`, and `metadata`.

        All *attribute* columns specified at initialisation are nested under the `metadata` key except for
        `channel` and `label` which have their own keys. If a selection spans multiple files, only the attributes
        of the first file are included.

        :param n: The position (0,1,2,...) of the desired selection.
        :returns: The selection index and data.
        """
        # get index and data in the form of a dict
        idx = self.sel_ids[n]
        data = self.sel.loc[idx].to_dict()

        # re-format the data
        s = {"channel": 0, "label": None, "metadata": {}}
        for k, v in data.items():
            values = list(v.values())
            if k in ["start", "end"]:
                s[k] = values
            elif k in ["channel", "label"]:
                v0 = values[0]
                s[k] = int(v0) if isinstance(v0, float) else v0
            else:
                s["metadata"][k] = values[0]

        # extract the filepaths, and prepend the top directory path
        filepath = list(data[list(data.keys())[0]].keys())
        filepath = [os.path.join(self.data_dir, x) for x in filepath]

        # add paths to the return dict
        s.update({"filepath": filepath})

        return idx, s


class WindowSlider:
    """Generates selection windows of fixed duration with successive windows displaced by a fixed amount.

    .. note::

        The current implementation does not allow selection windows to span multiple audio files. It also
        does not support loading data from tar archives. These feature could be added in the future given
        sufficient interest from Ketos users.

    :param duration: Window size in seconds.
    :param step: Separation between consecutive windows in seconds. If None, the step size equals the window size.
    :param data_dir: Path to the data directory containing the audio files. If None is specified, the current directory will be used.
    :param ext: File extension(s) for the file search. Default is WAV and FLAC. Case insensitive.
    :param channel: Which channel should be used in case of stereo data (0,1,2,...).
    :param rel_path: Relative path to a single audio file or a list of audio files, all within the the data directory.
        Use this argument to restrict the set of audio files from which data is loaded.
    :param pad: If true (default), the last selection is allowed to extend beyond the endpoint of the audio file.
        If false, only selections fully within the audio file are returned.

    Examples:
        >>> # Specify the path to the data directory
        >>> data_dir = "ketos/tests/assets/wav_files/"
        >>>
        >>> # Initialize the window slider with window size of 1.0s and step size of 0.2s
        >>> from ketos.audio.load.selection import WindowSlider
        >>> slider = WindowSlider(1.0, 0.2, data_dir)
        >>>
        >>> # Get the first selection window
        >>> idx, sel = next(slider)
        >>> print(idx)
        0
        >>> print(sel)
        {'filepath': 'ketos/tests/assets/wav_files/subf/w3.wav', 'start': 0, 'end': 1.0, 'channel': 0}
        >>>
        >>> # Get the second selection window
        >>> idx, sel = next(slider)
        >>> print(idx)
        1
        >>> print(sel)
        {'filepath': 'ketos/tests/assets/wav_files/subf/w3.wav', 'start': 0.2, 'end': 1.2, 'channel': 0}
        >>>
        >>> # Note that the dict can be passed to the `from_audiofile` classmethod of the Waveform and Spectrogram classes, like so
        >>> from ketos.audio.waveform import Waveform
        >>> wf = Waveform.from_audiofile(**sel)  # doctest: +SKIP
    """

    def __init__(
        self,
        duration: float,
        step: float = None,
        data_dir: str = None,
        ext: str | list[str] = ["wav", "flac"],
        channel: int = 0,
        rel_path: str | list[str] = None,
        pad: bool = True,
    ):
        self.duration: float = duration
        self.step: float = duration if step is None else step
        self.channel: int = channel
        self.sel_idx: int = 0

        if isinstance(ext, str):
            ext = [ext]

        if data_dir is None:
            data_dir = os.getcwd()

        if rel_path is None:
            self.data_dir = data_dir

            # get all the audio files in the folder, including subfolders
            self.paths = dh.find_files(
                path=data_dir,
                ext=ext,
                return_path=True,
                search_subdirs=True,
            )

            assert len(self.paths) > 0, f"No audio files found in {data_dir}"

        else:
            if isinstance(rel_path, str):
                full_path = os.path.join(data_dir, rel_path)

                msg = f"Audio file not found: {full_path}"
                assert os.path.exists(full_path), msg

                self.data_dir = os.path.dirname(full_path)
                self.paths = [os.path.basename(full_path)]
            else:
                assert isinstance(rel_path, list), "rel_path must be str or list[str]"
                self.data_dir = data_dir
                self.paths = rel_path

        # get file durations
        self.file_durations = [
            get_duration(os.path.join(self.data_dir, path)) for path in self.paths
        ]
        self.file_durations = np.array(self.file_durations)

        # discard any files with 0 second duration
        self.paths = np.array(self.paths)[self.file_durations > 0].tolist()
        self.file_durations = self.file_durations[self.file_durations > 0]

        # obtain file durations and compute number of selections per file
        self.num_sel = np.maximum(
            (self.file_durations - self.duration) / self.step + 1, 1
        )
        if pad:
            self.num_sel = np.ceil(np.around(self.num_sel, decimals=6)).astype(int)
        else:
            self.num_sel = np.floor(np.around(self.num_sel, decimals=6)).astype(int)

        self.reset()

    def __len__(self) -> int:
        return np.sum(self.num_sel)

    def __iter__(self):
        self.reset()
        return self

    def __next__(self) -> dict:
        """Get the next selection window.

        Returns the selection index and a dict with keys `filepath`, `start`, `end`, `channel`.

        :returns: The selection index and data.
        """
        if self.sel_idx >= len(self):
            raise StopIteration

        # selection index and data
        idx = self.sel_idx
        full_path = os.path.join(self.data_dir, self.paths[self.file_id])
        s = {
            "filepath": full_path,
            "start": self.time,
            "end": self.time + self.duration,
            "channel": self.channel,
        }

        # increment time
        self.time += self.step

        # increment selection index and selection counter
        self.sel_idx += 1
        self.sel_counter += 1

        # if last selection in current file, jump to the next file
        if self.sel_counter == self.num_sel[self.file_id]:
            self._jump_to_next_file()

        return idx, s

    def _jump_to_next_file(self):
        """Jump to next file. Increments the `file_id` attribute and resets the `sel_counter` and `time` attributes"""
        self.file_id = (self.file_id + 1) % len(self.paths)
        self.sel_counter = 0
        self.time = 0

    def reset(self):
        """Resets the selection generator to the beginning of the first file."""
        self.sel_idx = 0
        self.file_id = -1
        self._jump_to_next_file()

    def get_file_paths(self, full_path: bool = True) -> list[str]:
        """Get the paths to the audio files associated with this instance.

        :param full_path: Whether to return the full path (default) or only the filename.
        :returns: The file paths.
        """
        if full_path:
            return [os.path.join(self.data_dir, path) for path in self.paths]
        else:
            return self.paths

    def get_file_durations(self) -> list[float]:
        """Get the durations of the audio files associated with this instance.

        :returns: File durations in seconds
        """
        return self.file_durations.tolist()
