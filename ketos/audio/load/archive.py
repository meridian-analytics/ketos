import os
import tarfile
import warnings
import shutil
from ketos.utils import user_format_warning


class ArchiveManager:
    """Class for extracting files from a `.tar` file.

    Use the method :meth:`ketos.audio.load.archive.ArchiveManager.extract` to extract one or
    several files from the .tar file to a temporary directory.

    Every time a file extraction request is submitted, the contents of the temporary directory
    are updated as follows:

     * Requested files *not* already present in the directory are extracted.
     * Requested files already present in the directory are left untouched.
     * Files present in the directory that are not part of the request are removed.

    At any given time, the location of the temporary directory and the paths of the files stored
    within the directory can be accessed via the attributes `extract_dir` and `extracted_files`.

    :param tar_path: Path to the `.tar` file.
    :param extract_dir: Path to the directory where the extracted files are temporarily stored.
        The directory is automatically created. If a directory already exists at the specified
        path, all its contents will be deleted. By default, audio files are extracted to the
        folder `kt-tmp` within the current working directory.
    :ivar tar: tar object.
    :ivar tar_path: Path to the `.tar` file
    :ivar extract_dir: Path to the directory where the extracted files are temporarily stored.
    :ivar extracted_files: Relative paths to the currently extracted files.
    """

    def __init__(self, tar_path: str, extract_dir: str = "kt-tmp"):
        self.tar_path: str = tar_path
        self.tar: tarfile.TarFile = tarfile.open(tar_path)
        self.extract_dir: str = extract_dir
        self.extracted_files: list[str] = []
        self.close()

    def _extract_files(self, paths: list[str]):
        """Helper function for extracting files.

        Issues a UserWarning if a file does not exist at the specified
        path within the tar archive.

        :param paths: Relative paths to the files to be extracted from within the tar archive
        """
        for path in paths:
            try:
                self.tar.extract(member=path, path=self.extract_dir)
                self.extracted_files.append(path)
            except KeyError as e:
                warnings.formatwarning = user_format_warning
                warnings.warn(f"{path} not found in {self.tar_path}")

    def _remove_files(self, paths: list[str]):
        """Helper function for removing files from the extraction directory.

        :param paths: Relative paths to the files to be removed
        """
        for path in paths:
            dst = os.path.join(self.extract_dir, path)
            os.remove(dst)
            self.extracted_files.remove(path)

    def extract(self, paths: str | list[str]):
        """Update the files in the extraction directory.

        Every time this method is called, the contents of the temporary directory
        are updated as follows:

            * Requested files *not* already present in the directory are extracted.
            * Requested files already present in the directory are left untouched.
            * Files present in the directory that are not part of the request are removed.

        :param paths: Relative path(s) of the files within the tar archive that we want to
            be available in the extraction directory
        """
        if isinstance(paths, str):
            paths = [paths]

        paths_extract = [path for path in paths if path not in self.extracted_files]
        paths_remove = [path for path in self.extracted_files if path not in paths]
        self._extract_files(paths_extract)
        self._remove_files(paths_remove)

    def close(self):
        """Remove the extraction directory and its contents"""
        if os.path.exists(self.extract_dir):
            shutil.rmtree(self.extract_dir)
