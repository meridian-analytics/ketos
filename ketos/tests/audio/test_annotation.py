import pandas as pd
from ketos.audio.annotation import KetosAnnotator


def test_ketos_annotator():
    # create a simple annotation table
    annot_tbl = pd.DataFrame(
        {
            "annot_id": [0, 1, 2, 2],
            "label": [0, 1, 0, 0],
            "filename": ["a.flac", "a.flac", "a.flac", "b.flac"],
            "start": [10.0, 20.0, 59.0, 0.0],
            "end": [14.5, 22.0, 60.0, 4.0],
        }
    )

    # Create an instance of KetosAnnotator
    ka = KetosAnnotator(annot_tbl)

    # Get annotations overlapping with the selection window [12.0, 30.0] in the first audio file.
    annots = ka("a.flac", 12, 30)
    assert annots == [
        {"annot_id": 0, "label": 0, "start": 0.0, "end": 2.5},
        {"annot_id": 1, "label": 1, "start": 8.0, "end": 10.0},
    ]

    # Get annotations overlapping with the selection window [55.0, 60.0] in the first audio file
    # and [1.0, 10.0] in the second file.
    annots = ka(["a.flac", "b.flac"], [55, 1], [60, 10])
    assert annots == [
        {"annot_id": 2, "label": 0, "start": 4.0, "end": 5.0},
        {"annot_id": 2, "label": 0, "start": 0.0, "end": 3.0},
    ]
