import numpy as np
import tables as tb
import pytest
from ketos.data_handling.hdf5_interface import generate_table_description, generate_annotation_table_description, insert_annotation_row, insert_representation_row, save_attributes, create_table

######################## generate_table_description function ########################

def test_generate_table_description_returns_class():
    """Test that the function returns a class that is a subclass of `tb.IsDescription`."""
    shape = (128, 256)
    description = generate_table_description(shape, 'representation_data')
    assert issubclass(description, tb.IsDescription), "The returned description is not a subclass of `tb.IsDescription`"

def test_generate_table_description_has_correct_shape():
    """Test that the `representation_data` field in the returned class has the correct shape."""
    shape = (128, 256)
    description = generate_table_description(shape, 'representation_data')
    assert 'representation_data' in description.columns, "The `representation_data` field is missing"
    assert description.columns['representation_data'].shape == shape, (
        f"Expected shape {shape}, but got {description.columns['representation_data'].shape}"
    )

def test_generate_table_description_field_types():
    """Test that the field types match the expected PyTables column types."""
    shape = (64, 128)
    description = generate_table_description(shape, 'representation_data')
    
    assert isinstance(description.columns['filename'], tb.StringCol), "The `filename` field is not a tb.StringCol"
    assert isinstance(description.columns['start'], tb.Float32Col), "The `start` field is not a tb.Float32Col"
    assert isinstance(description.columns['id'], tb.UInt64Col), "The `id` field is not a tb.UInt64Col"
    assert isinstance(description.columns['label'], tb.UInt8Col), "The `label` field is not a tb.UInt8Col"
    assert isinstance(description.columns['representation_data'], tb.Float32Col), "The `'representation_data'` field is not a tb.Float32Col"

@pytest.mark.parametrize("shape", [
    (1, 1),
    (10, 20),
    (128, 256, 3),
    (5,),
])
def test_generate_table_description_varied_shapes(shape):
    """Test that various input shapes are correctly reflected in the table schema."""
    description = generate_table_description(shape, 'representation_data')
    assert description.columns['representation_data'].shape == shape, (
        f"The shape of the `representation_data` field does not match {shape}"
    )

def test_generate_table_description_inline_label_false():
    """Test that `label` and `annotation_id` fields are omitted when inline_label=False."""
    shape = (64, 128)
    description = generate_table_description(shape, 'representation_data', inline_label=False)

    assert 'label' not in description.columns, "Label field should not be present when inline_label=False"
    assert 'annotation_id' not in description.columns, "annotation_id field should not be present when inline_label=False"

def test_generate_table_description_custom_representation_name():
    """Test that a custom representation field name is correctly applied."""
    shape = (32, 32)
    field_name = 'spectrogram_data'
    description = generate_table_description(shape, representation_name=field_name)

    assert field_name in description.columns, "Custom representation field name is missing"
    assert description.columns[field_name].shape == shape, "Custom representation field shape mismatch"

def test_generate_table_description_expected_fields_present():
    """Ensure that all default fields are present when inline_label=True."""
    shape = (16, 16)
    description = generate_table_description(shape)

    expected_fields = {'id', 'filename', 'start', 'representation_data', 'label', 'annotation_id'}
    assert expected_fields.issubset(description.columns.keys()), (
        f"Missing expected fields: {expected_fields - set(description.columns.keys())}"
    )

def test_generate_table_description_allows_table_creation(tmp_path):
    """Test creating a PyTables table using the generated description."""
    # Note that we are testing just the ability to create a table, not the later create functions.
    shape = (4, 4)
    description = generate_table_description(shape)

    filepath = tmp_path / "test_table.h5"
    with tb.open_file(filepath, mode="w") as h5:
        table = h5.create_table("/", "test_table", description)
        row = table.row
        row['id'] = 1
        row['filename'] = "test.wav"
        row['start'] = 0.0
        row['representation_data'] = np.zeros(shape, dtype=np.float32)
        row['label'] = 1
        row['annotation_id'] = 42
        row.append()
        table.flush()

        assert table.nrows == 1, "Row was not successfully inserted into the table"

######################## generate_annotation_table_description function ########################

def test_generate_annotation_table_description_returns_class():
    """Test that the function returns a class that is a subclass of `tb.IsDescription`."""
    description = generate_annotation_table_description()
    assert issubclass(description, tb.IsDescription), "Returned description is not a subclass of tb.IsDescription"

def test_annotation_table_default_fields_present():
    """Test that all expected fields are present when include_freq=True."""
    description = generate_annotation_table_description(include_freq=True)

    expected_fields = {
        "data_index", "annotation_id", "start", "end", "id", "label", "freq_min", "freq_max"
    }
    assert expected_fields.issubset(description.columns.keys()), (
        f"Missing expected fields: {expected_fields - set(description.columns.keys())}"
    )

def test_annotation_table_field_types():
    """Test that all fields have the expected PyTables types when include_freq=True."""
    description = generate_annotation_table_description(include_freq=True)
    cols = description.columns

    assert isinstance(cols["data_index"], tb.UInt32Col), "data_index should be UInt32Col"
    assert isinstance(cols["annotation_id"], tb.UInt32Col), "annotation_id should be UInt32Col"
    assert isinstance(cols["start"], tb.Float32Col), "start should be Float32Col"
    assert isinstance(cols["end"], tb.Float32Col), "end should be Float32Col"
    assert isinstance(cols["id"], tb.UInt32Col), "id should be UInt32Col"
    assert isinstance(cols["label"], tb.UInt8Col), "label should be UInt8Col"
    assert isinstance(cols["freq_min"], tb.UInt32Col), "freq_min should be UInt32Col"
    assert isinstance(cols["freq_max"], tb.UInt32Col), "freq_max should be UInt32Col"

def test_annotation_table_without_freq_fields():
    """Test that freq_min and freq_max are omitted when include_freq=False."""
    description = generate_annotation_table_description(include_freq=False)

    assert "freq_min" not in description.columns, "freq_min should not be present when include_freq=False"
    assert "freq_max" not in description.columns, "freq_max should not be present when include_freq=False"

    expected_fields = {"data_index", "annotation_id", "start", "end", "id", "label"}
    assert expected_fields.issubset(description.columns.keys()), (
        f"Missing expected fields: {expected_fields - set(description.columns.keys())}"
    )

def test_annotation_table_field_order_default():
    """Test that the field order is as expected when include_freq=True."""
    description = generate_annotation_table_description(include_freq=True)
    expected_order = [
        "data_index", "annotation_id", "start", "end", "id", "label", "freq_min", "freq_max"
    ]
    assert list(description.columns.keys()) == expected_order, "Field order is not as expected"

def test_annotation_table_field_order_without_freq():
    """Test field order when frequency columns are excluded."""
    description = generate_annotation_table_description(include_freq=False)
    expected_order = ["data_index", "annotation_id", "start", "end", "id", "label"]
    assert list(description.columns.keys()) == expected_order, "Field order is not as expected when include_freq=False"

def test_annotation_table_allows_table_creation(tmp_path):
    """Test that a PyTables table can be created and written to using the generated description."""
    description = generate_annotation_table_description()

    filepath = tmp_path / "test_annot_table.h5"
    with tb.open_file(filepath, mode="w") as h5:
        table = h5.create_table("/", "annotations", description)
        row = table.row
        row["data_index"] = 123
        row["annotation_id"] = 42
        row["start"] = 1.23
        row["end"] = 2.34
        row["id"] = 99
        row["label"] = 1
        row["freq_min"] = 1000
        row["freq_max"] = 5000
        row.append()
        table.flush()

        assert table.nrows == 1, "Row insertion into annotation table failed"

def test_annotation_table_allows_creation_without_freq(tmp_path):
    """Test table creation when frequency fields are disabled."""
    description = generate_annotation_table_description(include_freq=False)

    filepath = tmp_path / "test_annot_table_nofreq.h5"
    with tb.open_file(filepath, mode="w") as h5:
        table = h5.create_table("/", "annotations", description)
        row = table.row
        row["data_index"] = 123
        row["annotation_id"] = 42
        row["start"] = 0.0
        row["end"] = 1.0
        row["id"] = 99
        row["label"] = 2
        row.append()
        table.flush()

        assert table.nrows == 1, "Row insertion without freq fields failed"

######################## insert_representation_row function ########################

@pytest.fixture
def sample_table(tmp_path):
    """Fixture to create a temporary HDF5 file and table for testing."""
    file_path = tmp_path / "test_file.h5"
    with tb.open_file(file_path, mode='w') as h5file:
        table_description = generate_table_description((128, 256), 'representation_data')
        table = h5file.create_table('/', 'test_table', table_description)
        yield table
        table.flush()

def test_insert_representation_row_valid_input(sample_table):
    """Test inserting a single row with valid data."""
    filename = 'example.wav'
    start = 1.0
    label = 0
    annotation_id = 42
    representation_data = np.random.rand(128, 256).astype(np.float32)

    row_id = insert_representation_row(
        sample_table, filename, start, representation_data,
        representation_name='representation_data', label=label, annotation_id=annotation_id
    )

    assert row_id == 0, "Returned row ID should be 0 for the first insertion"
    assert sample_table.nrows == 1, "Row was not inserted correctly"

    inserted_row = sample_table[0]
    assert inserted_row['filename'].decode('utf-8') == filename
    assert inserted_row['start'] == start
    assert inserted_row['id'] == 0
    assert inserted_row['label'] == label
    assert inserted_row['annotation_id'] == annotation_id
    np.testing.assert_array_almost_equal(inserted_row['representation_data'], representation_data)


def test_insert_representation_row_multiple(sample_table):
    """Test inserting multiple rows and check ID auto-increment."""
    for i in range(5):
        insert_representation_row(
            sample_table,
            filename=f"file_{i}.wav",
            start=float(i),
            representation_data=np.random.rand(128, 256).astype(np.float32),
            representation_name='representation_data',
            label=i % 2,
            annotation_id=i
        )

    assert sample_table.nrows == 5, "Not all rows were inserted"
    for i, row in enumerate(sample_table.iterrows()):
        assert row['id'] == i, f"Expected ID {i}, got {row['id']}"


def test_insert_representation_row_casts_dtype(sample_table):
    """Test that representation data is cast to float32 even if provided as int32."""
    representation_data = np.random.randint(0, 255, (128, 256), dtype=np.int32)
    insert_representation_row(
        sample_table, 'example.wav', 1.0, representation_data,
        representation_name='representation_data', label=1
    )

    inserted_row = sample_table[0]
    assert inserted_row['representation_data'].dtype == np.float32, "Representation data not cast to float32"


def test_insert_representation_row_incompatible_shape(sample_table):
    """Test that inserting data with incompatible shape raises a broadcasting error."""
    invalid_data = np.random.rand(64, 128)  # Wrong shape

    with pytest.raises((ValueError, TypeError)):
        insert_representation_row(
            sample_table, "example.wav", 1.0, invalid_data,
            representation_name='representation_data', label=1
        )


def test_insert_representation_row_empty_array(sample_table):
    """Test that inserting an empty array raises a broadcasting error."""
    empty_data = np.array([])

    with pytest.raises((ValueError, TypeError)):
        insert_representation_row(
            sample_table, "example.wav", 1.0, empty_data,
            representation_name='representation_data', label=1
        )


def test_insert_representation_row_without_label_or_annot(tmp_path):
    """Test inserting into a table that does NOT have label or annotation_id fields."""
    # Create a table without label or annotation_id fields
    file_path = tmp_path / "test_file_nolabel.h5"
    with tb.open_file(file_path, mode='w') as h5file:
        table_description = generate_table_description((128, 256), inline_label=False)
        table = h5file.create_table('/', 'test_table', table_description)

        # Should work without error even if label/annotation_id are passed
        row_id = insert_representation_row(
            table, 'nolabel.wav', 0.0, np.random.rand(128, 256).astype(np.float32)
        )

        assert row_id == 0
        row = table[0]
        assert row['filename'].decode('utf-8') == 'nolabel.wav'
        assert 'label' not in table.colnames
        assert 'annotation_id' not in table.colnames

######################## insert_annotation_row function ########################

@pytest.fixture
def annotation_table_with_freq(tmp_path):
    """Fixture: Create a temporary HDF5 file with an annotation table that includes frequency columns."""
    file_path = tmp_path / "test_annotations_with_freq.h5"
    with tb.open_file(file_path, mode="w") as h5file:
        desc = generate_annotation_table_description(include_freq=True)
        table = h5file.create_table("/", "annotations", desc)
        yield table
        table.flush()

@pytest.fixture
def annotation_table_without_freq(tmp_path):
    """Fixture: Create a temporary HDF5 file with an annotation table that does NOT include frequency columns."""
    file_path = tmp_path / "test_annotations_no_freq.h5"
    with tb.open_file(file_path, mode="w") as h5file:
        desc = generate_annotation_table_description(include_freq=False)
        table = h5file.create_table("/", "annotations", desc)
        yield table
        table.flush()


def test_insert_annotation_row_valid_with_freq(annotation_table_with_freq):
    """Test inserting a single annotation row into a table with frequency columns."""
    table = annotation_table_with_freq
    insert_annotation_row(
        table,
        data_index=0,
        annotation_id=100,
        start=0.5,
        end=2.5,
        label=1,
        freq_min=1000,
        freq_max=5000,
    )

    assert table.nrows == 1, "Row was not inserted"
    row = table[0]

    assert row['data_index'] == 0
    assert row['annotation_id'] == 100
    assert row['start'] == 0.5
    assert row['end'] == 2.5
    assert row['id'] == 0
    assert row['label'] == 1
    assert row['freq_min'] == 1000
    assert row['freq_max'] == 5000


def test_insert_annotation_row_valid_without_freq(annotation_table_without_freq):
    """Test inserting a row into a table without frequency columns."""
    table = annotation_table_without_freq
    insert_annotation_row(
        table,
        data_index=10,
        annotation_id=200,
        start=1.0,
        end=3.0,
        label=2
    )

    assert table.nrows == 1
    row = table[0]
    assert row['data_index'] == 10
    assert row['annotation_id'] == 200
    assert row['start'] == 1.0
    assert row['end'] == 3.0
    assert row['id'] == 0
    assert row['label'] == 2

    # Ensure freq columns are absent
    assert 'freq_min' not in table.colnames
    assert 'freq_max' not in table.colnames


def test_insert_annotation_row_id_increments(annotation_table_with_freq):
    """Test that IDs auto-increment when multiple rows are inserted."""
    table = annotation_table_with_freq
    for i in range(5):
        insert_annotation_row(
            table,
            data_index=i,
            annotation_id=100 + i,
            start=0.0,
            end=1.0,
            label=i,
            freq_min=100,
            freq_max=200
        )

    assert table.nrows == 5
    for i, row in enumerate(table.iterrows()):
        assert row['id'] == i, f"Expected ID {i}, got {row['id']}"


def test_insert_annotation_row_none_freq(annotation_table_with_freq):
    """Test that None values are allowed for freq_min and freq_max."""
    table = annotation_table_with_freq
    insert_annotation_row(
        table,
        data_index=0,
        annotation_id=300,
        start=2.0,
        end=4.0,
        label=5,
        freq_min=None,
        freq_max=None
    )

    row = table[0]
    # PyTables stores None as 0 for numeric fields
    assert row['freq_min'] == 0
    assert row['freq_max'] == 0


def test_insert_annotation_row_invalid_type(annotation_table_with_freq):
    """Test that inserting invalid types raises a TypeError or ValueError."""
    table = annotation_table_with_freq
    with pytest.raises((TypeError, ValueError)):
        insert_annotation_row(
            table,
            data_index="invalid",  # should be int
            annotation_id=1,
            start=0.0,
            end=1.0,
            label=0,
            freq_min=100,
            freq_max=200
        )


def test_insert_annotation_row_multiple_rows(annotation_table_with_freq):
    """Test inserting multiple rows and verify all fields for each row."""
    table = annotation_table_with_freq

    for i in range(3):
        insert_annotation_row(
            table,
            data_index=i,
            annotation_id=10 + i,
            start=0.1 * i,
            end=0.1 * i + 1.0,
            label=i,
            freq_min=100 * i,
            freq_max=200 * i
        )

    assert table.nrows == 3
    for i, row in enumerate(table.iterrows()):
        assert row['data_index'] == i
        assert row['annotation_id'] == 10 + i
        assert row['start'] == pytest.approx(0.1 * i)
        assert row['end'] == pytest.approx(0.1 * i + 1.0)
        assert row['label'] == i
        assert row['freq_min'] == 100 * i
        assert row['freq_max'] == 200 * i

######################## create_table function ########################

@pytest.fixture
def h5file_fixture(tmp_path):
    """Fixture to create a temporary HDF5 file."""
    file_path = tmp_path / "test_file.h5"
    with tb.open_file(file_path, mode='w') as h5file:
        yield h5file


def test_create_table_creates_new_table(h5file_fixture):
    """Test that a new table is created when it doesn't already exist."""
    h5file = h5file_fixture
    table_description = generate_table_description((128, 256), 'representation_data')
    path = "/group"
    table_name = "test_table"

    table = create_table(h5file, path, table_description, table_name=table_name)

    # Verify the table is created and has the correct name
    assert isinstance(table, tb.Table), "The returned object should be a PyTables Table"
    assert table.name == table_name, "The table should have the specified name"
    assert h5file.__contains__(f"{path}/{table_name}"), "The table should exist in the HDF5 file"
    assert table.filters.complevel == 1, "Compression level should be set to 1"
    assert table.filters.complib == "zlib", "Compression library should be zlib"
    assert table.filters.fletcher32, "Fletcher32 checksum should be enabled"
    assert table.filters.shuffle, "Shuffle filter should be enabled"

def test_create_table_retrieves_existing_table(h5file_fixture):
    """Test that an existing table is retrieved instead of creating a new one."""
    h5file = h5file_fixture
    table_description = generate_table_description((128, 256), 'representation_data')
    path = "/group"
    table_name = "test_table"

    first_table = create_table(h5file, path, table_description, table_name=table_name)
    retrieved_table = create_table(h5file, path, table_description, table_name=table_name)

    assert isinstance(retrieved_table, tb.Table), "The returned object should be a PyTables Table"
    assert retrieved_table._v_pathname == first_table._v_pathname, "Retrieved table should be the same object"
    assert retrieved_table.nrows == first_table.nrows, "Row counts should match for the same table"

def test_create_table_creates_parent_groups(h5file_fixture):
    """Test that parent groups are automatically created if they do not exist."""
    h5file = h5file_fixture
    table_description = generate_table_description((128, 256), 'representation_data')
    path = "/group/subgroup"
    table_name = "test_table"

    table = create_table(h5file, path, table_description, table_name=table_name)

    # Verify the parent group and table are created
    assert h5file.__contains__(path), "The parent group should be created"
    assert h5file.__contains__(f"{path}/{table_name}"), "The table should exist in the HDF5 file"
    assert isinstance(table, tb.Table)

def test_create_table_with_invalid_path(h5file_fixture):
    """Test behavior when an invalid path is provided."""
    h5file = h5file_fixture
    table_description = generate_table_description((128, 256), 'representation_data')
    path = "invalid_group"  # Not a valid group path (missing leading '/')
    table_name = "test_table"

    with pytest.raises(NameError, match="must start with a slash"):
        create_table(h5file, path, table_description, table_name=table_name)

def test_create_table_with_custom_name(h5file_fixture):
    """Test that a table with a custom name is correctly created and retrieved."""
    h5file = h5file_fixture
    table_description = generate_table_description((128, 256), 'representation_data')
    path = "/group"
    custom_name = "custom_table_name"

    table = create_table(h5file, path, table_description, table_name=custom_name)
    assert table.name == custom_name
    assert h5file.__contains__(f"{path}/{custom_name}")

def test_create_table_invalid_description_type(h5file_fixture):
    """Test that passing an invalid table description type raises a TypeError."""
    h5file = h5file_fixture
    invalid_description = "not_a_description"
    path = "/group"
    table_name = "test_table"

    with pytest.raises(TypeError):
        create_table(h5file, path, invalid_description, table_name=table_name)
######################## save_attributes function ########################

@pytest.fixture
def h5file_and_array(tmp_path):
    """Fixture to create a temporary HDF5 file and array for testing."""
    file_path = tmp_path / "test_file.h5"
    with tb.open_file(file_path, mode='w') as h5file:
        array = h5file.create_array('/', 'test_array', obj=[1, 2, 3])
        yield array


def test_save_attributes_valid(h5file_and_array):
    """Test saving valid attributes to an HDF5 leaf node."""
    array = h5file_and_array
    attributes = {
        'attribute1': 'value1',
        'attribute2': 123,
        'attribute3': [1, 2, 3],
        'attribute4': 3.14
    }

    save_attributes(array, attributes)

    # Verify the attributes are correctly saved
    for key, value in attributes.items():
        assert array.attrs[key] == value, f"The attribute '{key}' should have the value '{value}'"


def test_save_attributes_empty_dict(h5file_and_array):
    """Test saving an empty dictionary of attributes."""
    array = h5file_and_array
    save_attributes(array, {})

    # Verify no attributes are added
    assert len(array.attrs._f_list()) == 0, "No attributes should be saved for an empty dictionary"


def test_save_attributes_overwrite_existing(h5file_and_array):
    """Test overwriting existing attributes on a leaf node."""
    array = h5file_and_array
    save_attributes(array, {'attribute1': 'initial_value'})
    save_attributes(array, {'attribute1': 'new_value'})

    assert array.attrs['attribute1'] == 'new_value', "The attribute should be overwritten with the new value"


def test_save_attributes_invalid_key(h5file_and_array):
    """Test behavior when using an invalid key."""
    array = h5file_and_array
    attributes = {123: 'value1'}  # Invalid key (not a string)

    with pytest.raises(TypeError, match="object name is not a string"):
        save_attributes(array, attributes)

def test_save_attributes_persist_after_reopen(tmp_path):
    """Test that saved attributes persist after the HDF5 file is closed and reopened."""
    file_path = tmp_path / "test_file.h5"

    # Write attributes
    with tb.open_file(file_path, mode='w') as h5file:
        array = h5file.create_array('/', 'test_array', obj=[1, 2, 3])
        save_attributes(array, {'key': 'value', 'num': 42})

    # Reopen and verify
    with tb.open_file(file_path, mode='r') as h5file:
        array = h5file.get_node('/test_array')
        assert array.attrs['key'] == 'value'
        assert array.attrs['num'] == 42
