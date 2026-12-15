import tables as tb
import numpy as np

def generate_annotation_table_description(include_freq: bool = True) -> tb.IsDescription:
    """
    Dynamically generate an AnnotationTable description.

    Args:
        include_freq: bool (default=True)
            If True, include `freq_min` and `freq_max` fields in the table.

    Returns:
        tables.IsDescription
            A class representing the table description with the following fields:
            - `data_index`: UInt32  
              Foreign key referencing the representation row id (`RepresentationTable.id`).
            - `annotation_id`: UInt32  
              Optional grouping identifier to tie multiple annotation rows that belong
              to the same logical annotation (for instance, annotations spanning multiple files).
            - `start`: Float32  
              Start position of the annotation *relative to the representation window*.
              Units should match the representation (e.g., seconds or frame index).
            - `end`: Float32  
              End position (same units as `start`). Conventionally `end >= start`.
            - `id`: UInt32  
              Primary key for this table (unique per annotation row).
            - `label`: UInt8  
              Categorical label id.
            - `freq_min`: UInt32, optional  
              Lower frequency bound (Hz). Only present if `include_freq=True`.
            - `freq_max`: UInt32, optional  
              Upper frequency bound (Hz). Only present if `include_freq=True`.
    """
    cols = {
        "data_index": tb.UInt32Col(),  # FK to RepresentationTable.id
        "annotation_id": tb.UInt32Col(),
        "start": tb.Float32Col(),
        "end": tb.Float32Col(),
        "id": tb.UInt32Col(),
        "label": tb.UInt8Col(),
    }

    if include_freq:
        cols["freq_min"] = tb.UInt32Col()
        cols["freq_max"] = tb.UInt32Col()

    return type("AnnotationTable", (tb.IsDescription,), cols)

def generate_table_description(
    data_shape: tuple,  
    representation_name: str = 'representation_data',
    inline_label: bool = True
) -> tb.IsDescription:
    """
    Returns a PyTables table description class with the shape inferred from
    a given data sample.

    Args:
        data_shape: tuple of int
            The shape of the representation data (e.g., (128, 256)).
        representation_name: str 
            Name of the data field in the table (default: 'representation_data').
        inline_label: bool
            If True (default), a `label` field (UInt8) and an `annotation_id` field (UInt32) will be included with the table.  
            If False, the `label` and the `annot` fields will not be included; labels must be stored in the annotation table.

    Returns:
        tables.IsDescription
            A class representing the table description with the following fields:
            - `filename`: A string field to store the name of the file associated with the data.
            - `start`: A float field to store the start time (or other temporal reference) of the data relative the to the file.
            - `id`: An unsigned integer field to store a unique identifier for the data entry.
            - `label`: An unsigned 8-bit integer field to store a label or category for the data.
            - `annotation_id`: An unsigned 32-bit integer field to store the ID of the annotation. This is useful for grouping multiple rows that belong to the same logical annotation.
            - `representation_name`: A float32 array field with the shape inferred from `data_sample`, to store the actual data.
    
    Examples:
        >>> sample = np.random.rand(4, 4)
        >>> description = generate_table_description(sample.shape)
        >>> issubclass(description, tb.IsDescription)
        True
    """    
    # Build columns dict dynamically
    cols = {
        "id":                tb.UInt64Col(),
        "filename":          tb.StringCol(256),
        "start":             tb.Float32Col(),
        representation_name: tb.Float32Col(shape=data_shape),
    }
    if inline_label:
        cols["label"] = tb.UInt8Col()
        cols["annotation_id"] = tb.UInt32Col()
    
    # Dynamically create a new IsDescription class
    return type("RepresentationTable", (tb.IsDescription,), cols)

def insert_representation_row(
    table: tb.Table,
    filename: str,
    start: float,
    representation_data: np.ndarray,
    representation_name: str = "representation_data",
    label: int = None,
    annotation_id: int = None,
) -> int:
    """
    Inserts a single row of representation data into the specified PyTables table.
    
    Args:
        table: tables.Table
            The PyTables table to which the row will be added.
        filename: str
            The name of the file associated with the data.
        start: float
            The start time (or other temporal reference) of the data.
        representation_data: numpy.ndarray
            The representation data as a numpy array.
        representation_name: str
            The field name of the representation in the table (default: "representation_data").
        label: int, optional
            A categorical label ID for the data.
        annotation_id: int, optional
            A grouping identifier to tie multiple rows together.
    
    Returns:
        The ID of the newly created representation row.
    """
    if representation_name not in table.colnames:
        raise KeyError(f"Column '{representation_name}' not found in table schema.")
    
    row = table.row
    row['filename'] = filename
    row['start'] = start
    row['id'] = table.nrows
    row[representation_name] = representation_data.astype(np.float32)

    # Conditionally add fields if they exist in the table schema
    if 'label' in table.colnames and label is not None:
        row['label'] = label
    if 'annotation_id' in table.colnames and annotation_id is not None:
        row['annotation_id'] = annotation_id

    row.append()
    table.flush()
    return table.nrows - 1

def insert_annotation_row(
    table: tb.Table,
    data_index: int,
    annotation_id: int,
    start: float,
    end: float,
    label: int,
    freq_min: int = None,
    freq_max: int = None,
) -> None:
    """
    Inserts a single row of annotation data into the specified PyTables table.
    
    Args:
        table: tables.Table
            The PyTables table to which the row will be added.
        data_index: int
            A foreign key referencing the representation row ID.
        annotation_id: int
            A grouping identifier to tie multiple annotation rows together.
        start: float
            Start position of the annotation *relative to the representation window*.
        end: float
            End position (same units as `start`).
        label: int
            A categorical label ID.
        freq_min: int, optional
            The lower frequency bound (Hz).
        freq_max: int, optional
            The upper frequency bound (Hz).
    """
    row = table.row
    row['data_index'] = data_index
    row['annotation_id'] = annotation_id
    row['start'] = start
    row['end'] = end
    row['id'] = table.nrows
    row['label'] = label

    if "freq_min" in table.colnames and freq_min is not None:
        row["freq_min"] = freq_min
    if "freq_max" in table.colnames and freq_max is not None:
        row["freq_max"] = freq_max

    row.append()
    table.flush()

def create_table(
    h5file: tb.File, 
    path: str, 
    table_description: tb.IsDescription,
    table_name: str = 'data'
) -> tb.Table:
    """
    Creates or retrieves a table within a given group path in an HDF5 file.
    
    Args:
        h5file: tables.File
            The open HDF5 file object.
        path: str
            The group path where the table should be located (e.g., "/train/fw").
        table_description: dict or tables.IsDescription
            The PyTables description of the table structure.
        table_name: str
            The name of the table to create or retrieve (Default is 'data').
    
    Returns:
        tables.Table
            The table object created or retrieved.
    
    Examples:
        >>> with tb.open_file('test_file.h5', mode='w') as h5file:
        ...     table_description = get_representation_table_description_from_data(np.random.rand(128, 256), representation_name='representation_data')
        ...     table = create_table(h5file, '/', table_description, 'test_table')
        ...     isinstance(table, tb.Table) # doctest: +SKIP
        True
    """
    # Define the filters
    filters = tb.Filters(complevel=1, complib='zlib', shuffle=True, fletcher32=True)

    
    full_path = f"{path}/{table_name}"  # Combine path and table name for creation

    # Create or get the table within the final group
    if not h5file.__contains__(full_path):
        # Create the table. 'createparents' will automatically create the parent groups if they do not yet exist
        table = h5file.create_table(path, table_name, table_description, filters=filters, chunkshape=(5,), createparents=True)
    else:
        table = h5file.get_node(full_path)
    
    return table

def save_attributes(node: tb.Leaf, attributes: dict[str, any]) -> None:
    """
    Save attributes to the given HDF5 leaf node.

    Args:
        node: tables.Leaf
            The PyTables leaf node (e.g., table or array) where the attributes will be saved.
        attributes: dict
            A dictionary of attributes to save, where keys are attribute names and values are attribute values.

    Examples:
        >>> with tb.open_file('test_file.h5', mode='w') as h5file:
        ...     array = h5file.create_array('/', 'test_array', obj=[1, 2, 3])
        ...     save_attributes(array, {'attribute1': 'value1', 'attribute2': 123})
        ...     array.attrs.attribute1 == 'value1' and array.attrs.attribute2 == 123 # doctest: +SKIP
        True
    """
    for key, value in attributes.items():
        node.attrs[key] = value