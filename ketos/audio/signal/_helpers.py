from typing import Any


def _get_attr_value(key: str, value: Any, attrs: dict) -> int:
    """Helper function for obtaining non-null attribute values.
    :param value: Value.
    :param key: Key.
    :param attrs: Attributes dictionary.
    :returns: The value.
    :raises AssertionError: If the samplerate is not specified.
    """
    if value is None:
        assert_msg = f"`{key}` must be specified, as positional or keyword argument, or using the `attrs` dict argument"
        assert attrs is not None and key in attrs, assert_msg

        value = attrs[key]

    return value
