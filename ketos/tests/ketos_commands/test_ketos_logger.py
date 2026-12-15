import pytest
import tempfile
from ketos.ketos_commands.ketos_logger import KetosLogger 

@pytest.fixture
def temp_logger():
    with tempfile.TemporaryDirectory() as tmpdirname:
        logger = KetosLogger(logger_name="test_logger", log_path=f"{tmpdirname}/ketos.log")
        yield logger

def test_ketos_logger_info(caplog, temp_logger):
    """
    Test to ensure that an INFO level message is properly logged by the KetosLogger.
    """
     
    # Use the logger from the fixture
    logger = temp_logger

    # Action: Log a message
    test_message = "This is a test log message"
    logger.info(test_message)

    # Assertion: Check if the logged message is captured
    assert test_message in caplog.text

def test_ketos_logger_error(caplog, temp_logger):
    """
    Test to ensure that an ERROR level message is properly logged by the KetosLogger.
    """

    # Use the logger from the fixture
    logger = temp_logger

    # Action: Log an error message
    test_message = "This is a test error message"
    logger.error(test_message)

    # Assertion: Check if the logged error message is captured
    assert test_message in caplog.text

def test_ketos_logger_exception(caplog, temp_logger):
    """
    Test to ensure that an exception is properly logged by the KetosLogger.
    """

    # Use the logger from the fixture
    logger = temp_logger

    # Action: Log an exception message
    test_message = "This is a test exception message"
    try:
        raise ValueError(test_message)
    except ValueError:
        logger.exception(test_message)

    # Assertion: Check if the logged exception message is captured
    assert test_message in caplog.text