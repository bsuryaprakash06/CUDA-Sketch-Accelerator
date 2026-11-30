import sys
from unittest.mock import MagicMock

# Provide a lightweight mock fallback for matplotlib if not installed in local test environments
if "matplotlib" not in sys.modules:
    try:
        import matplotlib
        import matplotlib.pyplot
    except ImportError:
        mpl_mock = MagicMock()
        pyplot_mock = MagicMock()
        mpl_mock.pyplot = pyplot_mock
        sys.modules["matplotlib"] = mpl_mock
        sys.modules["matplotlib.pyplot"] = pyplot_mock
