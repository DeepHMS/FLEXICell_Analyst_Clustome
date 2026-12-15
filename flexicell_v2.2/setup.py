# Builds the archived ClustOme v1.0 desktop app (Windows, Python 3.8).
# Install the requirements first, ideally in a separate environment:
#   pip install cx_Freeze PyQt5 PyQtWebEngine plotly pandas numpy umap-learn scipy matplotlib scikit-learn anndata numba
# Then run:
#   python setup.py build

from cx_Freeze import setup, Executable
import sys
import os
from PyQt5.QtCore import QLibraryInfo

# Define the base for the executable
base = None
if sys.platform == "win32":
    base = "Win32GUI"

# Define the name of the Python script
executables = [Executable("Clustering_GUI.py", base=base)]

# List of imported packages from your Python script
packages = [
    "idna", "os", "sys", "plotly", "pandas", "numpy",
    "umap", "scipy", "matplotlib", "sklearn", "PyQt5", "numba"
]

# Get the Qt library path
qt_lib_path = QLibraryInfo.location(QLibraryInfo.LibrariesPath)
qt_plugins_path = QLibraryInfo.location(QLibraryInfo.PluginsPath)

# Print paths for debugging
print(f"Qt Library Path: {qt_lib_path}")
print(f"Qt Plugins Path: {qt_plugins_path}")

# Options for the build
options = {
    'build_exe': {
        'packages': packages,
        'include_files': [
            (qt_plugins_path, "plugins"),
        ],
        'excludes': ['tkinter', 'PyQt5.QtQml'],
        'include_msvcr': True,
        'zip_include_packages': ['PyQt5'],
    },
}

# Setup configuration
setup(
    name="ClusteringApplication",
    version="1.0",
    description="A GUI for clustering and dimensionality reduction analysis",
    options=options,
    executables=executables
)
