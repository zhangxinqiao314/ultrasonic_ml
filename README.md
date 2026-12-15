# Ultrasonic ML

Qathering code and notebooks for ultrasonic analysis.

Documentation [here](https://zhangxinqiao314.github.io/ultrasonic_ml/).

## Installation

In command line:

Recommendation: install anaconda and create a new environment in command line. Change to this new environment for working in notebooks and installing requiements.
```
conda create --name ultrasound
conda activate ultrasound
```

Clone repo:
```
git clone -b hdf5_format https://github.com/changbatterygroup/ultrasonic_ml.git
```

Install requirements:
```
pip install -r requirements.txt
```

Before attempting to import ultrasonic_ml packages in python, add to paths:
```python
import sys
sys.path.append('<path_to_repo>/ultrasonic_ml/src/')

from ultrasonic_ml.viz import ...
```

You can follow along with examples in the Notebooks folder

## Repository Structure:

```
ultrasonic_ml/
|
|-- README.md
|-- .gitignore
|
|-- requirements.txt
|
|-- Notebooks/ (examples, also shown in the sphinx documentation)
|   |-- index.rst (lists the folders shown in the documentation)
|   |-- gpu_tutorial.ipynb
|   |-- SAM_examples/
|   |   |-- index.rst (outline what you want to display for sphinx documentation)
|   |   |-- notebooks and affiliated docs
|   |   ...
|   |
|   |-- swept_parameter_examples/
|   |   |-- index.rst
|   |   |-- notebooks and affiliated docs
|   |   ...
|   |
|   |-- toy_tmm_modeling/
|   |   |-- index.rst
|   |   |-- notebooks and affiliated docs
|   |   ...
|
|-- src/ (add to path and import pkgs as shown below)
|   |-- __init__.py
|   |-- ultrasonic_ml/
|   |   |-- __init__.py
|   |   |-- utils.py (profiling, print_h5_schema, JSON encoding, ...)
|   |   |-- data/
|   |   |   |-- sqlite_datasets.py (AcousticSQlite: reads one acquisition SQLite file)
|   |   |   |-- acoustic_datasets.py (AcousticDatabase and experiment types: SQLite files -> one HDF5 file, analysis)
|   |   |   |-- pressure_datasets.py (PressureDataset: pressure logger exports, matched to acoustic times)
|   |   |-- models/ (transfer matrix models and fitting)
|   |   |-- viz/
|   |   |   |-- acoustic_viewers.py (interactive HoloViz viewers of the HDF5 files)
|
|-- docs/ (sphinx documentation- updating instructions on bottom)
|   |-- build/ (Don't edit)
|   |   |-- html/
|   |   |   |-- index.html (open this to look at documentation)
|   |   |   |   ...
|   |   |   ...
|   |
|   |-- requirements.txt (packages needed to build the documentation)
|   |-- source/
|   |   |-- conf.py (configuration file for building and loading modules)
|   |   |-- index.rst (structure of the documentation page, includes this README)
|   |   |-- data_structure.md (SQLite and HDF5 structure, classes, adding an experiment type)
|   |   |-- api_reference.rst (API pages generated from the docstrings)
|   |   |-- examples/ (symlink to Notebooks folder, recreated by conf.py if missing)
|   |   |   ...
|
```
* before using in python, add the repo to path lists
```python
import sys
sys.path.append('~/.../ultrasonic_ml/src/')

from ultrasonic_ml.viz import ...
```

## SQLite -> HDF5 for faster analysis and visualization

One or more SQLite acquisition files (e.g. every scan of a multi scan, or several sweeps) are combined into a single HDF5 file,
with one dataset per quantity of shape `(W, R, *inner, T)`: channels, records, experiment specific axes (`(X, Z)` for scans), time.
Analysis results (preprocessing, alignment, ToF, FFT, CWT, ...) are written to the same file and can be explored with the interactive viewers.

```python
from ultrasonic_ml.data.acoustic_datasets import AcousticScanDatabase

db = AcousticScanDatabase(parent_folder='<folder>', h5_name='scan.h5',
                          sqlite_paths=['scan_0.sqlite3', 'scan_1.sqlite3'])   # (W, 2, X, Z, T)
db.sqlite_to_h5()
db.write_preprocessed_data(apply_filter=True)
db.print_schema()
```

The SQLite and HDF5 file structure, the classes, and how to add an experiment type are described on the
**Data structure and classes** page of the documentation (`docs/source/data_structure.md`).
The methods of every class are listed in the **API Reference**.

#### Maintainance:
* periodically update readme and `docs/source/data_structure.md` as the functions change
* find and write TODO for tests
* test heritability of base classes as more functions added on

#### Naming Conventions:
* These are used throughout databases. There are no hard rules, but provide structure for understanding the code
* Hook: methods meant to be overridden by child classes are marked "Hook" in their docstring
* Within class methods:
    * `__<...>__()` are magic mathods that exibit special behaviors in python
    * `_<...>()` are helper functions, meant to be called within the class only. But they can be accessed elsewhere
    * `@staticmethod` above a method means it can be accessed without initializing a class object first
    * `get_<...>` prefix usually means getting headers, metadata or small slices
    * `fetch_<...>` prefix means retrieving large chunks of actual data. 
    * `check_<...>` means checking the correct structure or shape of object, or confirming parameters before a long calculation
    * `setup_<...>` includes checking and setting up correct dataset properties and metadata
    * `fill_<...>` usually takes an index iterator, then calculates and fills the appropriate dataset at the indices
    * `write_<...>` calls `setup_<...>` then `fill_<...>` over every index
    * `view_<...>` and `img_<...>` are non-interactive matplotlib plots
* Class Names:
    * `AcousticDatabase<...>(AcousticDatabase)` inherits from the base class and adds general methods for `<...>` analysis. For example, CWT.
    * `Acoustic<...>Database(AcousticDatabase)` inherits from the base class and describes one SQLite file of experiment type `<...>`. For example, `AcousticScanDatabase` for a 2D scan
    * `Acoustic<...>Viewer(AcousticViewer)` is the interactive viewer for experiment type `<...>`


## Sphinx documentation
- `cd ...` to the root page of the repo. The following are run from command line:
- Install the docs requirements ONCE: 
    ```
    pip install -r docs/requirements.txt
    ```
- Build from the repo root without overwriting existing documentation formatting files: 
    ```
    sphinx-build -M html docs/source/ docs/build/
    ``` 
    or navigate inside docs and use the `make` command 
    ```
    cd docs/
    make html 
    ```   
  - Full clean rebuild, if pages look stale:
    ```
    rm -rf docs/build && sphinx-build -M html docs/source docs/build
    ```
- To autogenerate documentation html while editing, navigate inside `docs/` folder and run autobuilder:
    ```
    cd docs/
    sphinx-autobuild source build/html
    ```
- viewing: 
  - The documentation home page is inside the folder `docs/build/html/index.html`.
  - open the file directly with the little magnifying glass option at the top of you after you install [reStructuredText Extension Pack in VS Code](vscode:extension/lextudio.restructuredtext-pack) and [Live Preview](vscode:extension/ms-vscode.live-server)
  - Or serve it in a browser. This works over SSH / VS Code Remote too. Forward port 8000, then open http://localhost:8000
      ```
    python -m http.server 8000 -d docs/build/html
    ```

# Misc Notes (for me):
- The API pages (`docs/source/api/`) are regenerated from the numpy-style docstrings on every build. Search the source for `#TODO: fill documentation` for docstrings that still need checking.
- Notebooks are shown with their saved outputs (not re-run). Add a notebook or markdown file to the docs by listing it in its folder's `index.rst`; new folders are added to `Notebooks/index.rst`. A notebook needs a markdown title cell (`# Title`) to be linked.


