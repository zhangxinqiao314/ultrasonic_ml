# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
#
# Build from the repository root:
#   sphinx-build -M html docs/source docs/build
# or with live reload, from inside docs/:
#   sphinx-autobuild source build/html

import os
import sys
import shutil
from pathlib import Path

DOCS_SOURCE = Path(__file__).resolve().parent
REPO_ROOT = DOCS_SOURCE.parents[1]

# make `import ultrasonic_ml` work without installing the package
sys.path.insert(0, str(REPO_ROOT / 'src'))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'ultrasonic_ml'
copyright = '2026, Xinqiao Zhang'
author = 'Xinqiao Zhang'
release = '0.1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.mathjax',
    'myst_nb',                  # notebooks (.ipynb) and markdown (.md); includes myst_parser
]

exclude_patterns = ['**/.ipynb_checkpoints', '**/.env', '**/.DS_Store',
                    'examples/gradient/temp_sensor_test.ipynb']    # no markdown title cell yet; Sphinx needs one to link it

# DOCS_SKIP_NOTEBOOKS=1 builds the API reference only (fallback in .github/workflows/docs.yml if the notebooks fail)
SKIP_NOTEBOOKS = os.environ.get('DOCS_SKIP_NOTEBOOKS', '') not in ('', '0')
if SKIP_NOTEBOOKS: exclude_patterns.append('examples/**')

# -- API documentation (autodoc / autosummary / napoleon) --------------------

autosummary_generate = True     # write the API stub pages into source/api/ on every build
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = True        # 'Attributes' sections as field lists, so dataclass fields are not documented twice

autodoc_default_options = {
    'members': True,
    'undoc-members': True,
    'show-inheritance': True,
}
autodoc_member_order = 'bysource'   # keep the section order of the source files (Database, Parameters, ...)
autodoc_typehints = 'description'   # show type hints in the parameter list instead of the signature
add_module_names = False            # `AcousticDatabase` instead of `ultrasonic_ml.data.acoustic_datasets.AcousticDatabase`

# Imports that are not needed to read the docstrings, and are not installed everywhere.
# Mocked modules are replaced by dummies, so the modules that import them can still be documented.
autodoc_mock_imports = [
    'pickleJar',    # ultrasonicTesting repo (gradient_helpers, data/datasets.py)
    'czt',          # models/tmm_np.py
    'sklearn',      # gradient_helpers.py, data/datasets.py
    'ipywidgets',   # gradient_helpers.py
    'plotly',       # gradient_helpers.py
    'torch',        # models/tmm.py, models/tmm_fitter.py, data/datasets.py. Large install, not needed for the docs
    'src',          # data/datasets.py uses the legacy `from src.utils import ...`
]

# -- Notebooks and markdown (myst-nb) ----------------------------------------

nb_execution_mode = 'off'   # render the saved outputs. "auto" or "cache" to re-run notebooks on build
nb_execution_raise_on_error = False     # if execution is turned on, a failing notebook only warns
nb_execution_allow_errors = True        # and cells that raise keep their error output
myst_enable_extensions = ['dollarmath', 'amsmath']
myst_heading_anchors = 3
# holoviews / bokeh / widget outputs have no static rendering; myst-nb falls back to the next mime type
suppress_warnings = ['mystnb.unknown_mime_type',
                     'myst.header']     # README.md skips heading levels (renders fine on GitHub)

# -- HTML output -------------------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'classic'
html_theme_options = {
    "sidebarwidth": "20%",
    "body_max_width": "none",  # Default is "800px"
    }
html_title = 'ultrasonic_ml'


# -- Build hooks -------------------------------------------------------------

def remove_api_dir(app, config):
    '''Delete the generated API stubs so autosummary rebuilds them (picks up renamed or removed functions).'''
    api_dir = Path(app.srcdir) / 'api'
    if api_dir.exists(): shutil.rmtree(api_dir)


def link_examples(app, config):
    '''Make source/examples a symlink to the repository's Notebooks folder (Sphinx only reads files inside srcdir).'''
    link = Path(app.srcdir) / 'examples'
    target = REPO_ROOT / 'Notebooks'
    if link.resolve() == target.resolve(): return
    if link.is_symlink(): link.unlink()   # stale link (e.g. to a renamed folder)
    elif link.exists(): raise RuntimeError(f'{link} exists and is not a symlink to {target}')
    os.symlink(os.path.relpath(REPO_ROOT / 'Notebooks', app.srcdir), link, target_is_directory=True)


def setup(app):
    app.connect('config-inited', remove_api_dir)
    app.connect('config-inited', link_examples)
