"""Common plotting and result metadata; no network access is needed."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / '.cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42})


def save_figure(fig, name):
    folder = ROOT / 'figures'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(folder / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_result(name, result, model):
    folder = ROOT / 'results'
    folder.mkdir(exist_ok=True)
    result['environment_sha256'] = hashlib.sha256(
        json.dumps(model['c'], sort_keys=True).encode()).hexdigest()
    result['numpy_version'] = np.__version__
    result['settings'] = json.loads((ROOT / 'algorithm_settings.json').read_text())
    (folder / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')


def settings():
    return json.loads((ROOT / 'algorithm_settings.json').read_text())
