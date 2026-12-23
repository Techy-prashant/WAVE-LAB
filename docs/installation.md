# Installation & Environment Setup

WAVE-LAB requires **Python 3.11 or newer** (`numpy`, `scipy`, `matplotlib`, with `pytest` and `jupyterlab` for development and notebooks).

## Standard Virtual Environment Setup

```bash
git clone https://github.com/Techy-prashant/WAVE-LAB.git
cd WAVE-LAB

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"

pytest
```

## Alternative Setup Using `uv`

```bash
git clone https://github.com/Techy-prashant/WAVE-LAB.git
cd WAVE-LAB

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

pytest
```
