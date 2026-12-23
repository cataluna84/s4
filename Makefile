.PHONY: autoformat lint dev lib torchtext cu126 pt260 py312

.ONESHELL:

autoformat:
	black src/ checkpoints/ models/ tests/
	isort --atomic src/ checkpoints/ models/ tests/
	docformatter --in-place --recursive src checkpoints models tests

lint:
	set -e
	isort -c src/ checkpoints/ models/ tests/
	black src/ checkpoints/ models/ tests/ --check
	flake8 src/ checkpoints/ models/ tests/

dev:
	pip install -r requirements-dev.txt

lib:
	pip install -r requirements.txt

torchtext: lib
	git clone https://github.com/pytorch/text build/torchtext
	cd build/torchtext
	git submodule update --init --recursive
	python setup.py clean install

# Check the compiler separately for users building the optional CUDA kernels.
cu126:
	@nvcc --version | grep -F 'release 12.6,' || {
		echo "Expected CUDA 12.6 nvcc on PATH for building the custom kernels." >&2
		exit 1
	}

pt260:
	python -m pip --require-virtualenv install -c constraints.txt \
		--index-url https://download.pytorch.org/whl/cu126 torch torchaudio torchvision

# Keep the phase 2 interpreter separate from the system and notebook kernels.
S4_VENV ?= ../s4-cu126

py312:
	@set -eu
	if [ ! -e "$(S4_VENV)" ]; then
		if command -v python3.12 >/dev/null && python3.12 -c 'import ensurepip, venv' 2>/dev/null; then
			python3.12 -m venv "$(S4_VENV)"
		elif command -v uv >/dev/null; then
			uv venv --python 3.12 --seed "$(S4_VENV)"
		else
			echo "Install Python 3.12 with venv support or uv, then retry make py312." >&2
			exit 1
		fi
	fi
	if [ ! -f "$(S4_VENV)/pyvenv.cfg" ] || ! "$(S4_VENV)/bin/python" -c \
		'import sys; sys.exit(sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix)'; then
		echo "Expected a Python 3.12 virtual environment at $(S4_VENV). Choose another S4_VENV." >&2
		exit 1
	fi
	"$(S4_VENV)/bin/python" -m pip --version
	echo 'Activate with . "$(S4_VENV)/bin/activate"'
