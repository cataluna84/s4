.PHONY: autoformat lint dev lib torchtext cu126 pt260

.ONESHELL:

autoformat:
	black src/ checkpoints/ models/
	isort --atomic src/ checkpoints/ models/
	docformatter --in-place --recursive src checkpoints models

lint:
	isort -c src/ checkpoints/ models/
	black src/ checkpoints/ models/ --check
	flake8 src/ checkpoints/ models/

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
