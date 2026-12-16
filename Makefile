# COLORS
GREEN  := $(shell tput -Txterm setaf 2)
YELLOW := $(shell tput -Txterm setaf 3)
WHITE  := $(shell tput -Txterm setaf 7)
RESET  := $(shell tput -Txterm sgr0)

TARGET_MAX_CHAR_NUM=20

# Variables
UV := $(shell command -v uv 2> /dev/null)
PYTHON_VERSION := 3.12.3
VENV_BIN := .venv/bin
PY := $(VENV_BIN)/python

.PHONY: all check-python-version get-python-version install sync clean help up down \
	train sweep figures all-experiments stabilized fictitious video memory dqn figures-dqn dqn-blind before-after-blind figures-blind decode-assets tensorboard

## Default action by executing `make` (install uv + sync)
all: install sync

## Check is python version of the project
check-python-version:
	@test "$$(cat .python-version)" = "$(PYTHON_VERSION)" || \
		(echo ".python-version must be $(PYTHON_VERSION)"; exit 1)

## Download & pin python version for the project
get-python-version:
	uv python install $(PYTHON_VERSION)
	uv python pin $(PYTHON_VERSION)

## Show help with `make help`
help:
	@echo ''
	@echo 'Usage:'
	@echo '  ${YELLOW}make${RESET} ${GREEN}<target>${RESET}'
	@echo ''
	@echo 'Targets:'
	@awk '/^[a-zA-Z\-\_0-9]+:/ { \
		helpMessage = match(lastLine, /^## (.*)/); \
		if (helpMessage) { \
			helpCommand = substr($$1, 0, index($$1, ":")-1); \
			helpMessage = substr(lastLine, RSTART + 3, RLENGTH); \
			printf "  ${YELLOW}%-$(TARGET_MAX_CHAR_NUM)s${RESET} ${GREEN}%s${RESET}\n", helpCommand, helpMessage; \
		} \
	} \
	{ lastLine = $$0 }' $(MAKEFILE_LIST)

## Installing uv
install:
ifdef UV
	@echo "✅ 'uv' ya está instalado en: $(UV)"
else
	@echo "📥 'uv' no fue detectado. Instalando mediante el script oficial..."
	@curl -LsSf https://astral.sh/uv/install.sh | sh
	@echo "⚠️  Nota: Si es la primera vez que instalas 'uv', es posible que necesites reiniciar tu terminal o recargar tu perfil (source ~/.zshrc o ~/.bashrc)."
endif

## Syncing project dependencies with uv
sync: get-python-version check-python-version 
	@echo "🔄 Sincronizando dependencias del proyecto con uv..."
	@if command -v uv > /dev/null; then \
		uv sync; \
	else \
		echo "❌ Error: 'uv' no está disponible en el PATH actual. Si lo acabas de instalar, ejecuta 'source ~/.zshrc' (o tu equivalente) e intenta de nuevo."; \
		exit 1; \
	fi
	@echo "🚀 Entorno virtual listo y actualizado."

## Cleaning the venv environment
clean:
	@echo "🧹 Deleting .venv..."
	@rm -rf .venv
	@echo " Cleaning .venv complete"

## Train the base game (10x10, radius 2, equal speed) and controls
train: sync
	$(PY) train.py

## Run the lever sweep (what advantage does the monster need?)
sweep: sync
	$(PY) sweep.py

## Run the stabilized protocol (alternating best-response, 10 seeds)
stabilized: sync
	$(PY) stabilized_protocol.py --seeds 10

## Fictitious play + selection by fixed controls (10 seeds)
fictitious: sync
	$(PY) fictitious_play.py --seeds 10

## Mosaic video of the 10 base equilibria (GIF + MP4 in videos/)
video: sync
	$(PY) equilibria_video.py

## Train the monster with memory (phase + previous action) + mosaic video
memory: sync
	$(PY) monster_memory.py --seeds 10 --video

## Deep Q Learning, 10 seeds without/with memory + videos
dqn: sync
	$(PY) dqn.py --seeds 10 --video --before-after

## DQN figures with seaborn (loss/reward, table comparison)
figures-dqn: sync
	$(PY) figures_dqn.py

## Deep Q Learning, fully blind (nobody observes the other), 10 seeds + video
dqn-blind: sync
	$(PY) dqn_blind.py --seeds 10 --video

## Before/after, fully blind, from checkpoints without retraining
before-after-blind: sync
	$(PY) dqn_blind.py --only-before-after

## Seaborn figure: local vision radius 2 vs total blindness by seed
figures-blind: sync
	$(PY) figures_blind.py

## Serve TensorBoard logs (loss, reward, eval) on http://localhost:6006
tensorboard: sync
	$(PY) -m tensorboard.main --logdir runs --port 6006

## Generate the post figures with seaborn from results.json
figures: sync
	$(PY) figures.py

## Full pipeline: train + sweep + figures
all-experiments: train sweep figures

## Decode figures and videos from base64 (binaries are stored as .b64 text)
decode-assets:
	@for f in figures/*.png.b64 videos/*.mp4.b64; do \
		base64 -d "$$f" > "$${f%.b64}"; \
	done
	@echo "✅ Figures and videos decoded into figures/ and videos/"
