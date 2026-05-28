ROOT := $(abspath .)
LOCAL_JULIA := $(firstword $(wildcard $(HOME)/.julia/juliaup/julia-*/bin/julia))
LOCAL_JULIA_DEPOT := $(ROOT)/.julia_depot
JULIA_BIN ?= $(if $(LOCAL_JULIA),$(LOCAL_JULIA),julia)
JULIA_THREADS ?= auto
JULIA_DEPOT_PATH ?= $(LOCAL_JULIA_DEPOT):
JULIAUP_DEPOT_PATH ?= $(LOCAL_JULIA_DEPOT)
XDG_CONFIG_HOME ?= $(ROOT)/.julia_config
JULIA := env JULIA_DEPOT_PATH=$(JULIA_DEPOT_PATH) JULIAUP_DEPOT_PATH=$(JULIAUP_DEPOT_PATH) XDG_CONFIG_HOME=$(XDG_CONFIG_HOME) $(JULIA_BIN) --project=$(ROOT) --threads $(JULIA_THREADS)

.PHONY: bootstrap wizard run resume validate summary llm-run llm-resume llm-validate llm-summary llm-monitor test

bootstrap:
	mkdir -p $(LOCAL_JULIA_DEPOT) $(XDG_CONFIG_HOME) output manifests
	$(JULIA) -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); println("Julia environment ready at $(ROOT)")'

wizard:
	mkdir -p manifests output
	$(JULIA) $(ROOT)/bin/runner.jl wizard

run:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/experiment.toml is required" && exit 1)
	$(JULIA) $(ROOT)/bin/runner.jl run --manifest $(MANIFEST)

resume:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/experiment.toml is required" && exit 1)
	$(JULIA) $(ROOT)/bin/runner.jl resume --manifest $(MANIFEST)

validate:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/experiment.toml is required" && exit 1)
	$(JULIA) $(ROOT)/bin/runner.jl validate --manifest $(MANIFEST)

summary:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/experiment.toml is required" && exit 1)
	$(JULIA) $(ROOT)/bin/runner.jl summary --manifest $(MANIFEST)

llm-run:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/llm_experiment.toml is required" && exit 1)
	uv run python $(ROOT)/bin/llm_runner.py run --manifest $(MANIFEST)

llm-resume:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/llm_experiment.toml is required" && exit 1)
	uv run python $(ROOT)/bin/llm_runner.py resume --manifest $(MANIFEST)

llm-validate:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/llm_experiment.toml is required" && exit 1)
	uv run python $(ROOT)/bin/llm_runner.py validate --manifest $(MANIFEST)

llm-summary:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/llm_experiment.toml is required" && exit 1)
	uv run python $(ROOT)/bin/llm_runner.py summary --manifest $(MANIFEST)

llm-monitor:
	@test -n "$(MANIFEST)" || (echo "MANIFEST=path/to/llm_experiment.toml is required" && exit 1)
	uv run python $(ROOT)/bin/llm_runner.py monitor --manifest $(MANIFEST)

test:
	$(JULIA) $(ROOT)/test/runtests.jl
