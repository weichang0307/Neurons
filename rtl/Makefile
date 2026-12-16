# WM-chip RTL: unit tests of the arithmetic primitives against golden-model vectors.
#   make vectors   regenerate tables + vectors from neurons/hw (needs python3 with torch)
#   make test      build and run every primitive testbench with Verilator
#   make lint      Verilator lint of all RTL
CONDA_BIN ?= $(HOME)/miniconda3/envs/rtl/bin
VERILATOR ?= $(CONDA_BIN)/verilator
PYTHON    ?= python3
SRC   := src/wm_pkg.v $(wildcard src/mem/*.v) $(wildcard src/prim/*.v) $(wildcard src/mx/*.v) $(wildcard src/ew/*.v) $(wildcard src/seq/*.v) $(wildcard src/plan/*.v) $(wildcard src/opt/*.v) $(wildcard src/dma/*.v) $(wildcard src/core/*.v) $(wildcard src/top/*.v)
INC   := -Isrc -Isrc/include -Itb
TESTS := bitlen rshift_round srshift shift requant align tanh exp_q log16_sqrt hash32 arx32 isqrt div
VEC   := $(CURDIR)/build/vec
VFLAGS := --binary --timing --language 1364-2005 -Wno-WIDTH -Wno-TIMESCALEMOD -j 0 -MAKEFLAGS "CXX=g++ LINK=g++ AR=ar" -Wno-fatal -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM \
          $(INC) +define+VEC=\"$(VEC)\"

.PHONY: all test vectors lint clean run_mx run_core run_cmd run_seq run_opt run_trn run_ie run_sys run_a2 run_a2_smoke run_if run_sram
all: test

src/include/wm_tables.v: scripts/gen_tables.py
	$(PYTHON) scripts/gen_tables.py

vectors: src/include/wm_tables.v
	$(PYTHON) scripts/gen_prim_vectors.py
	$(PYTHON) scripts/gen_mx_vectors.py
	$(PYTHON) scripts/gen_core_prog.py
	$(PYTHON) scripts/gen_cmd_vectors.py
	$(PYTHON) scripts/gen_seq_loop.py
	$(PYTHON) scripts/gen_opt_vectors.py
	$(PYTHON) scripts/gen_train_vectors.py
	$(PYTHON) scripts/gen_ie_vectors.py
	$(PYTHON) scripts/gen_sys_vectors.py

$(VEC)/bitlen.hex:
	$(PYTHON) scripts/gen_prim_vectors.py

build/tb_%/Vtb_%: tb/prim/tb_%.v $(SRC) src/include/wm_tables.v tb/tb_util.v
	$(VERILATOR) $(VFLAGS) --top-module tb_$* -Mdir build/tb_$* $(SRC) $< > build/tb_$*.log 2>&1 || (cat build/tb_$*.log; false)

run_%: build/tb_%/Vtb_% $(VEC)/bitlen.hex
	@./build/tb_$*/Vtb_$* | grep -E "PASS|FAIL|MISMATCH|FATAL|Error"

# phases 2-3: core programs (matrix engine layers; assimilate + evolve + GRU backward step)
build/tb_prog/Vtb_prog: tb/core/tb_prog.v $(SRC) src/include/wm_tables.v tb/tb_util.v
	$(VERILATOR) $(VFLAGS) --top-module tb_prog -Mdir build/tb_prog $(SRC) $< > build/tb_prog.log 2>&1 || (cat build/tb_prog.log; false)

$(VEC)/mx_layers.hex: scripts/gen_mx_vectors.py
	$(PYTHON) scripts/gen_mx_vectors.py

$(VEC)/core_step.hex: scripts/gen_core_prog.py scripts/wmasm.py
	$(PYTHON) scripts/gen_core_prog.py

build/tb_cmd/Vtb_cmd: tb/core/tb_cmd.v $(SRC) src/include/wm_tables.v tb/tb_util.v
	$(VERILATOR) $(VFLAGS) --top-module tb_cmd -Mdir build/tb_cmd $(SRC) $< > build/tb_cmd.log 2>&1 || (cat build/tb_cmd.log; false)

$(VEC)/cmd_seq.hex: scripts/gen_cmd_vectors.py scripts/wmasm.py scripts/wmchip.py scripts/train_offsets.json
	$(PYTHON) scripts/gen_cmd_vectors.py

$(VEC)/opt_seq.hex: scripts/gen_opt_vectors.py scripts/trainer_state.py scripts/wmasm.py src/opt/wm_opt.v
	$(PYTHON) scripts/gen_opt_vectors.py

run_opt: build/tb_cmd/Vtb_cmd $(VEC)/opt_seq.hex
	@./build/tb_cmd/Vtb_cmd +prog=opt_seq | grep -E "PASS|FAIL|MISMATCH|FATAL|command|error"

# phase 6: full TRAIN (golden commands 10 and 11); trn_fwd / trn_bwd / trn_v stop after that phase (debug)
$(VEC)/trn_seq.hex: scripts/gen_train_vectors.py scripts/trainer_state.py scripts/wmasm.py scripts/wmchip.py
	$(PYTHON) scripts/gen_train_vectors.py

$(VEC)/trn_%.hex: scripts/gen_train_vectors.py scripts/trainer_state.py scripts/wmasm.py scripts/wmchip.py
	$(PYTHON) scripts/gen_train_vectors.py $*

run_trn: build/tb_cmd/Vtb_cmd $(VEC)/trn_seq.hex
	@./build/tb_cmd/Vtb_cmd +prog=trn_seq | grep -E "PASS|FAIL|MISMATCH|FATAL|command|error"

run_trn_%: build/tb_cmd/Vtb_cmd $(VEC)/trn_%.hex
	@./build/tb_cmd/Vtb_cmd +prog=trn_$* | grep -E "PASS|FAIL|MISMATCH|FATAL|command|error"

run_cmd: build/tb_cmd/Vtb_cmd $(VEC)/cmd_seq.hex
	@./build/tb_cmd/Vtb_cmd +prog=cmd_seq | grep -E "PASS|FAIL|MISMATCH|FATAL|command|error"

$(VEC)/seq_loop.hex: scripts/gen_seq_loop.py scripts/wmasm.py
	$(PYTHON) scripts/gen_seq_loop.py

run_seq: build/tb_cmd/Vtb_cmd $(VEC)/seq_loop.hex
	@./build/tb_cmd/Vtb_cmd +prog=seq_loop | grep -E "PASS|FAIL|MISMATCH|FATAL|error"

run_mx: build/tb_prog/Vtb_prog $(VEC)/mx_layers.hex
	@./build/tb_prog/Vtb_prog +prog=mx_layers | grep -E "PASS|FAIL|MISMATCH|FATAL|operations"

run_core: build/tb_prog/Vtb_prog $(VEC)/core_step.hex
	@./build/tb_prog/Vtb_prog +prog=core_step | grep -E "PASS|FAIL|MISMATCH|FATAL|operations"

# phase 7: IMAGINE / ENCODE (golden commands 14, 15) on the core; the whole chip through AXI (tb_top)
$(VEC)/ie_seq.hex: scripts/gen_ie_vectors.py scripts/wmasm.py scripts/wmchip.py scripts/train_offsets.json
	$(PYTHON) scripts/gen_ie_vectors.py

run_ie: build/tb_cmd/Vtb_cmd $(VEC)/ie_seq.hex
	@./build/tb_cmd/Vtb_cmd +prog=ie_seq | grep -E "PASS|FAIL|MISMATCH|FATAL|command|error"

build/tb_top/Vtb_top: tb/top/tb_top.v $(SRC) src/include/wm_tables.v src/include/wm_cfg.v tb/tb_util.v
	$(VERILATOR) $(VFLAGS) --top-module tb_top -Mdir build/tb_top $(SRC) $< > build/tb_top.log 2>&1 || (cat build/tb_top.log; false)

$(VEC)/sys_seq.hex: scripts/gen_sys_vectors.py scripts/wmhost.py scripts/wmcfg.py scripts/wmasm.py scripts/wmchip.py scripts/train_offsets.json
	$(PYTHON) scripts/gen_sys_vectors.py

run_sys: build/tb_top/Vtb_top $(VEC)/sys_seq.hex
	@./build/tb_top/Vtb_top +prog=sys_seq | grep -E "PASS|FAIL|MISMATCH|FATAL|case|cycles"

# phase 8, acceptance A2: 250-step episode + 125 TRAIN updates vs the golden model, through AXI (~2.5 h of
# simulation; needs dm_control). run_a2_smoke: 3 steps + 2 updates (~3 min).
$(VEC)/a2_seq.hex: scripts/gen_a2_vectors.py scripts/wmhost.py scripts/wmasm.py scripts/wmchip.py scripts/train_offsets.json
	$(PYTHON) scripts/gen_a2_vectors.py

$(VEC)/a2_smoke.hex: scripts/gen_a2_vectors.py scripts/wmhost.py
	$(PYTHON) scripts/gen_a2_vectors.py --steps 3 --updates 2 --full-every 1 --tag a2_smoke

# host-interface stress test (coverage holes: receive-only busy rule, ABORTs, FIFO_IN starvation, microcode errors)
$(VEC)/if_stress.hex: scripts/gen_if_vectors.py scripts/wmhost.py scripts/wmcfg.py scripts/wmasm.py scripts/wmchip.py
	$(PYTHON) scripts/gen_if_vectors.py

run_if: build/tb_top/Vtb_top $(VEC)/if_stress.hex
	@./build/tb_top/Vtb_top +prog=if_stress | grep -E "PASS|FAIL|MISMATCH|FATAL|cycles \("

# the synthesis structure: memories as SRAM macros (WM_SRAM_MACRO, behavioral SRAM_* models), checked with the
# AXI-only chip tests (the other testbenches poke the behavioral arrays directly)
build/tb_top_sram/Vtb_top: tb/top/tb_top.v syn/sram_models.v $(SRC) src/include/wm_tables.v src/include/wm_cfg.v tb/tb_util.v
	@mkdir -p build
	$(VERILATOR) $(VFLAGS) +define+WM_SRAM_MACRO --top-module tb_top -Mdir build/tb_top_sram syn/sram_models.v $(SRC) $< > build/tb_top_sram.log 2>&1 || (tail -40 build/tb_top_sram.log; false)

run_sram: build/tb_top_sram/Vtb_top $(VEC)/sys_seq.hex $(VEC)/a2_smoke.hex $(VEC)/if_stress.hex
	@for p in sys_seq a2_smoke if_stress; do ./build/tb_top_sram/Vtb_top +prog=$$p | grep -E "PASS|FAIL|MISMATCH|FATAL|Error|cycles \("; done

run_a2: build/tb_top/Vtb_top $(VEC)/a2_seq.hex
	@./build/tb_top/Vtb_top +prog=a2_seq | grep -E "PASS|FAIL|MISMATCH|FATAL|cycles \("

run_a2_smoke: build/tb_top/Vtb_top $(VEC)/a2_smoke.hex
	@./build/tb_top/Vtb_top +prog=a2_smoke | grep -E "PASS|FAIL|MISMATCH|FATAL|cycles \("

test: $(TESTS:%=run_%) run_mx run_core run_cmd run_seq run_opt run_trn run_ie run_sys run_if

lint:
	$(VERILATOR) --lint-only --language 1364-2005 -Wno-WIDTH -Wall -Wno-DECLFILENAME $(INC) $(SRC)

clean:
	rm -rf build

# ---------------------------------------------------------------- coverage (line, branch, FSM, toggle)
#   make -j8 coverage   rebuild every testbench with coverage into build/cov, run the regression (A2 smoke instead
#                       of A2), merge into build/cov/merged.dat, annotate sources into build/cov/annotated
COVFLAGS := --coverage-line --coverage-branch --coverage-fsm --coverage-toggle
VCOV     := $(CONDA_BIN)/verilator_coverage
COV_PRIM := $(TESTS:%=prim.%)
COV_PROG := prog.mx_layers prog.core_step
COV_CMD  := cmd.cmd_seq cmd.seq_loop cmd.opt_seq cmd.trn_seq cmd.ie_seq
COV_TOP  := top.sys_seq top.a2_smoke top.if_stress
COV_RUNS := $(COV_PRIM) $(COV_PROG) $(COV_CMD) $(COV_TOP)

define COV_TB
build/cov/tb_$(1)/Vtb_$(1): $(SRC) src/include/wm_tables.v src/include/wm_cfg.v tb/tb_util.v
	@mkdir -p build/cov
	$(VERILATOR) $(VFLAGS) $(COVFLAGS) --top-module tb_$(1) -Mdir build/cov/tb_$(1) $(SRC) \
	  $(firstword $(wildcard tb/prim/tb_$(1).v tb/core/tb_$(1).v tb/top/tb_$(1).v)) > build/cov/tb_$(1).log 2>&1 \
	  || (tail -30 build/cov/tb_$(1).log; false)
endef
$(foreach t,$(TESTS) prog cmd top,$(eval $(call COV_TB,$(t))))

# $(1) = kind.prog (kind: prim / prog / cmd / top); runs testbench tb_<tb> with +prog=<prog>
cov_tb = $(if $(filter prim,$(1)),$(2),$(1))
define COV_RUN
build/cov/dat/$(1).$(2).dat: build/cov/tb_$(call cov_tb,$(1),$(2))/Vtb_$(call cov_tb,$(1),$(2)) $(if $(filter prim,$(1)),$(VEC)/bitlen.hex,$(VEC)/$(2).hex)
	@mkdir -p build/cov/dat
	@./build/cov/tb_$(call cov_tb,$(1),$(2))/Vtb_$(call cov_tb,$(1),$(2)) +prog=$(2) +verilator+coverage+file+$$@ \
	  | grep -E "PASS|FAIL|MISMATCH|FATAL" | tee build/cov/dat/$(1).$(2).txt
endef
$(foreach r,$(COV_RUNS),$(eval $(call COV_RUN,$(word 1,$(subst ., ,$(r))),$(word 2,$(subst ., ,$(r))))))

coverage: $(COV_RUNS:%=build/cov/dat/%.dat)
	$(VCOV) --write build/cov/merged.dat $^
	$(VCOV) --write-info build/cov/merged.info build/cov/merged.dat
	rm -rf build/cov/annotated
	$(VCOV) --annotate build/cov/annotated --annotate-min 1 build/cov/merged.dat > build/cov/summary.txt
	@cat build/cov/summary.txt
.PHONY: coverage
