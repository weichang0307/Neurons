# WM-chip v3 RTL (new design, docs/hw/wm_chip_v3_hw_design.md). Run from rtl/v3.
#   make test     generate vectors, build and run every testbench (Verilator)
#   make lint     Verilator lint of all v3 RTL (strict; testbench builds only warn)
CONDA_BIN ?= $(HOME)/miniconda3/envs/rtl/bin
VERILATOR ?= $(CONDA_BIN)/verilator
PYTHON    ?= python3
SRC   := $(wildcard src/*/*.v)
INC   := +incdir+src/ctrl +incdir+src/vec +incdir+src/agen +incdir+src/core
VEC   := $(CURDIR)/build/vec
# the conda Verilator hardcodes a cross compiler that is not installed: use the system g++ / ar
VFLAGS := --binary --timing --language 1364-2005 -j 0 -MAKEFLAGS "CXX=g++ LINK=g++ AR=ar" \
          -Wall -Wno-fatal -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL $(INC) +define+VEC=\"$(VEC)\"

.PHONY: test lint clean run_mac run_vec run_scalar run_agen run_seq run_core
test: run_mac run_vec run_scalar run_agen run_seq run_core

$(VEC)/mac_stim.hex: scripts/gen_mac_vectors.py
	$(PYTHON) scripts/gen_mac_vectors.py

build/tb_mac/Vtb_mac: tb/tb_mac.v $(SRC)
	$(VERILATOR) $(VFLAGS) --top-module tb_mac -Mdir build/tb_mac $(SRC) tb/tb_mac.v > build/tb_mac.log 2>&1 || (cat build/tb_mac.log; false)

run_mac: build/tb_mac/Vtb_mac $(VEC)/mac_stim.hex
	@./build/tb_mac/Vtb_mac | grep -E "PASS|FAIL|MISMATCH"

$(VEC)/vec_hdr.hex: scripts/gen_vec_vectors.py ../../neurons/hw/golden_v3.py ../../neurons/hw/golden_v3_jobs.py ../../neurons/hw/v3_steps.py
	$(PYTHON) scripts/gen_vec_vectors.py

build/tb_vec/Vtb_vec: tb/tb_vec.v $(SRC)
	$(VERILATOR) $(VFLAGS) --top-module tb_vec -Mdir build/tb_vec $(SRC) tb/tb_vec.v > build/tb_vec.log 2>&1 || (cat build/tb_vec.log; false)

run_vec: build/tb_vec/Vtb_vec $(VEC)/vec_hdr.hex
	@./build/tb_vec/Vtb_vec | grep -E "PASS|FAIL|MISMATCH|op |pass |BAD"

SCAL  := build/scalar
$(SCAL)/scalar_cmd.hex: scripts/gen_scalar_vectors.py ../../neurons/hw/golden_v3.py ../../neurons/hw/golden_v3_jobs.py ../../neurons/hw/v3_steps.py
	$(PYTHON) scripts/gen_scalar_vectors.py

build/tb_scalar/Vtb_scalar: tb/tb_scalar.v $(SRC)
	$(VERILATOR) $(VFLAGS) --top-module tb_scalar -Mdir build/tb_scalar $(SRC) tb/tb_scalar.v > build/tb_scalar.log 2>&1 || (cat build/tb_scalar.log; false)

run_scalar: build/tb_scalar/Vtb_scalar $(SCAL)/scalar_cmd.hex
	@./build/tb_scalar/Vtb_scalar | grep -E "PASS|FAIL|CLIP|E_g|E_T"

AGEN  := build/agen
$(AGEN)/agen_cmd.hex: scripts/gen_agen_vectors.py scripts/agen_model.py ../../neurons/hw/golden_v3.py ../../neurons/hw/golden_v3_jobs.py ../../neurons/hw/v3_steps.py
	$(PYTHON) scripts/gen_agen_vectors.py

build/tb_agen/Vtb_agen: tb/tb_agen.v $(SRC) src/agen/wm3_layout.vh
	$(VERILATOR) $(VFLAGS) --top-module tb_agen -Mdir build/tb_agen $(SRC) tb/tb_agen.v > build/tb_agen.log 2>&1 || (cat build/tb_agen.log; false)

run_agen: build/tb_agen/Vtb_agen $(AGEN)/agen_cmd.hex
	@./build/tb_agen/Vtb_agen | grep -E "PASS|FAIL"

SEQ   := build/seq
$(SEQ)/seq_meta.hex: scripts/gen_seq_vectors.py ../../neurons/hw/golden_v3.py ../../neurons/hw/golden_v3_jobs.py ../../neurons/hw/v3_steps.py
	$(PYTHON) scripts/gen_seq_vectors.py

build/tb_seq/Vtb_seq: tb/tb_seq.v $(SRC)
	$(VERILATOR) $(VFLAGS) --top-module tb_seq -Mdir build/tb_seq $(SRC) tb/tb_seq.v > build/tb_seq.log 2>&1 || (cat build/tb_seq.log; false)

run_seq: build/tb_seq/Vtb_seq $(SEQ)/seq_meta.hex
	@./build/tb_seq/Vtb_seq | grep -E "PASS|FAIL|cmd "

CORE  := build/core
$(CORE)/infer_cfg.hex: scripts/gen_core_vectors.py ../../neurons/hw/golden_v3.py ../../neurons/hw/golden_v3_jobs.py ../../neurons/hw/v3_steps.py
	$(PYTHON) scripts/gen_core_vectors.py

build/tb_core/Vtb_core: tb/tb_core.v $(SRC)
	$(VERILATOR) $(VFLAGS) --top-module tb_core -Mdir build/tb_core $(SRC) tb/tb_core.v > build/tb_core.log 2>&1 || (cat build/tb_core.log; false)

run_core: build/tb_core/Vtb_core $(CORE)/infer_cfg.hex
	@for c in infer refresh train_a train_b; do ./build/tb_core/Vtb_core +cmd=$$c | grep -E "PASS|FAIL"; done

lint:
	$(VERILATOR) --lint-only --language 1364-2005 -Wall -Wno-DECLFILENAME -Wno-MULTITOP $(INC) $(SRC)

clean:
	rm -rf build
