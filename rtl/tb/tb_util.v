// Shared testbench helpers. Run from rtl/ unless VEC is set at compile time.
`ifndef WM_TB_UTIL_V
`define WM_TB_UTIL_V
`ifndef VEC
  `define VEC "vectors/good"
`endif
`ifndef BAD_VEC
  `define BAD_VEC "vectors/bad"
`endif

`define VEC_OPEN(fd, name) \
  if ($test$plusargs("bad")) fd = $fopen({`BAD_VEC, "/", name, ".hex"}, "r"); \
  else fd = $fopen({`VEC, "/", name, ".hex"}, "r"); \
  if (fd == 0) begin $display("FATAL: cannot open %s", name); $finish; end

`define CHECK(name, cond, msg) \
  begin \
    ntest = ntest + 1; \
    if ((cond) !== 1'b1) begin \
      nerr = nerr + 1; \
      if (nerr <= 8 || $test$plusargs("all")) begin \
        $write("MISMATCH %s #%0d: ", name, ntest); \
        $display msg; \
      end \
    end \
  end

`define REPORT(name) \
  begin \
    if (nerr == 0 && ntest > 0) $display("PASS %0s %0d checks", name, ntest); \
    else $display("FAIL %0s %0d of %0d checks failed", name, nerr, ntest); \
    $finish; \
  end
`endif
