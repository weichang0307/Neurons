// Shared testbench helpers. VEC is defined on the command line (path to rtl/build/vec).
`define VEC_OPEN(fd, name) \
  fd = $fopen({`VEC, "/", name, ".hex"}, "r"); \
  if (fd == 0) begin $display("FATAL: cannot open %s", name); $fatal(1); end

`define CHECK(name, cond, msg) \
  begin \
    ntest++; \
    if (!(cond)) begin \
      nerr++; \
      if (nerr <= 8 || $test$plusargs("all")) $display("MISMATCH %s #%0d: %s", name, ntest, msg); \
    end \
  end

`define REPORT(name) \
  begin \
    if (nerr == 0 && ntest > 0) $display("PASS %-14s %0d checks", name, ntest); \
    else $display("FAIL %-14s %0d of %0d checks failed", name, nerr, ntest); \
    $finish; \
  end
