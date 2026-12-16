// DMA unit (phase 7, spec 6.2 receive / send): one dma_desc_t per start. Moves a little-endian byte stream between
// FIFO_IN / a stage slot (in) or FIFO_OUT (out) and the lane memory, exponent memory, weight memory, tensor exponent
// table or the system registers. One element (or exponent byte, or 32-bit value) per cycle at most.
//
// Input stream: 32-bit words are appended to an 8-byte queue; the unit fetches exactly ceil(bytes / 4) words of
// the instruction (bytes from the descriptor), so the rest of the last word is dropped and the next instruction
// starts at a word boundary. Output stream: bytes are packed into words; the last word is zero-padded.
// Walk order (VEC, EXP, Q32): lane, vector, element; TEN: exponent byte, then row-major elements.
module wm_dma
  import wm_pkg::*;
#(
  parameter int LDEPTH = 1024,
  parameter int WDEPTH = 16384,
  parameter int SDEPTH = 4608,        // 32-bit words per stage slot
  localparam int LA = $clog2(LDEPTH),
  localparam int WA = $clog2(WDEPTH),
  localparam int SA = $clog2(SDEPTH)
) (
  input  logic        clk,
  input  logic        rst_n,
  input  logic        start,
  input  dma_desc_t   desc,
  input  logic [7:0]  arg0,
  input  logic [15:0] arg1,
  input  logic        abort,
  output logic        busy,
  output logic        done,
  // FIFO_IN (head word) and FIFO_OUT
  input  logic        fi_valid,
  input  logic [31:0] fi_data,
  output logic        fi_pop,
  input  logic        fo_ready,
  output logic        fo_push,
  output logic [31:0] fo_data,
  // stage memory read (one cycle latency)
  output logic        st_re,
  output logic        st_slot,
  output logic [SA-1:0] st_raddr,
  input  logic [31:0] st_rdata,
  // lane memory (one cycle read latency) and exponent memory
  output logic        lm_re,
  output logic [LA-1:0] lm_raddr,
  input  logic signed [15:0] lm_rdata [8][16],
  output logic        lm_we,
  output logic [2:0]  lm_wlane,
  output logic [LA-1:0] lm_waddr,
  output logic signed [15:0] lm_wdata [16],
  input  logic signed [EW-1:0] expf [8][LDEPTH],
  output logic        ex_we,
  output logic [2:0]  ex_lane,
  output logic [LA-1:0] ex_addr,
  output logic signed [EW-1:0] ex_wdata,
  // weight memory row port (one cycle read latency) and tensor exponent table
  output logic        w_re,
  output logic [WA-1:0] w_raddr,
  output logic [3:0]  w_rot,
  input  logic signed [15:0] w_rdata [16],
  output logic        w_we,
  output logic [WA-1:0] w_waddr,
  output logic [3:0]  w_wrot,
  output logic signed [15:0] w_wdata [16],
  input  logic signed [EW-1:0] texp [64],
  output logic        tx_we,
  output logic [5:0]  tx_idx,
  output logic signed [EW-1:0] tx_data,
  // system registers
  output logic        rw_we,
  output logic [5:0]  rw_idx,
  output logic [31:0] rw_data,
  output logic [5:0]  rr_idx,
  input  logic [31:0] rr_data,
  // AdamW state (optimizer unit): per-tensor header and 16-byte block halves (one cycle read latency)
  output logic        ah_we,
  output logic        ah_sel,
  output logic [5:0]  ah_ti,
  output logic [31:0] ah_wdata,
  input  logic [31:0] ah_rdata [2],
  output logic        am_we,
  output logic        am_half,
  output logic [WA-1:0] am_addr,
  output logic [127:0] am_wdata,
  output logic        am_re,
  input  logic [255:0] am_rq
);
  typedef enum logic [2:0] {S_IDLE, S_RUN, S_RD, S_RD2, S_WR2, S_FLUSH} st_e;
  st_e st;
  dma_desc_t d;
  assign busy = (st != S_IDLE);

  // ---------------------------------------------------------------- walk state
  logic [3:0]  nl;
  logic [6:0]  nv;
  logic [2:0]  l;
  logic [6:0]  v;
  logic [15:0] i;                      // element (VEC, Q32, REG) or flat tensor index (TEN)
  logic [9:0]  r, c;                   // TEN row, column
  logic [9:0]  rows_e, cols_e;         // TEN walk shape (bias: ceil(n / 16) x 16)
  logic [15:0] tot;                    // TEN elements
  logic [1:0]  ph;                     // 0 exponent before, 1 elements, 2 exponent after, 3 pad
  logic        rv;                     // out: read buffer holds the current word
  logic signed [15:0] wb [16], wb2 [16], rb [16], rb2 [16];
  logic [LA-1:0] av;                   // current vector address
  logic [19:0] wtot, wcnt;             // in: words of the instruction, words fetched
  logic [LA-1:0] wa_q;                 // Q32 split: lo word address and lane of the pending second write
  logic [2:0]  l_q;
  logic        wr2_fin;                // the pending second write is the last one

  // ---------------------------------------------------------------- byte queues
  logic [63:0] bq; logic [3:0] bn;     // in
  logic [63:0] ob; logic [3:0] on_;    // out
  logic        spend;                  // stage read in flight
  logic [2:0]  take, give;
  logic [31:0] gv;                     // bytes given (low first)

  // current item
  logic        it_last_el, it_word_end, fire, need_rd;
  logic [2:0]  nb;                     // bytes of the item
  logic [3:0]  pos;                    // element position in its word
  logic [LA-1:0] wa;                   // word address of the current element
  logic [WA-1:0] twa;                  // TEN tile-row address
  logic [WA-1:0] gba;                  // ADM gradient-block address
  logic [9:0]    nbk;                  // ADM blocks per row
  always_comb begin
    logic is_exp;
    is_exp = 1'b0;
    nb = 3'd2; pos = 4'(i); wa = av + LA'(i >> 4);
    twa = WA'(d.w_base) + WA'(32'(c >> 4) * 32'(rows_e)) + WA'(r);
    gba = WA'(d.w_base) + WA'(32'(r) * 32'(nbk)) + WA'(c >> 4);
    unique case (d.kind)
      DK_VEC: begin
        is_exp = (ph == 2'd0) || (ph == 2'd2);
        nb = (ph == 2'd0 && d.expm == 2'd3) ? 3'd0 : (is_exp ? 3'd1 : ((ph == 2'd3) ? 3'(d.pad) : 3'd2));
      end
      DK_EXP: begin nb = 3'd1; is_exp = 1'b1; end
      DK_Q32: begin
        nb = 3'd4;
        if (d.hoff == 0) begin pos = 4'({i[2:0], 1'b0}); wa = av + LA'(i >> 3); end
      end
      DK_TEN: begin nb = (ph == 2'd0) ? 3'd1 : 3'd2; pos = 4'(c); end
      DK_REG, DK_AHD: nb = 3'd4;
      DK_ADM: begin nb = 3'd1; pos = 4'(c); end
      default: ;
    endcase
    it_last_el  = (d.kind == DK_TEN || d.kind == DK_ADM) ? (i == tot - 1'b1) : (i == 16'(d.n) - 1'b1);
    it_word_end = (d.kind == DK_TEN || d.kind == DK_ADM) ? (c[3:0] == 4'hF || c == cols_e - 1'b1 || it_last_el)
                : ((d.kind == DK_Q32 && d.hoff == 0) ? (pos == 4'd14 || it_last_el) : (pos == 4'hF || it_last_el));
    // out: element items need the word in the read buffer
    need_rd = d.dir && !rv && ((d.kind == DK_VEC && ph == 2'd1) || d.kind == DK_Q32 || (d.kind == DK_TEN && ph == 2'd1)
                               || d.kind == DK_ADM);
    if (d.dir) fire = (st == S_RUN) && !need_rd && (on_ <= 4'd4);
    else       fire = (st == S_RUN) && (bn >= 4'(nb));
    take = (!d.dir && fire) ? nb : 3'd0;
    give = ( d.dir && fire) ? nb : 3'd0;
  end

  // values of the item (in: from the byte queue; out: to the byte queue)
  logic signed [15:0] m16;
  logic signed [7:0]  b8;
  logic [31:0] w32;
  assign m16 = signed'(bq[15:0]);
  assign b8  = signed'(bq[7:0]);
  assign w32 = bq[31:0];
  always_comb begin
    gv = '0;
    unique case (d.kind)
      DK_VEC: if (ph == 2'd1) gv = 32'(unsigned'(rb[pos])); else if (ph != 2'd3) gv = 32'(expf[l][av][7:0]);
      DK_EXP: gv = 32'(expf[l][av][7:0]);
      DK_Q32: gv = (d.hoff == 0) ? {rb[pos], rb[pos + 1'b1]} : {rb[pos], rb2[pos]};
      DK_TEN: gv = (ph == 2'd0) ? 32'(texp[d.ti][7:0]) : 32'(unsigned'(rb[pos]));
      DK_REG: gv = rr_data;
      DK_AHD: gv = ah_rdata[i[0]];
      DK_ADM: gv = 32'(rb[pos][7:0]);
      default: ;
    endcase
  end

  // ---------------------------------------------------------------- memory ports
  always_comb begin
    logic signed [15:0] wn [16];
    for (int e = 0; e < 16; e++) wn[e] = wb[e];
    if (d.kind == DK_Q32) begin
      wn[pos] = signed'(w32[31:16]);
      if (d.hoff == 0) wn[pos + 1'b1] = signed'(w32[15:0]);
    end else wn[pos] = m16;
    // reads
    lm_re = 1'b0; lm_raddr = wa;
    w_re = 1'b0; w_raddr = twa; w_rot = r[3:0];
    am_re = 1'b0; am_addr = gba;
    if (st == S_RUN && need_rd) begin
      if (d.kind == DK_TEN) w_re = 1'b1;
      else if (d.kind == DK_ADM) am_re = 1'b1;
      else lm_re = 1'b1;
    end
    if (st == S_RD && d.kind == DK_Q32 && d.hoff != 0) begin lm_re = 1'b1; lm_raddr = wa + LA'(d.hoff); end
    // writes
    lm_we = 1'b0; lm_wlane = l; lm_waddr = wa; lm_wdata = wn;
    if (!d.dir && fire && it_word_end && (d.kind == DK_VEC && ph == 2'd1 || d.kind == DK_Q32)) lm_we = 1'b1;
    if (st == S_WR2) begin lm_we = 1'b1; lm_wlane = l_q; lm_waddr = wa_q + LA'(d.hoff); lm_wdata = wb2; end
    ex_we = !d.dir && fire && (d.kind == DK_EXP || (d.kind == DK_VEC && (ph == 2'd0 || ph == 2'd2)));
    ex_lane = l; ex_addr = av; ex_wdata = (d.expm == 2'd3) ? EW'(signed'(d.ti)) : EW'(b8);
    w_we = !d.dir && fire && d.kind == DK_TEN && ph == 2'd1 && it_word_end;
    w_waddr = twa; w_wrot = r[3:0]; w_wdata = wn;
    tx_we = !d.dir && fire && d.kind == DK_TEN && ph == 2'd0;
    tx_idx = d.ti; tx_data = EW'(b8);
    rw_we = !d.dir && fire && d.kind == DK_REG;
    rw_idx = 6'(d.addr) + 6'(i); rw_data = w32;
    rr_idx = 6'(d.addr) + 6'(i);
    ah_we = !d.dir && fire && d.kind == DK_AHD;
    ah_sel = i[0]; ah_ti = d.ti; ah_wdata = w32;
    am_we = !d.dir && fire && d.kind == DK_ADM && it_word_end;
    am_half = d.expm[0];
    for (int e = 0; e < 16; e++) am_wdata[8*e +: 8] = (4'(e) == pos) ? bq[7:0] : wb[e][7:0];
    // input word fetch
    fi_pop = 1'b0; st_re = 1'b0; st_slot = arg0[0]; st_raddr = SA'(d.soff) + SA'(wcnt);
    if (st != S_IDLE && st != S_FLUSH && !d.dir && wcnt < wtot && bn - 4'(take) <= 4'd4) begin
      if (d.stage) st_re = !spend;
      else         fi_pop = fi_valid;
    end
    fo_push = (on_ >= 4'd4) && fo_ready;
    fo_data = ob[31:0];
  end

  // ---------------------------------------------------------------- control
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; bn <= '0; on_ <= '0; spend <= 1'b0;
    end else begin
      done <= 1'b0;
      // input queue: consume, then append a fetched word
      begin
        logic [63:0] q;
        logic [3:0]  n;
        q = bq >> (8 * int'(take));
        n = bn - 4'(take);
        if (fi_pop || (spend)) begin
          q = q | (64'(fi_pop ? fi_data : st_rdata) << (8 * int'(n)));
          n = n + 4'd4;
        end
        bq <= q; bn <= n;
        spend <= st_re;
        if (fi_pop || st_re) wcnt <= wcnt + 1'b1;
      end
      // output queue: append given bytes, then push a full word
      begin
        logic [63:0] q;
        logic [3:0]  n;
        q = ob; n = on_;
        if (fo_push) begin q = q >> 32; n = n - 4'd4; end
        if (give != 0) begin
          q = q | ((64'(gv) & ((64'd1 << (8 * int'(give))) - 1'b1)) << (8 * int'(n)));
          n = n + 4'(give);
        end
        ob <= q; on_ <= n;
      end
      unique case (st)
        S_IDLE: if (start) begin
          logic [3:0] nl_; logic [6:0] nv_;
          logic [31:0] per, bytes;
          nl_ = desc.nl_arg ? arg0[3:0] : desc.nl;
          nv_ = desc.nv_arg ? arg1[6:0] : desc.nv;
          d <= desc; nl <= nl_; nv <= nv_;
          l <= '0; v <= '0; i <= '0; r <= '0; c <= '0; rv <= 1'b0; av <= desc.addr;
          for (int e = 0; e < 16; e++) begin wb[e] <= '0; wb2[e] <= '0; end
          nbk    <= (desc.cols + 10'd15) >> 4;
          rows_e <= desc.bias ? (desc.n + 10'd15) >> 4 : desc.rows;
          cols_e <= desc.bias ? 10'd16 : desc.cols;
          tot    <= desc.bias ? 16'(desc.n) : 16'(32'(desc.rows) * 32'(desc.cols));
          unique case (desc.kind)
            DK_VEC: per = 32'(desc.n) * 2 + ((desc.expm == 2'd1 || desc.expm == 2'd2) ? 1 : 0) + 32'(desc.pad);
            DK_EXP: per = 1;
            DK_Q32: per = 32'(desc.n) * 4;
            default: per = 0;
          endcase
          unique case (desc.kind)
            DK_TEN: bytes = 1 + 2 * (desc.bias ? 32'(desc.n) : 32'(desc.rows) * 32'(desc.cols));
            DK_REG, DK_AHD: bytes = 4 * 32'(desc.n);
            DK_ADM: bytes = 32'(desc.rows) * 32'(desc.cols);
            default: bytes = per * 32'(nl_) * 32'(nv_);
          endcase
          wtot <= 20'((bytes + 3) >> 2); wcnt <= '0;
          ph <= (desc.kind == DK_TEN || (desc.kind == DK_VEC && desc.expm[0])) ? 2'd0 : 2'd1;
          st <= S_RUN;
        end
        S_RUN: begin
          if (need_rd) st <= S_RD;
          if (fire) begin
            logic adv_vec;                             // vector finished
            adv_vec = 1'b0;
            if (d.kind == DK_VEC || d.kind == DK_Q32) begin
              if (ph == 2'd1) begin
                if (!d.dir) begin
                  if (d.kind == DK_Q32) begin
                    wb[pos] <= signed'(w32[31:16]);
                    if (d.hoff == 0) wb[pos + 1'b1] <= signed'(w32[15:0]); else wb2[pos] <= signed'(w32[15:0]);
                  end else wb[pos] <= m16;
                  if (it_word_end) begin
                    for (int e = 0; e < 16; e++) wb[e] <= '0;
                    if (d.kind == DK_Q32 && d.hoff != 0) begin st <= S_WR2; wa_q <= wa; l_q <= l; wr2_fin <= 1'b0; end
                  end
                end
                if (it_word_end) rv <= 1'b0;
                if (it_last_el) begin
                  i <= '0;
                  if (d.kind == DK_VEC && d.expm == 2'd2) ph <= 2'd2;
                  else if (d.kind == DK_VEC && d.pad != 0) ph <= 2'd3;
                  else adv_vec = 1'b1;
                end else i <= i + 1'b1;
              end else if (ph == 2'd0) ph <= 2'd1;
              else if (ph == 2'd2) begin if (d.pad != 0) ph <= 2'd3; else adv_vec = 1'b1; end
              else adv_vec = 1'b1;
            end else if (d.kind == DK_EXP) adv_vec = 1'b1;
            else if (d.kind == DK_REG || d.kind == DK_AHD) begin
              if (it_last_el) st <= S_FLUSH; else i <= i + 1'b1;
            end else begin                               // DK_TEN, DK_ADM
              if (ph == 2'd0) ph <= 2'd1;
              else begin
                if (!d.dir) begin
                  wb[pos] <= (d.kind == DK_ADM) ? 16'(bq[7:0]) : m16;
                  if (it_word_end) for (int e = 0; e < 16; e++) wb[e] <= '0;
                end
                if (it_word_end) rv <= 1'b0;
                if (it_last_el) st <= S_FLUSH;
                else begin
                  i <= i + 1'b1;
                  if (c == cols_e - 1'b1) begin c <= '0; r <= r + 1'b1; end
                  else c <= c + 1'b1;
                end
              end
            end
            if (adv_vec) begin
              ph <= (d.kind == DK_VEC && d.expm[0]) ? 2'd0 : 2'd1;
              rv <= 1'b0;
              if (v == nv - 1'b1) begin
                v <= '0; av <= d.addr;
                if (l == 3'(nl - 1'b1)) begin
                  if (d.kind == DK_Q32 && d.hoff != 0 && !d.dir) wr2_fin <= 1'b1;   // lo word still to write
                  else st <= S_FLUSH;
                end
                else l <= l + 1'b1;
              end else begin
                v <= v + 1'b1; av <= av + d.vs;
              end
            end
          end
        end
        S_RD: begin
          for (int e = 0; e < 16; e++)
            rb[e] <= (d.kind == DK_TEN) ? w_rdata[e]
                   : (d.kind == DK_ADM) ? 16'(am_rq[(d.expm[0] ? 128 : 0) + 8 * e +: 8]) : lm_rdata[l][e];
          if (d.kind == DK_Q32 && d.hoff != 0) st <= S_RD2;
          else begin rv <= 1'b1; st <= S_RUN; end
        end
        S_RD2: begin
          for (int e = 0; e < 16; e++) rb2[e] <= lm_rdata[l][e];
          rv <= 1'b1; st <= S_RUN;
        end
        S_WR2: begin
          for (int e = 0; e < 16; e++) wb2[e] <= '0;
          st <= wr2_fin ? S_FLUSH : S_RUN;
        end
        S_FLUSH: begin
          // in: drop the rest of the last word; out: pad and push the last word
          if (!d.dir) begin
            if (wcnt == wtot && !spend) begin bn <= '0; st <= S_IDLE; done <= 1'b1; end
          end else if (on_ == 0) begin st <= S_IDLE; done <= 1'b1; end
          else if (on_ < 4'd4 && !fo_push) on_ <= 4'd4;
        end
        default: st <= S_IDLE;
      endcase
      if (abort) begin st <= S_IDLE; bn <= '0; on_ <= '0; spend <= 1'b0; end
    end
  end
endmodule
