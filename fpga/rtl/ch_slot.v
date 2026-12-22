`timescale 1ns/1ps
// One channel slot of the receiver core: a channel and the registers of its block of the
// register map (the offsets of channel k at 0x1000 + k * 0x100). The slot takes the bus
// writes addressed to it and gives the word a read of each of its offsets returns; the core
// picks the addressed slot's word and registers the reply. The word of a code write, with
// its address, is registered once in the core for all slots: one write lands per clock.
module ch_slot #(
    parameter CODE_LEN  = 10230,
    parameter CODE_AW   = ($clog2(CODE_LEN) > 6) ? $clog2(CODE_LEN) : 6,
    parameter ACC_W     = 25,
    parameter DATA_CODE = 1,
    parameter K         = 0      // the slot's number, which its dump tail carries
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        sel,         // a bus write addressed to this slot
    input  wire [7:0]  off,         // the offset in the slot, of a write or a read
    input  wire [31:0] wdata,
    input  wire        ack,         // a write to this slot's DUMP_ACK word, the count in wdata
    input  wire        sample_valid,
    input  wire [1:0]  sample0,     // the two inputs' samples; the slot takes one's
    input  wire [1:0]  sample1,
    input  wire [1:0]  input_fmt,   // bit i: input i carries complex samples
    input  wire [47:0] sample_cnt,
    input  wire        meas_strobe,
    input  wire        code_wsel,
    input  wire [CODE_AW-6:0] code_waddr,
    input  wire [31:0] code_wdata,
    output wire [9:0]  code_addr,   // CODE_WR_ADDR, for the core's copy of a code write
    output reg         pending,
    output reg  [31:0] rdata
);
    localparam CODE_WORDS = (CODE_LEN + 31) / 32;
    localparam [31:0] LEN = CODE_LEN;
    localparam [CODE_AW-1:0] CODE_LAST = LEN[CODE_AW-1:0] - 1'b1;  // a code that fills its memory
    localparam [31:0] CODE_LEN_MIN = 32'd4;  // the channel reads the chips one before to two after the index

    // register offsets, named as in fpgamodel.regmap (the bench checks the two agree); the
    // two MEAS_SAMPLE words, one value for all slots, are the core's
    localparam [7:0] C_CH_CTRL = 8'h00, C_CH_START_SAMPLE_LO = 8'h01, C_CH_START_SAMPLE_HI = 8'h02,
                     C_CARR_STEP = 8'h03, C_CODE_STEP = 8'h04, C_CARR_PHASE = 8'h05,
                     C_CODE_PHASE_FRAC = 8'h06, C_CODE_CHIP = 8'h07, C_SPACING_Q = 8'h08,
                     C_CODE_WR_ADDR = 8'h09, C_CODE_WR_DATA = 8'h0A, C_DUMP_CNT = 8'h0B,
                     C_DUMP_MISSED = 8'h0C, C_CH_INTEG = 8'h0D, C_CODE_STEP_HI = 8'h0E,
                     C_DUMP_HEAD = 8'h0F, C_IE = 8'h10, C_QE = 8'h11, C_IP = 8'h12, C_QP = 8'h13,
                     C_IL = 8'h14, C_QL = 8'h15, C_IPD = 8'h16, C_QPD = 8'h17,
                     C_DUMP_BLOCK_END = 8'h2F, C_MEAS_CODE_PHASE_FRAC = 8'h30,
                     C_MEAS_CODE_CHIP = 8'h31, C_MEAS_CARR_PHASE = 8'h32, C_MEAS_DUMP_CNT = 8'h33,
                     C_CH_CODE_LEN = 8'h36;

    reg        en;
    reg        insel;          // the sample input, bits 3:2 of CH_CTRL
    reg [31:0] carr_step;
    reg [31:0] carr_stage;     // CARR_STEP and CODE_STEP_HI wait here until
    reg [1:0]  code_hi_stage;  // the CODE_STEP write commits all three
    reg [33:0] code_step;
    reg [4:0]  integ;
    reg [47:0] start;          // sample count at the first accepted sample
    reg [31:0] carr_ph;
    reg [31:0] code_frac;
    reg [CODE_AW+1:0] chip_q;
    reg [1:0]  spacing;
    // CH_CODE_LEN less one, the code's last chip index: at the index's width it holds a
    // code as long as a memory of exactly 2^CODE_AW chips
    reg [CODE_AW-1:0] code_last;
    // the two range checks, compared at the width of the field: the bits above it must be 0
    wire chip_ok = (wdata[31:CODE_AW+2] == {(30-CODE_AW){1'b0}}) && (wdata[CODE_AW+1:2] <= code_last);
    wire len_ok  = (wdata[31:CODE_AW+1] == {(31-CODE_AW){1'b0}}) &&
                   (wdata[CODE_AW:0] >= CODE_LEN_MIN[CODE_AW:0]) && (wdata[CODE_AW:0] <= LEN[CODE_AW:0]);
    // CODE_WR_ADDR: bits 8:0 the word index in a code, bit 9 selects the data code's memory
    reg [9:0]  code_addr_r;
    reg        load;
    reg        restart;  // CH_CTRL bit 1: one clock, beside the enable of the same write
    reg        code_we;
    reg [15:0] missed;
    assign code_addr = code_addr_r;

    // a code word is passed on if the build has the word: within the memory's size
    // (CODE_LEN chips, whatever the length of the channel's own code), and
    // in the data code's memory only where there is one. Only a word passed on advances the
    // address, so the word index stops one past a memory's last word; that is at most 511
    // (the core's guard on CODE_LEN), so it never carries into the memory select
    wire code_word_ok = ({23'd0, code_addr[8:0]} < CODE_WORDS) &&
                        ((DATA_CODE != 0) || !code_addr[9]);
    always @(posedge clk) begin
        load    <= 1'b0;
        restart <= 1'b0;
        code_we <= 1'b0;
        if (rst) begin
            en <= 1'b0; insel <= 1'b0; carr_step <= 32'd0; code_step <= 34'd0;
            carr_stage <= 32'd0; code_hi_stage <= 2'd0; integ <= 5'd1;
            carr_ph <= 32'd0; code_frac <= 32'd0; chip_q <= {(CODE_AW+2){1'b0}};
            spacing <= 2'd1; code_addr_r <= 10'd0; code_last <= CODE_LAST;
        end else if (sel) begin
            case (off)
                // the input is taken from a write that finds the channel disabled, the one
                // that enables it included; a field of 2 or 3 names no input and is left out
                C_CH_CTRL: begin
                    en <= wdata[0];
                    restart <= wdata[1];
                    if (!en && !wdata[3]) insel <= wdata[2];
                end
                C_CARR_STEP: carr_stage <= wdata;
                C_CODE_STEP_HI: code_hi_stage <= wdata[1:0];
                C_CODE_STEP: begin  // the steps land together, as the model's set_steps
                    carr_step <= carr_stage;
                    code_step <= {code_hi_stage, wdata};
                end
                C_CH_INTEG: integ <= (wdata == 32'd0) ? 5'd1 :
                                     (wdata > 32'd20) ? 5'd20 : wdata[4:0];
                C_CARR_PHASE: if (!en) begin
                    carr_ph <= wdata; load <= 1'b1;
                end
                C_CODE_PHASE_FRAC: if (!en) begin
                    code_frac <= wdata; load <= 1'b1;
                end
                // a quarter-chip index within the code: its chip index is at most code_last
                C_CODE_CHIP: if (!en && chip_ok) begin
                    chip_q <= wdata[CODE_AW+1:0]; load <= 1'b1;
                end
                // the length: the code phase goes to the code's start with it, in the channel
                // and in the copies here, so that no chip index past a shorter code is left
                C_CH_CODE_LEN: if (!en && len_ok) begin
                    code_last <= wdata[CODE_AW-1:0] - 1'b1;
                    code_frac <= 32'd0; chip_q <= {(CODE_AW+2){1'b0}}; load <= 1'b1;
                end
                C_SPACING_Q: spacing <= wdata[1:0];
                C_CODE_WR_ADDR: code_addr_r <= wdata[9:0];
                // taken while disabled only: the chip cache is filled again in the clocks
                // after an enable. A word the build lacks is dropped
                C_CODE_WR_DATA: if (!en && code_word_ok) begin
                    code_we <= 1'b1;
                    code_addr_r <= code_addr_r + 10'd1;
                end
                default: ;
            endcase
        end
    end

    wire dump, started;
    wire [31:0] epoch, meas_carr, meas_frac, meas_epoch;
    wire [CODE_AW+1:0] meas_chip;
    wire [ACC_W-1:0] ie, qe, ip, qp, il, ql, ipd, qpd;

    // a dump sets the pending bit (and counts a miss if it was still set); an
    // acknowledgment clears it if it carries the count of the dump in the holding
    // registers; a dump in the same clock as an acknowledgment wins
    always @(posedge clk) begin
        if (rst) begin pending <= 1'b0; missed <= 16'd0; end
        else if (dump) begin
            pending <= 1'b1;
            if (pending) missed <= missed + 16'd1;
        end else if (ack && (wdata == epoch)) pending <= 1'b0;
    end

    // sample_cnt on the clock the first sample goes in is that sample's index
    always @(posedge clk) begin
        if (rst) start <= 48'd0;
        else if (started) start <= sample_cnt;
    end

    channel #(
        .CODE_LEN(CODE_LEN), .CODE_AW(CODE_AW), .ACC_W(ACC_W), .DATA_CODE(DATA_CODE)
    ) ch (
        .clk(clk), .rst(rst),
        .sample_valid(sample_valid), .sample(insel ? sample1 : sample0),
        .sample_iq(input_fmt[insel]),
        .enable(en),  // the global enable gates sample_valid instead, so it never restarts the channel's enable guard
        .restart(restart), .integ(integ), .code_last(code_last), .started(started),
        .carr_step(carr_step), .code_step(code_step), .spacing_q(spacing),
        .load_phase(load), .carr_phase_in(carr_ph), .code_frac_in(code_frac),
        .chip_q_in(chip_q),
        .code_we(code_we), .code_wsel(code_wsel), .code_waddr(code_waddr),
        .code_wdata(code_wdata),
        .meas_strobe(meas_strobe),
        .meas_carr_phase(meas_carr), .meas_code_frac(meas_frac),
        .meas_epoch(meas_epoch), .meas_chip_q(meas_chip),
        .dump(dump),
        .ie(ie), .qe(qe), .ip(ip), .qp(qp), .il(il), .ql(ql), .ipd(ipd), .qpd(qpd),
        .epoch(epoch)
    );

    // ---- readback ---------------------------------------------------------------------------
    function [31:0] sext;
        input [ACC_W-1:0] v;
        sext = {{(32-ACC_W){v[ACC_W-1]}}, v};
    endfunction

    // DUMP_TAIL: the slot's number and the low half of the dump count, so that a burst is
    // whole when its two ends agree and is this slot's when the tail says so
    localparam [7:0] SLOT = K;
    wire [31:0] tail = {SLOT, 8'd0, epoch[15:0]};

    always @* begin
        rdata = 32'd0;
        case (off)
            C_CH_CTRL: rdata = {29'd0, insel, 1'b0, en};
            C_CH_START_SAMPLE_LO: rdata = start[31:0];
            C_CH_START_SAMPLE_HI: rdata = {16'd0, start[47:32]};
            // the step and phase words are write-only: the live phase is read through
            // the measurement latch, and reading them back would cost a third of the
            // channel's mux
            C_SPACING_Q: rdata = {30'd0, spacing};
            C_CODE_WR_ADDR: rdata = {22'd0, code_addr_r};
            // the dump count again right before the sums: the head of a dump burst
            C_DUMP_CNT, C_DUMP_HEAD: rdata = epoch;
            C_DUMP_MISSED: rdata = {16'd0, missed};
            C_CH_INTEG: rdata = {27'd0, integ};
            C_IE: rdata = sext(ie);
            C_QE: rdata = sext(qe);
            C_IP: rdata = sext(ip);
            C_QP: rdata = sext(qp);
            C_IL: rdata = sext(il);
            C_QL: rdata = sext(ql);
            C_IPD: rdata = (DATA_CODE != 0) ? sext(ipd) : tail;
            C_QPD: rdata = (DATA_CODE != 0) ? sext(qpd) : tail;
            C_MEAS_CODE_PHASE_FRAC: rdata = meas_frac;
            C_MEAS_CODE_CHIP: rdata = {{(30-CODE_AW){1'b0}}, meas_chip};
            C_MEAS_CARR_PHASE: rdata = meas_carr;
            C_MEAS_DUMP_CNT: rdata = meas_epoch;
            C_CH_CODE_LEN: rdata = {{(32-CODE_AW){1'b0}}, code_last} + 32'd1;
            // the rest of the dump block, after the build's sums, reads the tail: a burst
            // from DUMP_HEAD that is as long as the build's own, or longer up to the
            // block's last word, ends on it
            default: if (off > C_QPD && off <= C_DUMP_BLOCK_END) rdata = tail;
        endcase
    end
endmodule
