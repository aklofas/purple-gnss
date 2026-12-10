`timescale 1ns/1ps
// The receiver core: N tracking channels behind a 16-bit-address / 32-bit-data register
// bus, with the global registers, the sample source mux (front-end pins or the playback
// RAM), a 48-bit count of the valid samples and an event input stamped with that count. The
// link_* inputs are the SPI slave's error counters, read back as LINK_STATUS. The register
// map is documented in
// fpga/README.md and mirrored by fpgamodel.regmap.
//
// Bus: a write lands on the clock edge where bus_we is high; a read presents bus_rdata on
// the edge after bus_re. Unmapped addresses read zero and ignore writes. Up to 16 channels
// at 0x1000 + k * 0x100.
// Every channel is built alike: CODE_LEN chips per code and, with DATA_CODE = 1, a second
// code with its two prompt sums. The build says what it is in CODE_LEN, N_SUMS and
// CODE_EPOCHS, and a dump is read as one burst of N_SUMS + 2 words.
// A soft reset clears every register and counter but leaves the RAM contents (playback
// samples and code chips) in place.
module rx_core #(
    parameter N_CHANNELS = 1,
    parameter CODE_LEN   = 1023,
    parameter CODE_AW    = ($clog2(CODE_LEN) > 6) ? $clog2(CODE_LEN) : 6,
    parameter ACC_W      = 25,
    parameter PB_DEPTH   = 147456,
    parameter DATA_CODE  = 0
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        pin_valid,
    input  wire [1:0]  pin_sample,
    input  wire        pll_lock,
    input  wire        evt_in,
    input  wire [15:0] link_bad_frames,
    input  wire [7:0]  link_overruns,
    input  wire [7:0]  link_underruns,
    input  wire [15:0] bus_addr,
    input  wire [31:0] bus_wdata,
    input  wire        bus_we,
    input  wire        bus_re,
    output reg  [31:0] bus_rdata,
    output wire        link_clear,   // a soft reset: the slave zeroes its error counters
    output wire        dump_irq
);
    localparam PB_AW = $clog2(PB_DEPTH / 16);
    localparam [31:0] ID_VALUE = 32'h50474E53;
    localparam [31:0] VERSION  = 32'h000F0400;  // map 4.0; bits 16 to 19: measurement latch,
                                                // CH_START_SAMPLE, quad SPI link, event stamp
    localparam N_SUMS     = (DATA_CODE != 0) ? 8 : 6;  // correlator sums per dump
    localparam CODE_WORDS = (CODE_LEN + 31) / 32;
    // the map has 16 channel slots, and CODE_WR_ADDR addresses 512 words of a code
    generate
        if (N_CHANNELS > 16) begin : g_n_channels_guard
            $error("N_CHANNELS above 16 is not supported: the map has 16 channel slots");
        end
        if (CODE_LEN > 16384) begin : g_code_len_guard
            $error("CODE_LEN above 16384 is not supported: CODE_WR_ADDR addresses 512 words");
        end
    endgenerate

    // register offsets, named as in fpgamodel.regmap (the bench checks the two agree)
    localparam [11:0] A_ID = 12'h000, A_VERSION = 12'h001, A_CTRL = 12'h002, A_STATUS = 12'h003,
                      A_SAMPLE_CNT_LO = 12'h004, A_SAMPLE_CNT_HI = 12'h005,
                      A_DUMP_PENDING = 12'h006, A_DUMP_CLEAR = 12'h007, A_MEAS_TRIG = 12'h008,
                      A_MEAS_PERIOD = 12'h009, A_N_CHANNELS = 12'h00A, A_PLAYBACK_CTRL = 12'h00B,
                      A_PLAYBACK_LEN = 12'h00C, A_PB_DEPTH = 12'h00D, A_MEAS_SEQ = 12'h00E,
                      A_LINK_STATUS = 12'h00F, A_PB_ADDR = 12'h100, A_PB_DATA = 12'h101,
                      A_EVT_CTRL = 12'h200, A_EVT_SEQ = 12'h201, A_EVT_SAMPLE_LO = 12'h202,
                      A_EVT_SAMPLE_HI = 12'h203, A_EVT_MISSED = 12'h204,
                      A_CODE_LEN = 12'h010, A_N_SUMS = 12'h011, A_CODE_EPOCHS = 12'h012;
    localparam [7:0] C_CH_CTRL = 8'h00, C_CH_START_SAMPLE_LO = 8'h01, C_CH_START_SAMPLE_HI = 8'h02,
                     C_CARR_STEP = 8'h03, C_CODE_STEP = 8'h04, C_CARR_PHASE = 8'h05,
                     C_CODE_PHASE_FRAC = 8'h06, C_CODE_CHIP = 8'h07, C_SPACING_Q = 8'h08,
                     C_CODE_WR_ADDR = 8'h09, C_CODE_WR_DATA = 8'h0A, C_EPOCH = 8'h0B,
                     C_DUMP_MISSED = 8'h0C, C_CH_INTEG = 8'h0D, C_CODE_STEP_HI = 8'h0E,
                     C_EPOCH_HEAD = 8'h0F, C_IE = 8'h10, C_QE = 8'h11, C_IP = 8'h12, C_QP = 8'h13,
                     C_IL = 8'h14, C_QL = 8'h15, C_IPD = 8'h16, C_QPD = 8'h17,
                     C_DUMP_BLOCK_END = 8'h2F, C_MEAS_CODE_PHASE_FRAC = 8'h30,
                     C_MEAS_CODE_CHIP = 8'h31, C_MEAS_CARR_PHASE = 8'h32, C_MEAS_EPOCH = 8'h33,
                     C_MEAS_SAMPLE_LO = 8'h34, C_MEAS_SAMPLE_HI = 8'h35;

    // ---- decode ----------------------------------------------------------------------
    wire        glob     = bus_addr[15:12] == 4'h0;
    wire        chsel    = bus_addr[15:12] == 4'h1;
    wire [3:0]  ch_k     = bus_addr[11:8];
    wire [7:0]  ch_off   = bus_addr[7:0];
    wire [11:0] g_off    = bus_addr[11:0];
    wire        ch_valid = chsel && ({28'd0, ch_k} < N_CHANNELS);
    wire        wr_g     = bus_we && glob;
    wire        wr_c     = bus_we && ch_valid;

    // ---- global state --------------------------------------------------------------------
    reg soft_rst;
    wire rst_i = rst | soft_rst;
    assign link_clear = soft_rst;
    reg g_enable, source, sample_iq, evt_enable, evt_falling;
    reg [31:0] meas_period, pb_len, pb_addr;
    reg trig_pending;
    reg pb_start, pb_we;
    reg [31:0] pb_wdata;
    reg [PB_AW-1:0] pb_waddr;
    wire pb_running, pb_done, pb_valid;
    wire [1:0] pb_sample;

    always @(posedge clk) begin
        soft_rst <= wr_g && (g_off == A_CTRL) && bus_wdata[1];
        pb_start <= 1'b0;
        pb_we    <= 1'b0;
        if (rst_i) begin
            g_enable <= 1'b0; source <= 1'b0; sample_iq <= 1'b0;
            evt_enable <= 1'b0; evt_falling <= 1'b0;
            meas_period <= 32'd0; pb_len <= 32'd0; pb_addr <= 32'd0;
        end else if (wr_g) begin
            case (g_off)
                A_CTRL: begin
                    g_enable <= bus_wdata[0]; source <= bus_wdata[2]; sample_iq <= bus_wdata[3];
                end
                A_MEAS_PERIOD: meas_period <= bus_wdata;
                A_PLAYBACK_CTRL: pb_start <= bus_wdata[0];
                A_PLAYBACK_LEN: pb_len <= bus_wdata;
                A_PB_ADDR: pb_addr <= bus_wdata;
                A_EVT_CTRL: begin evt_enable <= bus_wdata[0]; evt_falling <= bus_wdata[1]; end
                A_PB_DATA: if (pb_addr < PB_DEPTH / 16) begin  // past the RAM: dropped
                    pb_we <= 1'b1; pb_wdata <= bus_wdata; pb_waddr <= pb_addr[PB_AW-1:0];
                    pb_addr <= pb_addr + 32'd1;
                end
                default: ;
            endcase
        end
    end

    playback #(.PB_DEPTH(PB_DEPTH)) pb (
        .clk(clk), .rst(rst_i),
        .wr_we(pb_we), .wr_addr(pb_waddr), .wr_data(pb_wdata),
        .start(pb_start), .len(pb_len),
        .out_valid(pb_valid), .out_sample(pb_sample), .running(pb_running), .done(pb_done)
    );

    // ---- sample source and count ---------------------------------------------------------
    wire       src_valid  = g_enable && (source ? pb_valid : pin_valid);
    wire [1:0] src_sample = source ? pb_sample : pin_sample;
    reg [47:0] sample_cnt;
    always @(posedge clk) begin
        if (rst_i) sample_cnt <= 48'd0;
        else if (src_valid) sample_cnt <= sample_cnt + 48'd1;
    end

    // ---- event stamp ----------------------------------------------------------------------
    wire [31:0] evt_seq, evt_missed;
    wire [47:0] evt_stamp;
    event_stamp evt (
        .clk(clk), .rst(rst_i), .enable(evt_enable), .falling(evt_falling), .evt_in(evt_in),
        .sample_valid(src_valid), .sample_cnt(sample_cnt),
        .seq(evt_seq), .stamp(evt_stamp), .missed(evt_missed)
    );

    // ---- measurement strobe: with the next valid sample after a MEAS_TRIG write, or every
    // MEAS_PERIOD valid samples counted from the MEAS_PERIOD write; all channels latch at once ----
    reg [31:0] period_cnt, meas_seq;  // meas_seq: strobes so far, read around the latch words
    reg [47:0] meas_sample;
    wire periodic_hit = (meas_period != 32'd0) && (period_cnt >= meas_period);
    wire meas_strobe  = src_valid && (trig_pending || periodic_hit);
    always @(posedge clk) begin
        if (rst_i) begin
            trig_pending <= 1'b0; period_cnt <= 32'd0; meas_sample <= 48'd0; meas_seq <= 32'd0;
        end else begin
            if ((wr_g && (g_off == A_MEAS_PERIOD)) || (meas_period == 32'd0)) period_cnt <= 32'd0;
            else if (src_valid) period_cnt <= periodic_hit ? 32'd1 : period_cnt + 32'd1;
            if (src_valid) begin
                if (meas_strobe) begin
                    meas_sample  <= sample_cnt;
                    meas_seq     <= meas_seq + 32'd1;
                    trig_pending <= 1'b0;
                end
            end
            // after the strobe's clear: a trigger written on the clock of a strobe asks for
            // the next valid sample, not for the one being latched
            if (wr_g && (g_off == A_MEAS_TRIG) && bus_wdata[0]) trig_pending <= 1'b1;
        end
    end

    // ---- channels ------------------------------------------------------------------------
    localparam KW = (N_CHANNELS > 1) ? $clog2(N_CHANNELS) : 1;
    reg        ch_en        [0:N_CHANNELS-1];
    reg [31:0] ch_carr_step [0:N_CHANNELS-1];
    reg [31:0] ch_carr_stage [0:N_CHANNELS-1];  // CARR_STEP and CODE_STEP_HI wait here until
    reg [1:0]  ch_code_hi_stage [0:N_CHANNELS-1];  // the CODE_STEP write commits all three
    reg [33:0] ch_code_step [0:N_CHANNELS-1];
    reg [4:0]  ch_integ     [0:N_CHANNELS-1];
    reg [47:0] ch_start     [0:N_CHANNELS-1];   // sample count at the first accepted sample
    reg [31:0] ch_carr_ph   [0:N_CHANNELS-1];
    reg [31:0] ch_code_frac [0:N_CHANNELS-1];
    reg [CODE_AW+1:0] ch_chip_q [0:N_CHANNELS-1];
    reg [1:0]  ch_spacing   [0:N_CHANNELS-1];
    // CODE_WR_ADDR: bits 8:0 the word index in a code, bit 9 selects the data code's memory
    reg [9:0]  ch_code_addr [0:N_CHANNELS-1];
    reg        ch_load      [0:N_CHANNELS-1];
    reg        ch_code_we   [0:N_CHANNELS-1];
    reg        pending      [0:N_CHANNELS-1];
    reg [15:0] missed       [0:N_CHANNELS-1];
    // one write lands per clock, so the code word and its address are shared by all channels
    reg [31:0] code_wdata_r;
    reg [CODE_AW-6:0] code_waddr_r;
    reg        code_wsel_r;
    always @(posedge clk) if (wr_c && (ch_off == C_CODE_WR_DATA)) begin
        code_wdata_r <= bus_wdata;
        code_waddr_r <= ch_code_addr[ch_k[KW-1:0]][CODE_AW-6:0];
        code_wsel_r  <= ch_code_addr[ch_k[KW-1:0]][9];
    end

    wire [N_CHANNELS-1:0]       ch_dump, ch_started;
    wire [32*N_CHANNELS-1:0]    ch_epoch, ch_meas_carr, ch_meas_frac, ch_meas_epoch;
    wire [(CODE_AW+2)*N_CHANNELS-1:0] ch_meas_chip;
    wire [ACC_W*N_CHANNELS-1:0] ch_ie, ch_qe, ch_ip, ch_qp, ch_il, ch_ql;
    wire [ACC_W*N_CHANNELS-1:0] ch_ipd, ch_qpd;
    reg  [N_CHANNELS-1:0]       pending_vec;

    genvar k;
    generate for (k = 0; k < N_CHANNELS; k = k + 1) begin : g
        wire sel = wr_c && (ch_k == k);
        // a code word is passed on if the build has the word: within the code's length, and
        // in the data code's memory only where there is one
        wire code_word_ok = ({23'd0, ch_code_addr[k][8:0]} < CODE_WORDS) &&
                            ((DATA_CODE != 0) || !ch_code_addr[k][9]);
        always @(posedge clk) begin
            ch_load[k]    <= 1'b0;
            ch_code_we[k] <= 1'b0;
            if (rst_i) begin
                ch_en[k] <= 1'b0; ch_carr_step[k] <= 32'd0; ch_code_step[k] <= 34'd0;
                ch_carr_stage[k] <= 32'd0; ch_code_hi_stage[k] <= 2'd0; ch_integ[k] <= 5'd1;
                ch_carr_ph[k] <= 32'd0; ch_code_frac[k] <= 32'd0; ch_chip_q[k] <= {(CODE_AW+2){1'b0}};
                ch_spacing[k] <= 2'd1; ch_code_addr[k] <= 10'd0;
            end else if (sel) begin
                case (ch_off)
                    C_CH_CTRL: ch_en[k] <= bus_wdata[0];
                    C_CARR_STEP: ch_carr_stage[k] <= bus_wdata;
                    C_CODE_STEP_HI: ch_code_hi_stage[k] <= bus_wdata[1:0];
                    C_CODE_STEP: begin  // the steps land together, as the model's set_steps
                        ch_carr_step[k] <= ch_carr_stage[k];
                        ch_code_step[k] <= {ch_code_hi_stage[k], bus_wdata};
                    end
                    C_CH_INTEG: ch_integ[k] <= (bus_wdata == 32'd0) ? 5'd1 :
                                               (bus_wdata > 32'd20) ? 5'd20 : bus_wdata[4:0];
                    C_CARR_PHASE: if (!ch_en[k]) begin
                        ch_carr_ph[k] <= bus_wdata; ch_load[k] <= 1'b1;
                    end
                    C_CODE_PHASE_FRAC: if (!ch_en[k]) begin
                        ch_code_frac[k] <= bus_wdata; ch_load[k] <= 1'b1;
                    end
                    C_CODE_CHIP: if (!ch_en[k] && bus_wdata < 4 * CODE_LEN) begin  // valid index
                        ch_chip_q[k] <= bus_wdata[CODE_AW+1:0]; ch_load[k] <= 1'b1;
                    end
                    C_SPACING_Q: ch_spacing[k] <= bus_wdata[1:0];
                    C_CODE_WR_ADDR: ch_code_addr[k] <= bus_wdata[9:0];
                    C_CODE_WR_DATA: if (!ch_en[k]) begin  // the chip cache refreshes while disabled
                        ch_code_we[k] <= code_word_ok;  // a word the build lacks: dropped
                        ch_code_addr[k] <= ch_code_addr[k] + 10'd1;
                    end
                    default: ;
                endcase
            end
        end

        // a dump sets the pending bit (and counts a miss if it was still set); the clear
        // register clears it; a dump in the same clock as a clear wins
        always @(posedge clk) begin
            if (rst_i) begin pending[k] <= 1'b0; missed[k] <= 16'd0; end
            else if (ch_dump[k]) begin
                pending[k] <= 1'b1;
                if (pending[k]) missed[k] <= missed[k] + 16'd1;
            end else if (wr_g && (g_off == A_DUMP_CLEAR) && bus_wdata[k]) pending[k] <= 1'b0;
        end
        always @* pending_vec[k] = pending[k];

        // sample_cnt on the clock the first sample goes in is that sample's index
        always @(posedge clk) begin
            if (rst_i) ch_start[k] <= 48'd0;
            else if (ch_started[k]) ch_start[k] <= sample_cnt;
        end

        channel #(
            .CODE_LEN(CODE_LEN), .CODE_AW(CODE_AW), .ACC_W(ACC_W), .DATA_CODE(DATA_CODE)
        ) ch (
            .clk(clk), .rst(rst_i),
            .sample_valid(src_valid), .sample(src_sample), .sample_iq(sample_iq),
            .enable(ch_en[k]),  // the global enable gates src_valid instead, so it never restarts the channel's enable guard
            .integ(ch_integ[k]), .started(ch_started[k]),
            .carr_step(ch_carr_step[k]), .code_step(ch_code_step[k]), .spacing_q(ch_spacing[k]),
            .load_phase(ch_load[k]), .carr_phase_in(ch_carr_ph[k]), .code_frac_in(ch_code_frac[k]),
            .chip_q_in(ch_chip_q[k]),
            .code_we(ch_code_we[k]), .code_wsel(code_wsel_r), .code_waddr(code_waddr_r),
            .code_wdata(code_wdata_r),
            .meas_strobe(meas_strobe),
            .meas_carr_phase(ch_meas_carr[k*32 +: 32]), .meas_code_frac(ch_meas_frac[k*32 +: 32]),
            .meas_epoch(ch_meas_epoch[k*32 +: 32]), .meas_chip_q(ch_meas_chip[k*(CODE_AW+2) +: CODE_AW+2]),
            .dump(ch_dump[k]),
            .ie(ch_ie[k*ACC_W +: ACC_W]), .qe(ch_qe[k*ACC_W +: ACC_W]),
            .ip(ch_ip[k*ACC_W +: ACC_W]), .qp(ch_qp[k*ACC_W +: ACC_W]),
            .il(ch_il[k*ACC_W +: ACC_W]), .ql(ch_ql[k*ACC_W +: ACC_W]),
            .ipd(ch_ipd[k*ACC_W +: ACC_W]), .qpd(ch_qpd[k*ACC_W +: ACC_W]),
            .epoch(ch_epoch[k*32 +: 32])
        );
    end endgenerate

    assign dump_irq = |pending_vec;

    // ---- readback ---------------------------------------------------------------------------
    function [31:0] sext;
        input [ACC_W-1:0] v;
        sext = {{(32-ACC_W){v[ACC_W-1]}}, v};
    endfunction
    wire [KW-1:0] rk = ch_valid ? ch_k[KW-1:0] : {KW{1'b0}};

    always @(posedge clk) begin
        if (bus_re) begin
            bus_rdata <= 32'd0;
            if (glob) begin
                case (g_off)
                    A_ID: bus_rdata <= ID_VALUE;
                    A_VERSION: bus_rdata <= VERSION;
                    A_CTRL: bus_rdata <= {28'd0, sample_iq, source, 1'b0, g_enable};
                    A_STATUS: bus_rdata <= {29'd0, pb_done, pb_running, pll_lock};
                    A_SAMPLE_CNT_LO: bus_rdata <= sample_cnt[31:0];
                    A_SAMPLE_CNT_HI: bus_rdata <= {16'd0, sample_cnt[47:32]};
                    A_DUMP_PENDING: bus_rdata <= {{(32-N_CHANNELS){1'b0}}, pending_vec};
                    A_MEAS_PERIOD: bus_rdata <= meas_period;
                    A_N_CHANNELS: bus_rdata <= N_CHANNELS;
                    A_PLAYBACK_LEN: bus_rdata <= pb_len;
                    A_PB_DEPTH: bus_rdata <= PB_DEPTH;
                    A_MEAS_SEQ: bus_rdata <= meas_seq;
                    A_LINK_STATUS: bus_rdata <= {link_underruns, link_overruns, link_bad_frames};
                    A_PB_ADDR: bus_rdata <= pb_addr;
                    A_EVT_CTRL: bus_rdata <= {30'd0, evt_falling, evt_enable};
                    A_EVT_SEQ: bus_rdata <= evt_seq;
                    A_EVT_SAMPLE_LO: bus_rdata <= evt_stamp[31:0];
                    A_EVT_SAMPLE_HI: bus_rdata <= {16'd0, evt_stamp[47:32]};
                    A_EVT_MISSED: bus_rdata <= evt_missed;
                    A_CODE_LEN: bus_rdata <= CODE_LEN;
                    A_N_SUMS: bus_rdata <= N_SUMS;
                    A_CODE_EPOCHS: bus_rdata <= 32'd1;  // an epoch is a whole code period
                    default: ;
                endcase
            end else if (ch_valid) begin
                case (ch_off)
                    C_CH_CTRL: bus_rdata <= {31'd0, ch_en[rk]};
                    C_CH_START_SAMPLE_LO: bus_rdata <= ch_start[rk][31:0];
                    C_CH_START_SAMPLE_HI: bus_rdata <= {16'd0, ch_start[rk][47:32]};
                    // the step and phase words are write-only: the live phase is read through
                    // the measurement latch, and reading them back would cost a third of the
                    // channel's mux
                    C_SPACING_Q: bus_rdata <= {30'd0, ch_spacing[rk]};
                    C_CODE_WR_ADDR: bus_rdata <= {22'd0, ch_code_addr[rk]};
                    // EPOCH again on both sides of the sums: one burst brackets them
                    C_EPOCH, C_EPOCH_HEAD: bus_rdata <= ch_epoch[rk*32 +: 32];
                    C_DUMP_MISSED: bus_rdata <= {16'd0, missed[rk]};
                    C_CH_INTEG: bus_rdata <= {27'd0, ch_integ[rk]};
                    C_IE: bus_rdata <= sext(ch_ie[rk*ACC_W +: ACC_W]);
                    C_QE: bus_rdata <= sext(ch_qe[rk*ACC_W +: ACC_W]);
                    C_IP: bus_rdata <= sext(ch_ip[rk*ACC_W +: ACC_W]);
                    C_QP: bus_rdata <= sext(ch_qp[rk*ACC_W +: ACC_W]);
                    C_IL: bus_rdata <= sext(ch_il[rk*ACC_W +: ACC_W]);
                    C_QL: bus_rdata <= sext(ch_ql[rk*ACC_W +: ACC_W]);
                    C_IPD: bus_rdata <= (DATA_CODE != 0) ? sext(ch_ipd[rk*ACC_W +: ACC_W])
                                                         : ch_epoch[rk*32 +: 32];
                    C_QPD: bus_rdata <= (DATA_CODE != 0) ? sext(ch_qpd[rk*ACC_W +: ACC_W])
                                                         : ch_epoch[rk*32 +: 32];
                    C_MEAS_CODE_PHASE_FRAC: bus_rdata <= ch_meas_frac[rk*32 +: 32];
                    C_MEAS_CODE_CHIP:
                        bus_rdata <= {{(30-CODE_AW){1'b0}},
                                      ch_meas_chip[rk*(CODE_AW+2) +: CODE_AW+2]};
                    C_MEAS_CARR_PHASE: bus_rdata <= ch_meas_carr[rk*32 +: 32];
                    C_MEAS_EPOCH: bus_rdata <= ch_meas_epoch[rk*32 +: 32];
                    C_MEAS_SAMPLE_LO: bus_rdata <= meas_sample[31:0];
                    C_MEAS_SAMPLE_HI: bus_rdata <= {16'd0, meas_sample[47:32]};
                    // the rest of the dump block, after the build's sums, reads EPOCH: a burst
                    // from EPOCH_HEAD that is as long as the build's own, or longer, ends on it
                    default: if (ch_off > C_QPD && ch_off <= C_DUMP_BLOCK_END)
                        bus_rdata <= ch_epoch[rk*32 +: 32];
                endcase
            end
        end
    end
endmodule
