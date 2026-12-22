`timescale 1ns/1ps
// The receiver core: N tracking channels behind a 16-bit-address / 32-bit-data register
// bus, with the global registers, two sample inputs behind the source mux (front-end pins or
// the playback RAMs), a 48-bit count of the valid samples and an event input stamped with
// that count. Each channel takes the samples of one input, and each input has its format. The
// link_* inputs are the SPI slave's error counters, read back as LINK_STATUS and
// LINK_STATUS2. The register
// map is documented in
// fpga/README.md and mirrored by fpgamodel.regmap.
//
// Bus: a write lands on the clock edge where bus_we is high; a read presents bus_rdata on
// the edge after bus_re. Unmapped addresses read zero and ignore writes. Up to 32 channels
// at 0x1000 + k * 0x100.
// Every channel is built alike: a code memory of CODE_LEN chips and, with DATA_CODE = 1, a
// second code with its two prompt sums; each channel's code has its own length, up to the
// memory's. The build says what it is in CODE_LEN_MAX, N_SUMS and CODE_EPOCHS, and a dump is
// read as one burst of N_SUMS + 2 words.
// A soft reset clears every register and counter the master can reach but leaves the RAM
// contents (playback samples and code chips) in place. The registers that take the sample
// pins have no reset: they load on every clock, and the enable and the source select act
// where a registered sample is taken.
module rx_core #(
    parameter N_CHANNELS = 1,
    parameter CODE_LEN   = 10230,
    parameter CODE_AW    = ($clog2(CODE_LEN) > 6) ? $clog2(CODE_LEN) : 6,
    parameter ACC_W      = 25,
    parameter PB_DEPTH   = 147456,
    parameter DATA_CODE  = 1,
    parameter [31:0] BUILD_ID = 32'd0  // read back as BUILD_ID: what a build script says of the image
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        pin_valid,
    input  wire [1:0]  pin_sample0,
    input  wire [1:0]  pin_sample1,
    input  wire        pll_lock,
    input  wire        evt_in,
    input  wire [15:0] link_bad_frames,
    input  wire [7:0]  link_overruns,
    input  wire [7:0]  link_underruns,
    input  wire [15:0] link_wr_failed,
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
    localparam [31:0] VERSION  = 32'h001F0500;  // map 5.0; bits 16 to 20: measurement latch,
                                                // CH_START_SAMPLE, quad SPI link, event stamp,
                                                // checked SPI frames
    localparam N_SUMS     = (DATA_CODE != 0) ? 8 : 6;  // correlator sums per dump
    // the map has 32 channel slots, and CODE_WR_ADDR's word index, nine bits, stops one
    // past a code's last word: 511 words at most
    generate
        if (N_CHANNELS > 32) begin : g_n_channels_guard
            $error("N_CHANNELS above 32 is not supported: the map has 32 channel slots");
        end
        if (CODE_LEN > 16352) begin : g_code_len_guard
            $error("CODE_LEN above 16352 is not supported: CODE_WR_ADDR addresses 511 words");
        end
    endgenerate

    // register offsets, named as in fpgamodel.regmap (the bench checks the two agree)
    localparam [11:0] A_ID = 12'h000, A_VERSION = 12'h001, A_CTRL = 12'h002, A_STATUS = 12'h003,
                      A_SAMPLE_CNT_LO = 12'h004, A_SAMPLE_CNT_HI = 12'h005,
                      A_DUMP_PENDING = 12'h006, A_DUMP_ACK = 12'h040, A_MEAS_TRIG = 12'h008,
                      A_MEAS_PERIOD = 12'h009, A_N_CHANNELS = 12'h00A, A_PLAYBACK_CTRL = 12'h00B,
                      A_PLAYBACK_LEN = 12'h00C, A_PB_DEPTH = 12'h00D, A_MEAS_SEQ = 12'h00E,
                      A_LINK_STATUS = 12'h00F, A_PB_ADDR0 = 12'h100, A_PB_DATA0 = 12'h101,
                      A_PB_ADDR1 = 12'h110, A_PB_DATA1 = 12'h111,
                      A_EVT_CTRL = 12'h200, A_EVT_SEQ = 12'h201, A_EVT_SAMPLE_LO = 12'h202,
                      A_EVT_SAMPLE_HI = 12'h203, A_EVT_MISSED = 12'h204,
                      A_CODE_LEN_MAX = 12'h010, A_N_SUMS = 12'h011, A_CODE_EPOCHS = 12'h012,
                      A_BUILD_ID = 12'h013, A_N_INPUTS = 12'h014, A_INPUT_FMT = 12'h015,
                      A_LINK_STATUS2 = 12'h016;
    // a slot's offsets are in ch_slot.v; the core answers the measurement's sample count
    localparam [7:0] C_CODE_WR_DATA = 8'h0A, C_MEAS_SAMPLE_LO = 8'h34, C_MEAS_SAMPLE_HI = 8'h35;

    // ---- decode ----------------------------------------------------------------------
    wire        glob     = bus_addr[15:12] == 4'h0;
    // 32 slots of 0x100 words: 0 to 15 at 0x1000 to 0x1FFF, 16 to 31 at 0x2000 to 0x2FFF
    wire        chsel    = (bus_addr[15:12] == 4'h1) || (bus_addr[15:12] == 4'h2);
    wire [4:0]  ch_k     = {bus_addr[13], bus_addr[11:8]};
    wire [7:0]  ch_off   = bus_addr[7:0];
    wire [11:0] g_off    = bus_addr[11:0];
    wire        ch_valid = chsel && ({27'd0, ch_k} < N_CHANNELS);
    wire        wr_g     = bus_we && glob;
    wire        wr_c     = bus_we && ch_valid;
    // DUMP_ACK[k] at A_DUMP_ACK + k, 32 words: a slot the build lacks takes none
    wire        wr_ack   = wr_g && (g_off[11:5] == A_DUMP_ACK[11:5]);

    // ---- global state --------------------------------------------------------------------
    reg soft_rst;
    wire rst_i = rst | soft_rst;
    assign link_clear = soft_rst;
    reg g_enable, source, evt_enable, evt_falling;
    reg [1:0] input_fmt;  // bit i: input i carries complex samples
    reg [31:0] meas_period, pb_len, pb_addr0, pb_addr1;
    reg trig_pending;
    reg pb_start;
    reg [1:0] pb_we;  // one write lands per clock: the word and its address serve both RAMs
    reg [31:0] pb_wdata;
    reg [PB_AW-1:0] pb_waddr;
    wire pb_running, pb_done, pb_valid;
    wire [1:0] pb_sample0, pb_sample1;

    always @(posedge clk) begin
        soft_rst <= wr_g && (g_off == A_CTRL) && bus_wdata[1];
        pb_start <= 1'b0;
        pb_we    <= 2'b00;
        if (rst_i) begin
            g_enable <= 1'b0; source <= 1'b0; input_fmt <= 2'b00;
            evt_enable <= 1'b0; evt_falling <= 1'b0;
            meas_period <= 32'd0; pb_len <= 32'd0; pb_addr0 <= 32'd0; pb_addr1 <= 32'd0;
        end else if (wr_g) begin
            case (g_off)
                A_CTRL: begin g_enable <= bus_wdata[0]; source <= bus_wdata[2]; end
                A_INPUT_FMT: input_fmt <= bus_wdata[1:0];
                A_MEAS_PERIOD: meas_period <= bus_wdata;
                A_PLAYBACK_CTRL: pb_start <= bus_wdata[0];
                A_PLAYBACK_LEN: pb_len <= bus_wdata;
                A_PB_ADDR0: pb_addr0 <= bus_wdata;
                A_PB_ADDR1: pb_addr1 <= bus_wdata;
                A_EVT_CTRL: begin evt_enable <= bus_wdata[0]; evt_falling <= bus_wdata[1]; end
                A_PB_DATA0: if (pb_addr0 < PB_DEPTH / 16) begin  // past the RAM: dropped
                    pb_we <= 2'b01; pb_wdata <= bus_wdata; pb_waddr <= pb_addr0[PB_AW-1:0];
                    pb_addr0 <= pb_addr0 + 32'd1;
                end
                A_PB_DATA1: if (pb_addr1 < PB_DEPTH / 16) begin
                    pb_we <= 2'b10; pb_wdata <= bus_wdata; pb_waddr <= pb_addr1[PB_AW-1:0];
                    pb_addr1 <= pb_addr1 + 32'd1;
                end
                default: ;
            endcase
        end
    end

    playback #(.PB_DEPTH(PB_DEPTH)) pb (
        .clk(clk), .rst(rst_i),
        .wr_we(pb_we), .wr_addr(pb_waddr), .wr_data(pb_wdata),
        .start(pb_start), .len(pb_len),
        .out_valid(pb_valid), .out_sample0(pb_sample0), .out_sample1(pb_sample1),
        .running(pb_running), .done(pb_done)
    );

    // ---- sample source and count ---------------------------------------------------------
    // the pins pass one register here, so that one flip-flop samples each pin and every
    // channel sees its value: a sample on the pins is counted, and taken, a clock later
    reg       pin_valid_r;
    reg [1:0] pin_sample0_r, pin_sample1_r;
    always @(posedge clk) begin
        pin_valid_r   <= pin_valid;
        pin_sample0_r <= pin_sample0;
        pin_sample1_r <= pin_sample1;
    end
    wire       src_valid   = g_enable && (source ? pb_valid : pin_valid_r);
    wire [1:0] src_sample0 = source ? pb_sample0 : pin_sample0_r;
    wire [1:0] src_sample1 = source ? pb_sample1 : pin_sample1_r;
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
    // one write lands per clock, so the code word and its address are shared by all slots
    wire [10*N_CHANNELS-1:0] slot_code_addr;
    wire [32*N_CHANNELS-1:0] slot_rdata;
    wire [31:0]              pending_vec;  // bit k = slot k; 0 for a slot the build lacks
    reg [31:0] code_wdata_r;
    reg [CODE_AW-6:0] code_waddr_r;
    reg        code_wsel_r;
    always @(posedge clk) if (wr_c && (ch_off == C_CODE_WR_DATA)) begin
        code_wdata_r <= bus_wdata;
        code_waddr_r <= slot_code_addr[ch_k[KW-1:0]*10 +: CODE_AW-5];
        code_wsel_r  <= slot_code_addr[ch_k[KW-1:0]*10 + 9];
    end

    genvar k;
    generate for (k = 0; k < N_CHANNELS; k = k + 1) begin : g
        ch_slot #(
            .CODE_LEN(CODE_LEN), .CODE_AW(CODE_AW), .ACC_W(ACC_W), .DATA_CODE(DATA_CODE), .K(k)
        ) slot (
            .clk(clk), .rst(rst_i),
            .sel(wr_c && (ch_k == k)), .off(ch_off), .wdata(bus_wdata),
            .ack(wr_ack && (g_off[4:0] == k)),
            .sample_valid(src_valid), .sample0(src_sample0), .sample1(src_sample1),
            .input_fmt(input_fmt),
            .sample_cnt(sample_cnt), .meas_strobe(meas_strobe),
            .code_wsel(code_wsel_r), .code_waddr(code_waddr_r), .code_wdata(code_wdata_r),
            .code_addr(slot_code_addr[k*10 +: 10]),
            .pending(pending_vec[k]), .rdata(slot_rdata[k*32 +: 32])
        );
    end endgenerate

    generate if (N_CHANNELS < 32) begin : g_no_slot
        assign pending_vec[31:N_CHANNELS] = {(32-N_CHANNELS){1'b0}};
    end endgenerate
    assign dump_irq = |pending_vec;

    // ---- readback ---------------------------------------------------------------------------
    wire [KW-1:0] rk = ch_valid ? ch_k[KW-1:0] : {KW{1'b0}};

    always @(posedge clk) begin
        if (bus_re) begin
            bus_rdata <= 32'd0;
            if (glob) begin
                case (g_off)
                    A_ID: bus_rdata <= ID_VALUE;
                    A_VERSION: bus_rdata <= VERSION;
                    A_CTRL: bus_rdata <= {29'd0, source, 1'b0, g_enable};
                    A_STATUS: bus_rdata <= {29'd0, pb_done, pb_running, pll_lock};
                    A_SAMPLE_CNT_LO: bus_rdata <= sample_cnt[31:0];
                    A_SAMPLE_CNT_HI: bus_rdata <= {16'd0, sample_cnt[47:32]};
                    A_DUMP_PENDING: bus_rdata <= pending_vec;
                    A_MEAS_PERIOD: bus_rdata <= meas_period;
                    A_N_CHANNELS: bus_rdata <= N_CHANNELS;
                    A_PLAYBACK_LEN: bus_rdata <= pb_len;
                    A_PB_DEPTH: bus_rdata <= PB_DEPTH;
                    A_MEAS_SEQ: bus_rdata <= meas_seq;
                    A_LINK_STATUS: bus_rdata <= {link_underruns, link_overruns, link_bad_frames};
                    A_LINK_STATUS2: bus_rdata <= {16'd0, link_wr_failed};
                    A_PB_ADDR0: bus_rdata <= pb_addr0;
                    A_PB_ADDR1: bus_rdata <= pb_addr1;
                    A_EVT_CTRL: bus_rdata <= {30'd0, evt_falling, evt_enable};
                    A_EVT_SEQ: bus_rdata <= evt_seq;
                    A_EVT_SAMPLE_LO: bus_rdata <= evt_stamp[31:0];
                    A_EVT_SAMPLE_HI: bus_rdata <= {16'd0, evt_stamp[47:32]};
                    A_EVT_MISSED: bus_rdata <= evt_missed;
                    A_CODE_LEN_MAX: bus_rdata <= CODE_LEN;
                    A_N_SUMS: bus_rdata <= N_SUMS;
                    A_CODE_EPOCHS: bus_rdata <= 32'd1;  // an epoch is a whole code period
                    A_BUILD_ID: bus_rdata <= BUILD_ID;
                    A_N_INPUTS: bus_rdata <= 32'd2;
                    A_INPUT_FMT: bus_rdata <= {30'd0, input_fmt};
                    default: ;
                endcase
            end else if (ch_valid) begin
                case (ch_off)
                    C_MEAS_SAMPLE_LO: bus_rdata <= meas_sample[31:0];
                    C_MEAS_SAMPLE_HI: bus_rdata <= {16'd0, meas_sample[47:32]};
                    default: bus_rdata <= slot_rdata[rk*32 +: 32];
                endcase
            end
        end
    end
endmodule
