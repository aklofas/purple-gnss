`timescale 1ns/1ps
// One GNSS tracking channel: carrier wipe-off with a 3-level local oscillator, early /
// prompt / late code correlation at a tap spacing of one or two quarter chips,
// integrate-and-dump every integ code periods (1 to 20). Everything with a feedback loop
// lives in software.
//
// Samples are two bits: real {sign, mag} (values +/-1, +/-3) or, while sample_iq is high,
// complex {real part negative, imaginary part negative} with each part +/-1; the mixer forms
// the sample times the replica exp(-j phase). A build with DATA_CODE = 1 holds a second code
// of the same length (the data component of a signal with a pilot), written with code_wsel
// high, and correlates the mixed sample with its chip at the chip index into ipd and qpd,
// which dump with the six sums; without it they read zero and code_wsel is ignored.
// Samples count only while sample_valid is high
// and the channel is active: enable takes effect eight clocks after it rises, and the channel
// spends them re-reading the chips around its code phase, so a phase load or code write
// followed at once by enable is still exact. A code write while enabled would leave those
// cached chips stale, so the core only passes code writes to a disabled channel. The code is
// held in a memory of CODE_LEN bits in 32-bit words (bit set = chip value -1), written over
// code_we. The code itself is the memory's first code_last + 1 chips: code_last, the code's
// last chip index, may change only while the channel is disabled, and a phase load must
// follow it before the next enable; after a reset the channel counts on CODE_LEN - 1. The
// code phase is a chip index (0 to code_last) and a 34-bit fraction of a chip; each sample
// adds code_step, chips per sample x 2^34, so the index advances at most once per sample and
// the sample rate must exceed the chip rate. On the ports the phase is split as the register
// map has it: the quarter-chip index {chip index, top two fraction bits} and the low 32
// fraction bits. The index passing the code's end ends a
// code period and copies the step inputs into the active NCO steps, and every integ periods
// it also dumps the sums (eight with DATA_CODE), raises dump for one clock, increments epoch and
// takes a new integ (0 acts as 1, more than 20 as 20). While not active, disabled or in the
// eight clocks after enable rises, the step and integ inputs are copied every clock, so a
// value there takes effect at once; a bus write reaches the inputs a clock late, so seven
// clocks from the bus. started is high with the first sample the channel accepts after each
// enable.
// load_phase, honored only while disabled, sets the NCO accumulators directly and leaves the
// running sums alone, so the first dump after a phase load on a channel that ran before
// carries that earlier partial period.
// restart, a pulse, starts the integration again. On an active channel the code period under
// way becomes the last of its integration: its end dumps as any integration's end does, and
// the pulse takes effect after a sample that goes in on its edge. On a channel that is not
// active, disabled or in the clocks after enable rose, the count of periods is zeroed and so
// are the running sums, once the samples still in the pipeline have been added and a dump
// among them has landed, two clocks at most; the dumped sums and epoch stay. A restart
// that waits for its period's end survives a disable and is dropped by a restart of the
// second kind.
// meas_strobe, raised with a sample, latches the NCO
// phases, chip index and epoch count as they stood before that sample into the meas_*
// outputs; every channel sees the same strobe, so the latched states are simultaneous.
//
// Timing: a sample taken at clock edge E shows in a dump raised two edges later (the bench
// wrapper's DUMP_LATENCY).
module channel #(
    parameter CODE_LEN = 10230,
    parameter CODE_AW  = ($clog2(CODE_LEN) > 6) ? $clog2(CODE_LEN) : 6,  // chip index width, at least
                                                                         // one 32-chip word's worth
    parameter ACC_W    = 25,                 // holds a dump of 2,796,202 full-scale samples
    parameter DATA_CODE = 1                  // 1: a second code with its prompt sums
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        sample_valid,
    input  wire [1:0]  sample,            // {sign, mag}, or {re < 0, im < 0} with sample_iq
    input  wire        sample_iq,
    input  wire        enable,
    input  wire        restart,           // start the integration again
    input  wire [4:0]  integ,             // code periods per dump
    input  wire [CODE_AW-1:0] code_last,  // chips per code period, less one
    output wire        started,
    input  wire [31:0] carr_step,
    input  wire [33:0] code_step,         // chips per sample, x 2^34
    input  wire [1:0]  spacing_q,         // early/late offset in quarter chips: 1 or 2
    input  wire        load_phase,
    input  wire [31:0] carr_phase_in,
    input  wire [31:0] code_frac_in,
    input  wire [CODE_AW+1:0] chip_q_in,  // quarter-chip index
    input  wire        code_we,
    input  wire        code_wsel,         // the write goes to the data code
    input  wire [CODE_AW-6:0] code_waddr, // 32-chip word index within the code
    input  wire [31:0] code_wdata,
    input  wire        meas_strobe,
    output reg         dump,
    output reg  signed [ACC_W-1:0] ie, qe, ip, qp, il, ql,
    output wire signed [ACC_W-1:0] ipd, qpd,  // the data code's prompt sums
    output reg  [31:0] epoch,
    output wire [31:0] meas_carr_phase,
    output wire [31:0] meas_code_frac,
    output wire [31:0] meas_epoch,
    output wire [CODE_AW+1:0] meas_chip_q
);
    localparam CODE_WORDS = (CODE_LEN + 31) / 32;

    // ---- code memory and the chips around the current one ---------------------------
    (* syn_ramstyle = "block_ram" *) reg [31:0] code_mem [0:CODE_WORDS-1];
    wire code_we_d = (DATA_CODE != 0) && code_we && code_wsel;
    always @(posedge clk) if (code_we && !code_we_d) code_mem[code_waddr] <= code_wdata;

    reg  [CODE_AW-1:0] rd_idx;  // combinational: the chip to read on this clock
    reg  [31:0] rd_word;
    reg  [4:0]  rd_bit;
    always @(posedge clk) begin
        rd_word <= code_mem[rd_idx[CODE_AW-1:5]];
        rd_bit  <= rd_idx[4:0];
    end
    wire rd_data = rd_word[rd_bit];  // the chip at the index presented a clock earlier

    reg [31:0] carr_acc, carr_step_a;
    reg [33:0] code_frac, code_step_a;
    reg [CODE_AW-1:0] chip_idx;
    wire [CODE_AW+1:0] chip_q = {chip_idx, code_frac[33:32]};
    reg [31:0] epoch0;  // dumps so far, counted where the wrap happens (epoch lags it by the pipeline)
    reg [4:0]  integ_a, period_cnt;  // active periods per dump; periods done since the last dump
    wire [4:0] integ_c = (integ == 5'd0) ? 5'd1 : (integ > 5'd20) ? 5'd20 : integ;
    // the memory's last chip index at the index's width, so that the arithmetic below has
    // one width whatever width a parameter override gives CODE_LEN
    localparam [31:0] LEN = CODE_LEN;
    localparam [CODE_AW-1:0] IDX_LAST = LEN[CODE_AW-1:0] - 1'b1;  // CODE_LEN - 1
    localparam [CODE_AW-1:0] IDX_0 = {CODE_AW{1'b0}}, IDX_1 = IDX_0 + 1'b1, IDX_2 = IDX_1 + 1'b1,
                             IDX_3 = IDX_2 + 1'b1;
    // chips left in the period after the one at the index: code_last - chip_idx, counted down
    // beside the index, so the code's end is a comparison with a constant
    reg  [CODE_AW-1:0] left;
    wire [CODE_AW-1:0] idx_prev  = (chip_idx == IDX_0) ? code_last : chip_idx - IDX_1;
    wire left0 = left == IDX_0, left1 = left == IDX_1, left2 = left == IDX_2;
    wire [CODE_AW-1:0] idx_next  = left0 ? IDX_0 : chip_idx + IDX_1;
    wire [CODE_AW-1:0] idx_next2 = left0 ? IDX_1 : left1 ? IDX_0 : chip_idx + IDX_2;
    wire [CODE_AW-1:0] idx_next3 = left0 ? IDX_2 : left1 ? IDX_1 : left2 ? IDX_0 : chip_idx + IDX_3;

    wire [34:0] code_sum = {1'b0, code_frac} + {1'b0, code_step_a};
    wire chip_inc = code_sum[34];
    wire wrap     = chip_inc && left0;
    reg  restart_pend;  // the period under way is the last of its integration
    wire dump_now = wrap && ((period_cnt + 5'd1 >= integ_a) || restart_pend);

    // enable is honored READY_CLOCKS after it rises; until then the chip neighbors refresh
    reg [3:0] ready_cnt;
    localparam [3:0] READY_CLOCKS = 4'd8;
    always @(posedge clk) begin
        if (rst || !enable) ready_cnt <= 4'd0;
        else if (ready_cnt != READY_CLOCKS) ready_cnt <= ready_cnt + 4'd1;
    end
    wire active = enable && (ready_cnt == READY_CLOCKS);
    wire v0     = sample_valid && active;

    reg accepted;  // a sample went in since the channel became active
    always @(posedge clk) begin
        if (rst || !active) accepted <= 1'b0;
        else if (v0) accepted <= 1'b1;
    end
    assign started = v0 && !accepted;

    // ---- integration restart ---------------------------------------------------------
    // zero_req waits for the pipeline: it is raised only while the channel is not active,
    // when the last samples taken are at most two clocks from the sums and no new one is
    // taken before the sums are zeroed, so none of them is added after. A restart in the
    // last of the eight clocks an enable takes zeroes the sums on the clock that takes the
    // first new sample, which reaches them two clocks later
    reg  s1_v, s2_v;
    reg  zero_req;
    wire restart_now = restart && !active;
    wire zero_sums   = zero_req && !s1_v && !s2_v;
    always @(posedge clk) begin
        if (rst) begin
            restart_pend <= 1'b0; zero_req <= 1'b0;
        end else begin
            if (restart && active) restart_pend <= 1'b1;
            else if (restart_now || (v0 && dump_now)) restart_pend <= 1'b0;
            if (restart_now) zero_req <= 1'b1;
            else if (zero_sums) zero_req <= 1'b0;
        end
    end

    // c_prev / c_cur / c_next hold the chips at chip_idx - 1, chip_idx, chip_idx + 1, and
    // rd_data the one at chip_idx + 2: while active the code memory is read at two past the
    // chip index as it will stand after this clock, so the chip that becomes c_next at an
    // advance is there even when the index advances on every clock. In the eight clocks
    // after enable rises the read walks chip_idx - 1, chip_idx and chip_idx + 1 into the
    // three registers and then rests on chip_idx + 2.
    reg c_prev, c_cur, c_next;
    wire advance = v0 && chip_inc;
    always @* begin
        if (active) rd_idx = advance ? idx_next3 : idx_next2;
        else case (ready_cnt)
            4'd0:    rd_idx = idx_prev;
            4'd1:    rd_idx = chip_idx;
            4'd2:    rd_idx = idx_next;
            default: rd_idx = idx_next2;
        endcase
    end
    always @(posedge clk) begin
        if (advance) begin
            c_prev <= c_cur;
            c_cur  <= c_next;
            c_next <= rd_data;
        end else if (!active) begin
            case (ready_cnt)
                4'd1: c_prev <= rd_data;
                4'd2: c_cur  <= rd_data;
                4'd3: c_next <= rd_data;
                default: ;
            endcase
        end
    end

    // ---- stage 0: NCOs and tap selection ---------------------------------------------
    wire [1:0] sp = (spacing_q == 2'd2) ? 2'd2 : 2'd1;
    wire [2:0] qf_plus  = {1'b0, code_frac[33:32]} + {1'b0, sp};
    wire tap_e = (qf_plus > 3'd3) ? c_next : c_cur;
    wire tap_l = (code_frac[33:32] < sp) ? c_prev : c_cur;

    reg        s1_dump, s1_iq;
    reg [2:0]  s1_ph;
    reg [1:0]  s1_sample;
    reg        s1_e, s1_p, s1_l;
    always @(posedge clk) begin
        s1_v    <= 1'b0;
        s1_dump <= 1'b0;
        if (rst) begin
            carr_acc <= 32'd0; code_frac <= 34'd0; chip_idx <= {CODE_AW{1'b0}};
            left <= IDX_LAST;
            carr_step_a <= 32'd0; code_step_a <= 34'd0; epoch0 <= 32'd0;
            integ_a <= 5'd1; period_cnt <= 5'd0;
        end else begin
            if (!active) begin
                carr_step_a <= carr_step;
                code_step_a <= code_step;
                integ_a     <= integ_c;
            end
            if (restart_now) period_cnt <= 5'd0;
            if (load_phase && !enable) begin
                carr_acc <= carr_phase_in;
                code_frac <= {chip_q_in[1:0], code_frac_in};
                chip_idx  <= chip_q_in[CODE_AW+1:2];
                left      <= code_last - chip_q_in[CODE_AW+1:2];
            end else if (v0) begin
                s1_v      <= 1'b1;
                s1_dump   <= dump_now;
                s1_ph     <= carr_acc[31:29];
                s1_sample <= sample;
                s1_iq     <= sample_iq;
                s1_e      <= tap_e;
                s1_p      <= c_cur;
                s1_l      <= tap_l;
                carr_acc  <= carr_acc + carr_step_a;
                code_frac <= code_sum[33:0];
                if (chip_inc) begin
                    chip_idx <= idx_next;
                    left     <= left0 ? code_last : left - IDX_1;
                end
                if (wrap) begin
                    carr_step_a <= carr_step;
                    code_step_a <= code_step;
                    period_cnt  <= dump_now ? 5'd0 : period_cnt + 5'd1;
                end
                if (dump_now) begin
                    integ_a <= integ_c;
                    epoch0  <= epoch0 + 32'd1;
                end
            end
        end
    end

    // ---- stage 1: 3-level LO and mixer ------------------------------------------------
    // LO phase p covers the octant centered on (p + 0.5) * 45 degrees; cos/sin in {+/-1, +/-2}.
    reg lo_c_neg, lo_c_big, lo_s_neg, lo_s_big;
    always @* case (s1_ph)                                                         //  cos sin
        3'd0:    begin lo_c_neg = 0; lo_c_big = 1; lo_s_neg = 0; lo_s_big = 0; end //   2   1
        3'd1:    begin lo_c_neg = 0; lo_c_big = 0; lo_s_neg = 0; lo_s_big = 1; end //   1   2
        3'd2:    begin lo_c_neg = 1; lo_c_big = 0; lo_s_neg = 0; lo_s_big = 1; end //  -1   2
        3'd3:    begin lo_c_neg = 1; lo_c_big = 1; lo_s_neg = 0; lo_s_big = 0; end //  -2   1
        3'd4:    begin lo_c_neg = 1; lo_c_big = 1; lo_s_neg = 1; lo_s_big = 0; end //  -2  -1
        3'd5:    begin lo_c_neg = 1; lo_c_big = 0; lo_s_neg = 1; lo_s_big = 1; end //  -1  -2
        3'd6:    begin lo_c_neg = 0; lo_c_big = 0; lo_s_neg = 1; lo_s_big = 1; end //   1  -2
        default: begin lo_c_neg = 0; lo_c_big = 1; lo_s_neg = 1; lo_s_big = 0; end //   2  -1
    endcase

    // product of a {+/-1, +/-3} sample and a {+/-1, +/-2} LO value: +/-1, 2, 3 or 6
    function signed [4:0] prod(input s_neg, input s_big, input l_neg, input l_big);
        reg [2:0] m;
        begin
            m = s_big ? (l_big ? 3'd6 : 3'd3) : (l_big ? 3'd2 : 3'd1);
            prod = (s_neg ^ l_neg) ? -$signed({2'b0, m}) : $signed({2'b0, m});
        end
    endfunction

    // a complex sample (I, Q), each part +/-1, times the replica (cos, -sin):
    // (I cos + Q sin, Q cos - I sin), +/-1 or +/-3 since |cos| and |sin| differ
    wire signed [2:0] lo_c = lo_c_neg ? (lo_c_big ? -3'sd2 : -3'sd1) : (lo_c_big ? 3'sd2 : 3'sd1);
    wire signed [2:0] lo_s = lo_s_neg ? (lo_s_big ? -3'sd2 : -3'sd1) : (lo_s_big ? 3'sd2 : 3'sd1);
    wire signed [2:0] i_cos = s1_sample[1] ? -lo_c : lo_c;
    wire signed [2:0] i_sin = s1_sample[1] ? -lo_s : lo_s;
    wire signed [2:0] q_cos = s1_sample[0] ? -lo_c : lo_c;
    wire signed [2:0] q_sin = s1_sample[0] ? -lo_s : lo_s;
    wire signed [4:0] iq_i = {{2{i_cos[2]}}, i_cos} + {{2{q_sin[2]}}, q_sin};
    wire signed [4:0] iq_q = {{2{q_cos[2]}}, q_cos} - {{2{i_sin[2]}}, i_sin};

    reg s2_dump, s2_e, s2_p, s2_l;
    reg signed [4:0] mix_i, mix_q;
    always @(posedge clk) begin
        s2_v    <= s1_v && !rst;
        s2_dump <= s1_dump;
        s2_e <= s1_e; s2_p <= s1_p; s2_l <= s1_l;
        // a real sample times the replica exp(-j phase): (s cos, -s sin)
        mix_i <= s1_iq ? iq_i :  prod(s1_sample[1], s1_sample[0], lo_c_neg, lo_c_big);
        mix_q <= s1_iq ? iq_q : -prod(s1_sample[1], s1_sample[0], lo_s_neg, lo_s_big);
    end

    // ---- stage 2: correlate and dump ------------------------------------------------
    reg signed [ACC_W-1:0] a_ie, a_qe, a_ip, a_qp, a_il, a_ql;
    wire signed [ACC_W-1:0] mi = {{(ACC_W-5){mix_i[4]}}, mix_i};
    wire signed [ACC_W-1:0] mq = {{(ACC_W-5){mix_q[4]}}, mix_q};
    wire signed [ACC_W-1:0] n_ie = a_ie + (s2_e ? -mi : mi);
    wire signed [ACC_W-1:0] n_qe = a_qe + (s2_e ? -mq : mq);
    wire signed [ACC_W-1:0] n_ip = a_ip + (s2_p ? -mi : mi);
    wire signed [ACC_W-1:0] n_qp = a_qp + (s2_p ? -mq : mq);
    wire signed [ACC_W-1:0] n_il = a_il + (s2_l ? -mi : mi);
    wire signed [ACC_W-1:0] n_ql = a_ql + (s2_l ? -mq : mq);

    always @(posedge clk) begin
        dump <= 1'b0;
        if (rst) begin
            a_ie <= 0; a_qe <= 0; a_ip <= 0; a_qp <= 0; a_il <= 0; a_ql <= 0;
            ie <= 0; qe <= 0; ip <= 0; qp <= 0; il <= 0; ql <= 0;
            epoch <= 32'd0;
        end else if (s2_v) begin
            if (s2_dump) begin
                ie <= n_ie; qe <= n_qe; ip <= n_ip; qp <= n_qp; il <= n_il; ql <= n_ql;
                a_ie <= 0; a_qe <= 0; a_ip <= 0; a_qp <= 0; a_il <= 0; a_ql <= 0;
                dump  <= 1'b1;
                epoch <= epoch0;  // counted at the dump's wrap, two clocks ahead of this dump
            end else begin
                a_ie <= n_ie; a_qe <= n_qe; a_ip <= n_ip; a_qp <= n_qp; a_il <= n_il; a_ql <= n_ql;
            end
        end else if (zero_sums) begin
            a_ie <= 0; a_qe <= 0; a_ip <= 0; a_qp <= 0; a_il <= 0; a_ql <= 0;
        end
    end

    // ---- the data code: its chip at the chip index, correlated beside the prompt ----------
    // d_cur / d_next hold the data chips at chip_idx and chip_idx + 1, kept as c_cur and
    // c_next are from a second memory read at the same index.
    generate if (DATA_CODE != 0) begin : g_data
        (* syn_ramstyle = "block_ram" *) reg [31:0] data_mem [0:CODE_WORDS-1];
        always @(posedge clk) if (code_we_d) data_mem[code_waddr] <= code_wdata;
        reg [31:0] rd_word_d;
        always @(posedge clk) rd_word_d <= data_mem[rd_idx[CODE_AW-1:5]];
        wire rd_data_d = rd_word_d[rd_bit];

        reg d_cur, d_next;
        always @(posedge clk) begin
            if (advance) begin
                d_cur  <= d_next;
                d_next <= rd_data_d;
            end else if (!active) begin
                case (ready_cnt)
                    4'd2: d_cur  <= rd_data_d;
                    4'd3: d_next <= rd_data_d;
                    default: ;
                endcase
            end
        end

        reg s1_d, s2_d;
        always @(posedge clk) begin
            if (v0) s1_d <= d_cur;
            s2_d <= s1_d;
        end

        reg signed [ACC_W-1:0] a_ipd, a_qpd, r_ipd, r_qpd;
        wire signed [ACC_W-1:0] n_ipd = a_ipd + (s2_d ? -mi : mi);
        wire signed [ACC_W-1:0] n_qpd = a_qpd + (s2_d ? -mq : mq);
        always @(posedge clk) begin
            if (rst) begin
                a_ipd <= 0; a_qpd <= 0; r_ipd <= 0; r_qpd <= 0;
            end else if (s2_v) begin
                if (s2_dump) begin
                    r_ipd <= n_ipd; r_qpd <= n_qpd;
                    a_ipd <= 0; a_qpd <= 0;
                end else begin
                    a_ipd <= n_ipd; a_qpd <= n_qpd;
                end
            end else if (zero_sums) begin
                a_ipd <= 0; a_qpd <= 0;
            end
        end
        assign ipd = r_ipd;
        assign qpd = r_qpd;
    end else begin : g_no_data
        assign ipd = {ACC_W{1'b0}};
        assign qpd = {ACC_W{1'b0}};
    end endgenerate

    // ---- measurement latch: the state before the strobed sample ----------------------
    reg [31:0] meas_carr_r, meas_frac_r, meas_epoch_r;
    reg [CODE_AW+1:0] meas_chip_r;
    always @(posedge clk) begin
        if (rst) begin
            meas_carr_r <= 32'd0; meas_frac_r <= 32'd0; meas_epoch_r <= 32'd0;
            meas_chip_r <= {(CODE_AW+2){1'b0}};
        end else if (meas_strobe) begin
            meas_carr_r  <= carr_acc;
            meas_frac_r  <= code_frac[31:0];
            meas_chip_r  <= chip_q;
            meas_epoch_r <= epoch0;
        end
    end
    assign meas_carr_phase = meas_carr_r;
    assign meas_code_frac  = meas_frac_r;
    assign meas_epoch      = meas_epoch_r;
    assign meas_chip_q     = meas_chip_r;
endmodule
