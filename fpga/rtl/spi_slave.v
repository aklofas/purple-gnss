`timescale 1ns/1ps
// SPI slave (mode 0, MSB first, CS active low) driving the register bus, clocked by SCK.
//
// Frame: a five-byte header on lane 0 (a command byte, a 16-bit word address, a word count,
// which is 1 to 255, or 0 for 256, and a check byte: the CRC-8 of the four bytes before it,
// polynomial 0x07 from 0xFF), then that many 32-bit words, high byte first. Command bit 7
// is write, bit 6 auto-increments the word address, bit 5 puts the data on all four lanes
// (high nibble first, lane 3 the most significant bit) instead of lane 0 in and lane 1 out,
// and bits 4:0 must be the signature 00001. A frame without the signature, as one shifted
// by one, two or three clocks ahead of the command byte always is, or with a check byte that does
// not match, is ignored to its end and counted once (the signature is compared at the
// command byte, the check byte at the header's end). A read has eight dummy clocks between
// the header and the data, in which the slave does not drive, and after its words the
// slave sends a CRC-16 (polynomial 0x1021 from 0xFFFF, over the five header bytes as it
// received them and the words as it sent them, high byte first) and a closing byte, the
// complement of the CRC's low byte as sent. The slave drives lane 1, or all four, only
// while it sends read data and this tail. A write's words are followed by the same CRC-16
// from the master, over the header and the words. The words before the last are queued
// for the bus as they arrive; the last is held back and is queued on the clock edge that
// brings the last bit of a matching CRC-16, or not at all. The fabric side writes the
// queued words in order, each a few of its clocks after its SCK edge. After a write's
// CRC-16 or a read's closing byte the slave ignores SCK until the frame ends.
//
// The frame logic runs on SCK itself (inputs taken on the rising edge, outputs changed on
// the falling edge). A frame ends, and a partial word is dropped, when CS has stayed high
// over three fabric clock edges in a row; the frame logic is then held in reset until CS
// falls. High pulses on CS shorter than a fabric clock period therefore do not end a
// frame, at its very start or on one clock edge after another either: with several lanes
// switching at once on a marginal ground, such pulses happen. CS falling starts the next
// frame at once, and the lanes are released by CS itself, not by the reset.
// Two small FIFOs cross to the fabric clock. Requests carry the frame's command and
// address, then each write word; the fabric side issues the writes in order. For a read
// the fabric side fetches the word at the address as soon as the request arrives and the
// frame's other words as the response FIFO has room, the address advancing per word in
// auto-increment mode: never a word past the ones the header announced, and all of them
// when the master takes each in time (after an underrun, or once the frame is cut short,
// no word is taken from the FIFO, and the fetching stops when it is full). A read that the
// master cuts short or discards has fetched all the same: nothing on the bus may react to
// a read.
//
// Rates. The first read word has to cross within the eight dummy clocks: up to five fabric
// clocks for the request to cross and the bus to answer, then two SCK clocks for the
// answer to cross back, so six SCK periods must be longer than five fabric clock periods
// plus the routing and setup of the two crossings (a few nanoseconds in a placed build). A
// word that is not there in time is sent as zero, with every word after it in that frame,
// the frame's CRC-16 is sent with every bit inverted (so the closing byte is the low byte
// of the right one), and the frame is counted as an underrun. A request finding its
// FIFO full (the fabric takes one per clock, so only a stalled fabric clock does this) is
// dropped with every later request of that frame, since a later word would land on an
// earlier one's address, and the frame is counted as an overrun.
//
// CS must stay high for at least five fabric clocks between frames, with SCK idle, so
// that every frame end is seen, and fall at least one SCK period before the first rising
// edge of SCK. A shorter gap is undefined and nothing counts it. As the logic stands: with
// at most two fabric clock edges in the gap no frame end is seen, and a frame that has had
// its words ignores the next frame's clocks (one cut short takes them for its own: a write
// as data; a read drives its lanes again as soon as CS is low, all four after a four-lane
// read, against the master's next header); from three edges on the next frame is its own.
// If the fabric clock stops between the third and the fourth, the response FIFO is cleared
// on this side only and shows words of the read before: a read that finds one waiting when
// its header ends is answered as an underrun. For as long as the fabric clock does not
// run, no frame end is seen at all. SCK edges between the CS rise and the third edge still
// clock the frame: a partial word is dropped only if SCK is idle.
//
// The pulse tolerance is for the framing only: CS releases the lanes for a pulse's length,
// so read data sampled under one is not the slave's, and nothing counts it.
//
// wr_failed counts the write frames whose last word did not reach the bus: a CRC-16 that
// did not match, a frame that ended after its header and before its CRC-16 was complete, a
// word that found the request FIFO full. The fabric side counts it, from the count in the
// header: a write frame that is followed by a frame end, or by the next header, with words
// still owed. A write whose header itself found the FIFO full is not seen there, and is an
// overrun only.
//
// bad_frames, overruns, underruns and wr_failed count frames modulo their widths, so that
// two reads can be compared for as long as the core runs; clr zeroes them. An overrun
// is any request refused, a read's command and address included; an underrun is a response
// FIFO found empty when a word of the frame is taken, which happens at the last bit of the
// word before it (the last dummy clock for the first), or a response found waiting when a
// read's header ends (the answer to an earlier frame). An event still crossing from the SCK
// domain when clr comes counts after it. rst resets
// both clock domains and must not come while a frame is in flight: frames during it are
// ignored without a count, and one under way when it ends is parsed from where it stands.
// The slave has no ready signal; a master reads ID and VERSION until both are right, then
// soft-resets.
module spi_slave (
    input  wire        clk,
    input  wire        rst,
    input  wire        clr,
    input  wire        sck,
    input  wire        cs_n,
    input  wire [3:0]  io_i,
    output wire [3:0]  io_o,
    output wire [3:0]  io_oe,
    output reg  [15:0] bus_addr,
    output reg  [31:0] bus_wdata,
    output reg         bus_we,
    output reg         bus_re,
    input  wire [31:0] bus_rdata,
    output reg  [15:0] bad_frames,
    output reg  [7:0]  overruns,
    output reg  [7:0]  underruns,
    output reg  [15:0] wr_failed
);
    // The frame end: CS high over three fabric clock edges in a row. The chain counts them
    // and CS low clears it by itself, without a clock, so pulses shorter than a fabric clock
    // never add up, and none finds a reset still armed from the frame before. Its last flop
    // is the SCK domain's reset, which CS falling therefore releases at once. The fabric side
    // takes the same condition one flop earlier, behind a synchronizer for the edge that
    // comes without the clock: it sees the end one fabric clock after the SCK domain, and
    // for two more after CS has fallen. rst resets both domains.
    /* verilator lint_off SYNCASYNCNET */
    reg [2:0] cs_held;
    always @(posedge clk or negedge cs_n) begin
        if (!cs_n) cs_held <= 3'b000;
        else       cs_held <= {cs_held[1:0], 1'b1};
    end
    wire frame_rst = cs_held[2] | rst;

    reg [1:0] end_q;
    always @(posedge clk) end_q <= {end_q[0], cs_held[1]};

    wire        req_full, req_empty, resp_full, resp_empty;
    wire [32:0] req_rdata;
    wire [31:0] resp_rdata;

    // ================= SCK domain =================================================
    localparam [2:0] P_HEADER = 3'd0, P_DUMMY = 3'd1, P_READ = 3'd2, P_WRITE = 3'd3,
                     P_IGNORE = 3'd4, P_TAIL = 3'd5, P_WCRC = 3'd6;
    reg [2:0]  phase;
    reg [5:0]  cnt;       // clocks into the header, the dummy phase or the current word
    reg [31:0] sh;        // the bits coming in; a write's last word while its CRC-16 arrives
    reg        c_read, c_incr, c_quad;
    reg [7:0]  crc8;      // over the header's first four bytes, then shifted out bit by bit
    reg        chk_ok;    // every bit so far of the check byte, or of a write's CRC-16,
                          // was the one computed here
    reg [7:0]  words_left;  // words of the frame after the one under way
    reg [15:0] crc16;     // over the header and the words, as received or as sent; shifted
                          // out bit by bit against a write's CRC-16
    reg        starved;   // a read word was not there: zeros until the frame ends
    reg        dropped;   // a request found its FIFO full: none after it until the frame ends
    reg [31:0] hold;      // the next word to send, taken over on the falling edge
    reg        load, drive;
    reg [31:0] osr;       // the word going out, shifted on the falling edge

    wire [7:0]  cmd_now   = {sh[6:0], io_i[0]};
    wire        sig_bad   = (phase == P_HEADER) && (cnt == 6'd7) && (cmd_now[4:0] != 5'b00001);
    wire [31:0] word_now  = c_quad ? {sh[27:0], io_i} : {sh[30:0], io_i[0]};
    wire        word_last = c_quad ? (cnt[2:0] == 3'd7) : (cnt == 6'd31);
    wire        hdr_done  = (phase == P_HEADER) && (cnt == 6'd39);
    // the check byte is compared a bit per clock, so that on the header's last edge the
    // path from the pin to the request FIFO is one comparison
    wire        chk_good  = chk_ok && (io_i[0] == crc8[7]);
    wire        hdr_bad   = sig_bad || (hdr_done && !chk_good);
    // a read that finds a word waiting when its header ends: the fabric side missed the
    // frame end before it (its clock stood). The read is answered as an underrun
    wire        stale     = hdr_done && chk_good && c_read && !resp_empty;
    wire        frame_last = words_left == 8'd0;
    wire        wr_word   = (phase == P_WRITE) && word_last;
    wire        rd_end    = (phase == P_READ) && word_last && frame_last;
    wire        rd_pop    = ((phase == P_DUMMY) && (cnt[2:0] == 3'd7))
                         || ((phase == P_READ) && word_last && !frame_last);

    // the CRC-16 takes the bits in the order one lane carries them, four per clock on four
    // lanes: the header's and a write's words from the pins, a read's words as they stand
    // on the outputs
    function [15:0] crc16_bit(input [15:0] c, input b);
        crc16_bit = {c[14:0], 1'b0} ^ ((c[15] ^ b) ? 16'h1021 : 16'h0000);
    endfunction
    function [15:0] crc16_nibble(input [15:0] c, input [3:0] n);
        crc16_nibble = crc16_bit(crc16_bit(crc16_bit(crc16_bit(c, n[3]), n[2]), n[1]), n[0]);
    endfunction
    wire [15:0] crc_sent  = c_quad ? crc16_nibble(crc16, osr[31:28]) : crc16_bit(crc16, osr[31]);
    wire [15:0] crc_rcvd  = c_quad ? crc16_nibble(crc16, io_i) : crc16_bit(crc16, io_i[0]);
    // a write's CRC-16 is compared as it arrives, like the check byte: on the frame's last
    // edge the path from the pins to the request FIFO is one comparison per lane
    wire        crc_match = c_quad ? (io_i == crc16[15:12]) : (io_i[0] == crc16[15]);
    wire        crc_last  = c_quad ? (cnt[1:0] == 2'd3) : (cnt[3:0] == 4'd15);
    wire        wr_last   = (phase == P_WCRC) && crc_last && chk_ok && crc_match;
    // what follows a read's words: the CRC-16, inverted after an underrun, and the
    // complement of its low byte as sent
    wire [15:0] tail_crc  = starved ? ~crc_sent : crc_sent;
    wire        tail_last = c_quad ? (cnt[2:0] == 3'd5) : (cnt == 6'd23);

    // a request is written on the very edge that brings its last bit. At the header's last
    // edge sh holds the address, the count and seven bits of the check byte
    wire        req_we    = ((hdr_done && chk_good) || (wr_word && !frame_last) || wr_last)
                         && !dropped;
    wire [32:0] req_wdata = hdr_done ? {1'b1, 6'd0, sh[14:7], c_read, c_incr, sh[30:15]}
                          : (phase == P_WCRC) ? {1'b0, sh} : {1'b0, word_now};

    always @(posedge sck or posedge frame_rst) begin
        if (frame_rst) begin
            phase <= P_HEADER; cnt <= 6'd0;
            c_read <= 1'b0; c_incr <= 1'b0; c_quad <= 1'b0;
            crc8 <= 8'hFF; chk_ok <= 1'b1; crc16 <= 16'hFFFF;
            starved <= 1'b0; dropped <= 1'b0; load <= 1'b0; drive <= 1'b0;
        end else begin
            load <= 1'b0;
            if (req_we && req_full) dropped <= 1'b1;
            case (phase)
                P_HEADER: begin
                    sh    <= {sh[30:0], io_i[0]};
                    cnt   <= cnt + 6'd1;
                    crc16 <= crc16_bit(crc16, io_i[0]);
                    if (!cnt[5]) begin        // command, address, count: into the CRC
                        crc8 <= {crc8[6:0], 1'b0} ^ ((crc8[7] ^ io_i[0]) ? 8'h07 : 8'h00);
                    end else begin            // the check byte: against the CRC, high bit first
                        crc8   <= {crc8[6:0], 1'b0};
                        chk_ok <= chk_good;
                    end
                    if (cnt == 6'd7) begin
                        c_read <= !cmd_now[7]; c_incr <= cmd_now[6]; c_quad <= cmd_now[5];
                        if (sig_bad) phase <= P_IGNORE;
                    end
                    if (hdr_done) begin
                        phase      <= !chk_good ? P_IGNORE : c_read ? P_DUMMY : P_WRITE;
                        cnt        <= 6'd0;
                        words_left <= sh[14:7] - 8'd1;
                        // no word of this frame can be waiting yet: its request leaves
                        // on this edge. One that is there is an earlier read's
                        if (stale) starved <= 1'b1;
                    end
                end
                P_WRITE: begin
                    sh    <= word_now;
                    cnt   <= word_last ? 6'd0 : cnt + 6'd1;
                    crc16 <= crc_rcvd;
                    if (word_last) begin
                        words_left <= words_left - 8'd1;
                        if (frame_last) phase <= P_WCRC;  // the last word waits in sh
                    end
                end
                P_WCRC: begin
                    cnt    <= cnt + 6'd1;
                    crc16  <= c_quad ? {crc16[11:0], 4'd0} : {crc16[14:0], 1'b0};
                    chk_ok <= chk_ok && crc_match;
                    if (crc_last) phase <= P_IGNORE;
                end
                P_DUMMY, P_READ: begin
                    cnt <= (rd_pop || rd_end) ? 6'd0 : cnt + 6'd1;
                    if (phase == P_READ) crc16 <= crc_sent;
                    if ((phase == P_READ) && word_last) words_left <= words_left - 8'd1;
                    if (rd_end) begin         // the last word is out: the tail follows it
                        phase <= P_TAIL;
                        load  <= 1'b1;
                        hold  <= {tail_crc, ~tail_crc[7:0], 8'd0};
                    end
                    if (rd_pop) begin
                        phase <= P_READ;
                        drive <= 1'b1;
                        load  <= 1'b1;
                        if (resp_empty || starved) begin
                            hold    <= 32'd0;
                            starved <= 1'b1;
                        end else begin
                            hold <= resp_rdata;
                        end
                    end
                end
                P_TAIL: begin
                    cnt <= cnt + 6'd1;
                    if (tail_last) begin      // the closing byte is out: let go of the lanes
                        phase <= P_IGNORE;
                        drive <= 1'b0;
                    end
                end
                default: ;  // P_IGNORE: a rejected header or a finished frame, until it ends
            endcase
        end
    end

    // read data out, changed on the falling edge
    reg        oe_r;
    always @(negedge sck or posedge frame_rst) begin
        if (frame_rst) begin
            oe_r <= 1'b0;
        end else begin
            oe_r <= drive;
            if (load) osr <= hold;
            else      osr <= c_quad ? {osr[27:0], 4'b0000} : {osr[30:0], 1'b0};
        end
    end
    assign io_o  = c_quad ? osr[31:28] : {2'b00, osr[31], 1'b0};
    assign io_oe = (!oe_r || cs_n) ? 4'b0000 : c_quad ? 4'b1111 : 4'b0010;

    // events, counted per frame in gray code for the fabric side to follow (exact for up to
    // 255 of a kind between two fabric clock edges); they outlive the frame
    reg [7:0] bad_bin, bad_gray, ovr_bin, ovr_gray, und_bin, und_gray;
    wire [7:0] bad_next = bad_bin + 8'd1;
    wire [7:0] ovr_next = ovr_bin + 8'd1;
    wire [7:0] und_next = und_bin + 8'd1;
    always @(posedge sck or posedge rst) begin
        if (rst) begin
            bad_bin <= 8'd0; bad_gray <= 8'd0; ovr_bin <= 8'd0; ovr_gray <= 8'd0;
            und_bin <= 8'd0; und_gray <= 8'd0;
        end else begin
            if (hdr_bad) begin
                bad_bin <= bad_next; bad_gray <= (bad_next >> 1) ^ bad_next;
            end
            if (req_we && req_full) begin
                ovr_bin <= ovr_next; ovr_gray <= (ovr_next >> 1) ^ ovr_next;
            end
            if ((rd_pop && resp_empty && !starved) || stale) begin
                und_bin <= und_next; und_gray <= (und_next >> 1) ^ und_next;
            end
        end
    end

    // ================= fabric domain ==============================================
    // the frame end as the fabric clock has it, not the pin: it stays high for up to two
    // fabric clocks after CS has fallen
    wire cs_high = end_q[1];

    reg        rd_open, wr_open, incr_r;
    reg [15:0] addr_r;
    reg [7:0]  left;      // words the frame still owes after the next: a read's to fetch,
                          // a write's to arrive
    reg [1:0]  fetch;     // 0 idle, 1 bus_re is out, 2 the word is on bus_rdata
    wire       req_re  = !req_empty;
    wire       resp_we = rd_open && (fetch == 2'd2) && !cs_high;
    // a write frame that a frame end or the next header finds short of its words
    wire       wr_short = wr_open && (req_re ? req_rdata[32] : cs_high);

    always @(posedge clk) begin
        bus_we <= 1'b0;
        bus_re <= 1'b0;
        if (rst) begin
            rd_open <= 1'b0; wr_open <= 1'b0; incr_r <= 1'b0; addr_r <= 16'd0; fetch <= 2'd0;
        end else if (req_re) begin
            if (req_rdata[32]) begin          // a frame's command, address and count
                addr_r  <= req_rdata[15:0];
                incr_r  <= req_rdata[16];
                rd_open <= req_rdata[17];
                wr_open <= !req_rdata[17];
                left    <= req_rdata[25:18] - 8'd1;
                fetch   <= 2'd0;
                if (req_rdata[17]) begin      // a read: its first fetch goes out at once
                    bus_re   <= 1'b1;
                    bus_addr <= req_rdata[15:0];
                    fetch    <= 2'd1;
                end
            end else begin                    // a write word
                bus_we    <= 1'b1;
                bus_addr  <= addr_r;
                bus_wdata <= req_rdata[31:0];
                left      <= left - 8'd1;
                if (left == 8'd0) wr_open <= 1'b0;      // that was the frame's last word
                if (incr_r) addr_r <= addr_r + 16'd1;
            end
        end else if (cs_high) begin           // the frame is over: stop fetching (a read whose
                                              // request arrives after its end stops here too)
            rd_open <= 1'b0;
            wr_open <= 1'b0;
            fetch   <= 2'd0;
        end else if (rd_open) begin
            case (fetch)
                2'd0: if (!resp_full) begin
                    bus_re   <= 1'b1;
                    bus_addr <= addr_r;
                    fetch    <= 2'd1;
                end
                2'd1: fetch <= 2'd2;
                default: begin
                    fetch <= 2'd0;
                    left  <= left - 8'd1;
                    if (left == 8'd0) rd_open <= 1'b0;      // that was the frame's last word
                    if (incr_r) addr_r <= addr_r + 16'd1;
                end
            endcase
        end
    end

    cdc_fifo #(.WIDTH(33), .DEPTH_LOG2(2)) req (
        .wclk(sck), .wrst(rst), .we(req_we), .wdata(req_wdata), .full(req_full),
        .rclk(clk), .rrst(rst), .re(req_re), .rdata(req_rdata), .empty(req_empty)
    );
    // emptied between frames from both sides: words fetched for a read that ended are gone
    // before the next one starts
    wire resp_wrst = rst | cs_high;
    cdc_fifo #(.WIDTH(32), .DEPTH_LOG2(1)) resp (
        .wclk(clk), .wrst(resp_wrst), .we(resp_we), .wdata(bus_rdata), .full(resp_full),
        .rclk(sck), .rrst(frame_rst), .re(rd_pop && !starved), .rdata(resp_rdata),
        .empty(resp_empty)
    );

    // the event counts, followed from the SCK domain and added up modulo their widths
    function [7:0] gray_to_bin(input [7:0] g);
        gray_to_bin = g ^ (g >> 1) ^ (g >> 2) ^ (g >> 3) ^ (g >> 4) ^ (g >> 5) ^ (g >> 6)
                    ^ (g >> 7);
    endfunction
    reg [7:0] bad_s1, bad_s2, bad_seen, ovr_s1, ovr_s2, ovr_seen, und_s1, und_s2, und_seen;
    wire [7:0] bad_now = gray_to_bin(bad_s2);
    wire [7:0] bad_new = bad_now - bad_seen;
    wire [7:0] ovr_now = gray_to_bin(ovr_s2);
    wire [7:0] und_now = gray_to_bin(und_s2);
    wire [7:0] ovr_new = ovr_now - ovr_seen;
    wire [7:0] und_new = und_now - und_seen;
    always @(posedge clk) begin
        bad_s1 <= bad_gray; bad_s2 <= bad_s1;
        ovr_s1 <= ovr_gray; ovr_s2 <= ovr_s1;
        und_s1 <= und_gray; und_s2 <= und_s1;
        if (rst) begin
            // the counts on the SCK side are cleared now too: what is on its way here from
            // before the reset would be taken for new events against a cleared `*_seen`
            bad_s1 <= 8'd0; bad_s2 <= 8'd0; ovr_s1 <= 8'd0; ovr_s2 <= 8'd0;
            und_s1 <= 8'd0; und_s2 <= 8'd0;
            bad_seen <= 8'd0; ovr_seen <= 8'd0; und_seen <= 8'd0;
            bad_frames <= 16'd0; overruns <= 8'd0; underruns <= 8'd0; wr_failed <= 16'd0;
        end else begin
            bad_seen <= bad_now;
            ovr_seen <= ovr_now;
            und_seen <= und_now;
            if (clr) begin
                bad_frames <= 16'd0; overruns <= 8'd0; underruns <= 8'd0; wr_failed <= 16'd0;
            end else begin
                if (wr_short) wr_failed <= wr_failed + 16'd1;
                bad_frames <= bad_frames + {8'd0, bad_new};
                overruns   <= overruns + ovr_new;
                underruns  <= underruns + und_new;
            end
        end
    end
    /* verilator lint_on SYNCASYNCNET */
endmodule
