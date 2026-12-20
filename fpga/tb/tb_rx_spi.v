`timescale 1ns/1ps
// Bench wrapper around rx_spi: streams 2-bit samples from samples.hex (16 per 32-bit word,
// read when `load` rises) into input 0's live sample pins, one per clock, and with them the
// samples of samples1.hex (read when `load1` rises) into input 1's; input 1 is held at 0
// until then. With `pause_en` the stream stops before sample `pause_at` (`paused`) until
// `pause_en` falls. Test-only.
module tb_rx_spi #(
    parameter N_CHANNELS = 1,
    parameter CODE_LEN = 10230,
    parameter DATA_CODE = 1,
    parameter MAX_WORDS = 5_000_000
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        load,
    input  wire        load1,
    input  wire [31:0] n_samples,
    input  wire        stream_en,
    input  wire        pause_en,
    input  wire [31:0] pause_at,
    output wire        paused,
    output reg  [31:0] consumed,
    output wire        done,
    input  wire        spi_sck,
    input  wire        spi_cs_n,
    input  wire [3:0]  spi_io_i,
    output wire [3:0]  spi_io_o,
    output wire [3:0]  spi_io_oe,
    input  wire        evt_in,
    output wire        dump_irq
);
    reg [31:0] mem [0:MAX_WORDS-1];
    always @(posedge load) $readmemh("samples.hex", mem);
    reg [31:0] mem1 [0:MAX_WORDS-1];
    reg        loaded1 = 1'b0;
    always @(posedge load1) begin
        $readmemh("samples1.hex", mem1);
        loaded1 <= 1'b1;
    end

    assign done = consumed == n_samples;
    assign paused = pause_en && (consumed == pause_at);
    wire valid = stream_en && !done && !paused;
    wire [31:0] word = mem[consumed[$clog2(MAX_WORDS)+3:4]];
    wire [1:0] sample = word[consumed[3:0] * 2 +: 2];
    wire [31:0] word1 = mem1[consumed[$clog2(MAX_WORDS)+3:4]];
    wire [1:0] sample1 = loaded1 ? word1[consumed[3:0] * 2 +: 2] : 2'b00;
    always @(posedge clk) begin
        if (rst) consumed <= 32'd0;
        else if (valid) consumed <= consumed + 32'd1;
    end

    rx_spi #(.N_CHANNELS(N_CHANNELS), .CODE_LEN(CODE_LEN), .DATA_CODE(DATA_CODE)) rx (
        .clk(clk), .rst(rst),
        .spi_sck(spi_sck), .spi_cs_n(spi_cs_n),
        .spi_io_i(spi_io_i), .spi_io_o(spi_io_o), .spi_io_oe(spi_io_oe),
        .pin_valid(valid), .pin_sample0(sample), .pin_sample1(sample1), .pll_lock(1'b1),
        .evt_in(evt_in),
        .dump_irq(dump_irq)
    );
endmodule
