`timescale 1ns/1ps

module CNN_OneSample_tb;
  reg clk = 1'b0;
  reg rst_n = 1'b0;
  reg start = 1'b0;
  reg config_mode = 1'b0;
  reg [19:0] cpu_data_in = 20'd0;
  reg cpu_wr_en = 1'b0;

  wire ready_for_data;
  wire [2:0] classification;
  wire done_all;

  reg [19:0] weight_rom [0:457];
  reg [7:0] sample_rom [0:199];
  integer i;

  CNN_System_Top dut (
    .clk(clk),
    .rst_n(rst_n),
    .start(start),
    .config_mode(config_mode),
    .cpu_data_in(cpu_data_in),
    .cpu_wr_en(cpu_wr_en),
    .ready_for_data(ready_for_data),
    .classification(classification),
    .done_all(done_all)
  );

  always #10 clk = ~clk; // 50 MHz, matching the Arty design.

  initial begin
    $readmemh("weight.hex", weight_rom);
    $readmemh("sample.hex", sample_rom);

    repeat (8) @(posedge clk);
    rst_n = 1'b1;
    repeat (3) @(posedge clk);

    // Keep config_mode asserted across all writes so the internal address
    // counter advances instead of returning to address zero between writes.
    config_mode = 1'b1;
    for (i = 0; i < 458; i = i + 1) begin
      @(negedge clk);
      cpu_data_in = weight_rom[i];
      cpu_wr_en = 1'b1;
    end
    @(negedge clk);
    cpu_wr_en = 1'b0;
    config_mode = 1'b0;
    cpu_data_in = 20'd0;
    $display("CNN_TB weights_loaded=458");

    // The original testbench starts while reset is active.
    rst_n = 1'b0;
    start = 1'b1;
    repeat (8) @(posedge clk);
    rst_n = 1'b1;
    repeat (2) @(posedge clk);
    start = 1'b0;

    wait (ready_for_data === 1'b1);
    $display("CNN_TB ready_for_data=1");

    // Three leading zeros, 200 ECG bytes, then three trailing zeros.
    for (i = 0; i < 206; i = i + 1) begin
      @(negedge clk);
      if (i < 3 || i >= 203)
        cpu_data_in = 20'd0;
      else
        cpu_data_in = {12'd0, sample_rom[i - 3]};
    end
    @(negedge clk);
    cpu_data_in = 20'd0;

    wait (done_all === 1'b1);
    $display("CNN_RESULT class=%0d", classification);
    repeat (5) @(posedge clk);
    $finish;
  end

  initial begin
    #10000000;
    $fatal(1, "CNN_TIMEOUT");
  end
endmodule
