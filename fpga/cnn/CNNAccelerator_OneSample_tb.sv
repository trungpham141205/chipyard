`timescale 1ns/1ps

module CNNAccelerator_OneSample_tb;
  reg clock = 1'b0;
  reg reset = 1'b1;
  reg command_valid = 1'b0;
  reg [31:0] command = 32'd0;
  wire command_ready;
  reg weight_valid = 1'b0;
  reg [19:0] weight_data = 20'd0;
  wire weight_ready;
  reg sample_valid = 1'b0;
  reg [7:0] sample_data = 8'd0;
  wire sample_ready;
  wire [31:0] status;
  wire [31:0] result;
  wire [31:0] weight_count;
  wire [31:0] sample_count;
  wire [31:0] cycle_count;

  reg [19:0] weight_rom [0:457];
  reg [7:0] sample_rom [0:199];
  integer i;

  CNNAcceleratorBlackBox dut (.*);
  always #10 clock = ~clock;

  task send_command(input [31:0] value);
    begin
      @(negedge clock);
      command = value;
      command_valid = 1'b1;
      @(negedge clock);
      command_valid = 1'b0;
      command = 32'd0;
    end
  endtask

  initial begin
    $readmemh("weight.hex", weight_rom);
    $readmemh("sample.hex", sample_rom);
    repeat (8) @(posedge clock);
    reset = 1'b0;

    send_command(32'h1); // clear counters and enter weight-load mode

    for (i = 0; i < 458; i = i + 1) begin
      @(negedge clock);
      weight_data = weight_rom[i];
      weight_valid = 1'b1;
      if (!weight_ready) $fatal(1, "weight_ready low at %0d", i);
    end
    @(negedge clock);
    weight_valid = 1'b0;

    // Match the SD batch firmware exactly: finish parameter configuration,
    // clear only the sample side, then load the first sample.
    send_command(32'h4);

    for (i = 0; i < 200; i = i + 1) begin
      @(negedge clock);
      sample_data = sample_rom[i];
      sample_valid = 1'b1;
      if (!sample_ready) $fatal(1, "sample_ready low at %0d", i);
    end
    @(negedge clock);
    sample_valid = 1'b0;

    if (weight_count != 458 || sample_count != 200)
      $fatal(1, "bad counts weights=%0d samples=%0d",
             weight_count, sample_count);
    $display("CNN_WRAPPER loaded weights=%0d samples=%0d",
             weight_count, sample_count);

    // Run twice. The second run clears only the sample buffer and proves that
    // weights remain valid across consecutive inferences.
    for (i = 0; i < 2; i = i + 1) begin
      send_command(32'h2); // run
      wait (status[1] === 1'b1);
      $display("CNN_WRAPPER_RESULT run=%0d class=%0d cycles=%0d status=%08x",
               i, result[2:0], cycle_count, status);
      if (result[2:0] != 3'd0)
        $fatal(1, "expected Paced class 0, got %0d", result[2:0]);
      if (i == 0) begin
        send_command(32'h4); // clear sample only; retain weights
        for (integer j = 0; j < 200; j = j + 1) begin
          @(negedge clock);
          sample_data = sample_rom[j];
          sample_valid = 1'b1;
          if (!sample_ready) $fatal(1, "second sample_ready low at %0d", j);
        end
        @(negedge clock);
        sample_valid = 1'b0;
      end
    end
    repeat (5) @(posedge clock);
    $finish;
  end

  initial begin
    #10000000;
    $fatal(1, "CNN_WRAPPER_TIMEOUT");
  end
endmodule
