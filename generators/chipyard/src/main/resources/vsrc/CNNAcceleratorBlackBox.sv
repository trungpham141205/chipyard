`timescale 1ns/1ps

module CNNAcceleratorBlackBox (
  input  wire        clock,
  input  wire        reset,
  input  wire        command_valid,
  input  wire [31:0] command,
  output wire        command_ready,
  input  wire        weight_valid,
  input  wire [19:0] weight_data,
  output wire        weight_ready,
  input  wire        sample_valid,
  input  wire [7:0]  sample_data,
  output wire        sample_ready,
  output wire [31:0] status,
  output wire [31:0] result,
  output wire [31:0] weight_count,
  output wire [31:0] sample_count,
  output wire [31:0] cycle_count
);
  localparam integer NUM_WEIGHTS = 458;
  localparam integer NUM_SAMPLES = 200;

  localparam [2:0] S_IDLE       = 3'd0;
  localparam [2:0] S_RESET_CNN  = 3'd1;
  localparam [2:0] S_ARM        = 3'd2;
  localparam [2:0] S_WAIT_READY = 3'd3;
  localparam [2:0] S_FEED       = 3'd4;
  localparam [2:0] S_WAIT_DONE  = 3'd5;

  reg [7:0] sample_mem [0:NUM_SAMPLES-1];
  reg [8:0] weight_count_reg;
  reg [7:0] sample_count_reg;
  reg [2:0] state;
  reg [3:0] reset_count;
  reg [7:0] feed_index;
  reg [31:0] cycle_count_reg;
  reg [2:0] result_reg;
  reg config_loading;
  reg busy_reg;
  reg done_reg;
  reg error_reg;

  wire cnn_rst_n = ~reset && (state != S_RESET_CNN);
  wire cnn_start = (state == S_ARM);
  wire cnn_config_mode = config_loading;
  wire cnn_cpu_wr_en = config_loading && weight_valid && weight_ready;
  wire [19:0] cnn_cpu_data;
  wire cnn_ready;
  wire [2:0] cnn_classification;
  wire cnn_done;

  assign command_ready = 1'b1;
  assign weight_ready = !busy_reg && config_loading &&
                        (weight_count_reg < NUM_WEIGHTS);
  assign sample_ready = !busy_reg && (sample_count_reg < NUM_SAMPLES);

  assign cnn_cpu_data = config_loading ? weight_data :
                        ((state == S_FEED && feed_index >= 3 &&
                          feed_index < 203) ?
                         {12'd0, sample_mem[feed_index - 3]} : 20'd0);

  assign status = {20'd0, 1'b0, state, 2'd0,
                   (sample_count_reg == NUM_SAMPLES),
                   (weight_count_reg == NUM_WEIGHTS),
                   error_reg, cnn_ready, done_reg, busy_reg};
  assign result = {29'd0, result_reg};
  assign weight_count = {23'd0, weight_count_reg};
  assign sample_count = {24'd0, sample_count_reg};
  assign cycle_count = cycle_count_reg;

  CNN_System_Top cnn (
    .clk(clock),
    .rst_n(cnn_rst_n),
    .start(cnn_start),
    .config_mode(cnn_config_mode),
    .cpu_data_in(cnn_cpu_data),
    .cpu_wr_en(cnn_cpu_wr_en),
    .ready_for_data(cnn_ready),
    .classification(cnn_classification),
    .done_all(cnn_done)
  );

  always @(posedge clock) begin
    if (reset) begin
      weight_count_reg <= 9'd0;
      sample_count_reg <= 8'd0;
      state <= S_IDLE;
      reset_count <= 4'd0;
      feed_index <= 8'd0;
      cycle_count_reg <= 32'd0;
      result_reg <= 3'd0;
      config_loading <= 1'b0;
      busy_reg <= 1'b0;
      done_reg <= 1'b0;
      error_reg <= 1'b0;
    end else begin
      if (command_valid && command[0] && !busy_reg) begin
        weight_count_reg <= 9'd0;
        sample_count_reg <= 8'd0;
        cycle_count_reg <= 32'd0;
        result_reg <= 3'd0;
        config_loading <= 1'b1;
        done_reg <= 1'b0;
        error_reg <= 1'b0;
      end else if (command_valid && command[2] && !busy_reg) begin
        // Prepare another inference while retaining all 458 weights in the
        // CNN's internal parameter SRAM.
        sample_count_reg <= 8'd0;
        cycle_count_reg <= 32'd0;
        result_reg <= 3'd0;
        config_loading <= 1'b0;
        done_reg <= 1'b0;
        error_reg <= 1'b0;
      end else begin
        if (weight_valid && weight_ready)
          weight_count_reg <= weight_count_reg + 1'b1;
        if (sample_valid && sample_ready) begin
          sample_mem[sample_count_reg] <= sample_data;
          sample_count_reg <= sample_count_reg + 1'b1;
        end
      end

      if (command_valid && command[1] && !busy_reg) begin
        if ((weight_count_reg == NUM_WEIGHTS) &&
            (sample_count_reg == NUM_SAMPLES)) begin
          state <= S_RESET_CNN;
          reset_count <= 4'd0;
          feed_index <= 8'd0;
          cycle_count_reg <= 32'd0;
          config_loading <= 1'b0;
          busy_reg <= 1'b1;
          done_reg <= 1'b0;
          error_reg <= 1'b0;
        end else begin
          error_reg <= 1'b1;
        end
      end

      if (busy_reg)
        cycle_count_reg <= cycle_count_reg + 1'b1;

      case (state)
        S_IDLE: begin
        end
        S_RESET_CNN: begin
          if (reset_count == 4'd7) begin
            state <= S_ARM;
            reset_count <= 4'd0;
          end else begin
            reset_count <= reset_count + 1'b1;
          end
        end
        S_ARM: state <= S_WAIT_READY;
        S_WAIT_READY: begin
          if (cnn_ready) begin
            feed_index <= 8'd0;
            state <= S_FEED;
          end
        end
        S_FEED: begin
          if (feed_index == 8'd205) begin
            state <= S_WAIT_DONE;
          end else begin
            feed_index <= feed_index + 1'b1;
          end
        end
        S_WAIT_DONE: begin
          if (cnn_done) begin
            result_reg <= cnn_classification;
            busy_reg <= 1'b0;
            done_reg <= 1'b1;
            state <= S_IDLE;
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end
endmodule
