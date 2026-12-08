`timescale 1ns/1ps

// Signed test data in vector-major order.
module tb_fc;
    reg clk = 0, reset = 1, in_valid = 0;
    reg signed [7:0] x = 0;
    wire in_ready, out_valid;
    wire signed [31:0] y;
    reg [7:0] inputs [0:`VECTORS*`INPUTS-1];
    reg [31:0] expected [0:`VECTORS*10-1];
    integer sample, col, row, cycle;

    `DUT dut(.clk(clk), .reset(reset), .in_valid(in_valid), .in_ready(in_ready),
             .x(x), .out_valid(out_valid), .y(y));

    task tick;
        begin
            #5 clk = 1;
            #5 clk = 0;
        end
    endtask

    initial begin
        $readmemh("input.hex", inputs);
        $readmemh("expected.hex", expected);
        tick;
        reset = 0;
        #1;
        for (sample = 0; sample < `VECTORS; sample = sample + 1) begin
            for (col = 0; col < `INPUTS; col = col + 1) begin
                if (col == 3) begin
                    in_valid = 0;
                    tick;
                    if (in_ready !== 1 || out_valid !== 0) $fatal(1, "Input stall failed");
                end
                if (in_ready !== 1) $fatal(1, "Input not ready at column %0d", col);
                x = inputs[sample*`INPUTS+col];
                in_valid = 1;
                tick;
                if (out_valid !== 0) $fatal(1, "Early output");
            end
            if (in_ready !== 0) $fatal(1, "Ready while computing");
            in_valid = 0;
            row = 0;
            for (cycle = `INPUTS; cycle < `CYCLES; cycle = cycle + 1) begin
                tick;
                if (out_valid === 1) begin
                    if (row >= 10 || y !== expected[sample*10+row])
                        $fatal(1, "Vector %0d row %0d: got %0d, expected %0d",
                               sample, row, y, $signed(expected[sample*10+row]));
                    row = row + 1;
                end else if (out_valid !== 0) $fatal(1, "Undefined valid signal");
            end
            if (row != 10 || out_valid !== 1 || in_ready !== 1)
                $fatal(1, "Wrong number of outputs or wrong last cycle for vector %0d", sample);
        end
        $display("Verilog: %0d vectors passed, %0d cycles/vector", `VECTORS, `CYCLES);
        $finish;
    end
endmodule
