"""Streaming dense and CSR implementations of one fixed-weight fully connected layer."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from myhdl import (
    Signal, Simulation, StopSimulation, always, always_comb, block, delay, enum, instance, intbv, modbv,
)


INPUTS = 128
OUTPUTS = 10


@dataclass(frozen=True)
class Coefficients:
    values: tuple[int, ...]
    biases: tuple[int, ...]
    columns: tuple[int, ...] | None = None
    row_ptr: tuple[int, ...] | None = None

    @property
    def cycles(self):
        rows = len(self.biases)
        nonempty = rows if self.row_ptr is None else sum(
            start != end for start, end in zip(self.row_ptr, self.row_ptr[1:])
        )
        return INPUTS + 2 * rows + len(self.values) + nonempty

    @property
    def bits(self):
        bits = 8 * len(self.values) + 32 * len(self.biases)
        if self.row_ptr is not None:
            index_bits = (INPUTS - 1).bit_length()
            pointer_bits = max(1, len(self.values).bit_length())
            bits += index_bits * len(self.values) + pointer_bits * len(self.row_ptr)
        return bits

    @property
    def macs(self):
        return len(self.values)


@dataclass(frozen=True)
class ParallelCoefficients:
    banks: tuple[Coefficients, Coefficients]
    classes: tuple[tuple[int, ...], tuple[int, ...]]

    @property
    def cycles(self):
        return max(bank.cycles for bank in self.banks) + 2 + OUTPUTS

    @property
    def bits(self):
        return sum(bank.bits for bank in self.banks)

    @property
    def macs(self):
        return sum(bank.macs for bank in self.banks)


def coefficients(weights, biases, sparse):
    values, columns, row_ptr = [], [], [0]
    for row in weights:
        for column, weight in enumerate(row):
            if not sparse or weight != 0:
                values.append(weight)
                columns.append(column)
        row_ptr.append(len(values))
    if sparse:
        return Coefficients(tuple(values), tuple(biases), tuple(columns), tuple(row_ptr))
    return Coefficients(tuple(values), tuple(biases))


def parallel_coefficients(weights, biases, *, balanced):
    if balanced:
        counts = [sum(value != 0 for value in row) for row in weights]
        costs = [count + 2 + int(count > 0) for count in counts]
        groups = ([], [])
        load = [0, 0]
        for row in sorted(range(OUTPUTS), key=lambda index: (-costs[index], index)):
            lane = min(range(2), key=lambda index: (load[index], index))
            groups[lane].append(row)
            load[lane] += costs[row]
    else:
        groups = (list(range(OUTPUTS // 2)), list(range(OUTPUTS // 2, OUTPUTS)))
    classes = tuple(tuple(sorted(group)) for group in groups)
    banks = tuple(
        coefficients([weights[row] for row in group], [biases[row] for row in group], sparse=True)
        for group in classes
    )
    return ParallelCoefficients(banks, classes)


def signed_signal(bits):
    bound = 1 << (bits - 1)
    return Signal(intbv(0, min=-bound, max=bound))


def counter(limit):
    return Signal(intbv(0, min=0, max=max(2, limit)))


def ports():
    clk, reset, in_valid, in_ready = (Signal(bool(0)) for _ in range(4))
    return clk, reset, in_valid, in_ready, signed_signal(8), Signal(bool(0)), signed_signal(32)


@block
def fully_connected(clk, reset, in_valid, in_ready, x, out_valid, y, data):
    phases = enum("LOAD", "START_ROW", "MAC", "DRAIN", "EMIT")
    phase = Signal(phases.LOAD)
    inputs = [signed_signal(8) for _ in range(INPUTS)]
    load_index, column = counter(INPUTS), counter(INPUTS)
    outputs = len(data.biases)
    row = counter(outputs)
    cursor = counter(len(data.values) + 1)
    weight, bias, acc = signed_signal(8), signed_signal(32), signed_signal(32)
    activation = signed_signal(8)
    product, staged_product = signed_signal(16), signed_signal(16)
    empty_row, last_weight = Signal(bool(0)), Signal(bool(0))
    sparse = data.row_ptr is not None

    # Reserve one slot for the end sentinel.
    weight_rom = data.values + (0,) if data.values else (0, 0)
    bias_rom = data.biases

    @always_comb
    def read_datapath():
        in_ready.next = phase == phases.LOAD and not reset
        weight.next = weight_rom[int(cursor)]
        bias.next = bias_rom[int(row)]
        activation.next = inputs[int(column)]
        product.next = activation * weight

    if sparse:
        column_rom = data.columns + (0,) if data.columns else (0, 0)
        end_rom = data.row_ptr[1:]
        row_end = counter(len(data.values) + 1)

        @always_comb
        def address():
            column.next = column_rom[int(cursor)]
            row_end.next = end_rom[int(row)]
            empty_row.next = cursor == row_end
            last_weight.next = cursor + 1 == row_end

    else:
        index_bits = (INPUTS - 1).bit_length()

        @always_comb
        def address():
            column.next = cursor[index_bits:]
            empty_row.next = False
            last_weight.next = cursor[index_bits:] == INPUTS - 1

    @always(clk.posedge)
    def step():
        out_valid.next = False
        if reset:
            phase.next = phases.LOAD
            cursor.next = 0
            load_index.next = 0
            row.next = 0
            acc.next = 0
            y.next = 0
        elif phase == phases.LOAD:
            if in_valid:
                inputs[int(load_index)].next = x
                if load_index == INPUTS - 1:
                    phase.next = phases.START_ROW
                    load_index.next = 0
                else:
                    load_index.next = load_index + 1
        elif phase == phases.START_ROW:
            acc.next = bias
            staged_product.next = 0
            if empty_row:
                phase.next = phases.EMIT
            else:
                phase.next = phases.MAC
        elif phase == phases.MAC:
            staged_product.next = product
            acc.next = acc + staged_product
            cursor.next = cursor + 1
            if last_weight:
                phase.next = phases.DRAIN
        elif phase == phases.DRAIN:
            acc.next = acc + staged_product
            phase.next = phases.EMIT
        else:
            y.next = acc
            out_valid.next = True
            if row == outputs - 1:
                row.next = 0
                cursor.next = 0
                phase.next = phases.LOAD
            else:
                row.next = row + 1
                phase.next = phases.START_ROW

    return read_datapath, address, step


@block
def collect_lane(clk, clear, valid, logit, done, packed, size):
    row = counter(size)

    @always(clk.posedge)
    def collect():
        if clear:
            packed.next = 0
            row.next = 0
            done.next = False
        elif valid:
            packed.next = (packed << 32) | logit[32:]
            if row == size - 1:
                done.next = True
            else:
                row.next = row + 1

    return collect


@block
def parallel_layer(clk, reset, in_valid, in_ready, x, out_valid, y, data):
    phases = enum("LOAD", "WAIT", "EMIT")
    phase = Signal(phases.LOAD)
    clear, accept = Signal(False), Signal(False)
    left_ready, right_ready = Signal(False), Signal(False)
    left_valid, right_valid = Signal(False), Signal(False)
    left_done, right_done = Signal(False), Signal(False)
    left_out, right_out = signed_signal(32), signed_signal(32)
    left_classes, right_classes = data.classes
    left_size, right_size = len(left_classes), len(right_classes)
    left_packed = Signal(modbv(0)[32 * left_size:])
    right_packed = Signal(modbv(0)[32 * right_size:])
    load_index, row = counter(INPUTS), counter(OUTPUTS)
    from_right = tuple(int(index in right_classes) for index in range(OUTPUTS))
    shifts = {
        index: 32 * (len(group) - position - 1)
        for group in data.classes
        for position, index in enumerate(group)
    }
    shift_rom = tuple(shifts[index] for index in range(OUTPUTS))
    right_bank = Signal(bool(False))
    bit_offset = counter(32 * max(left_size, right_size))
    word = Signal(modbv(0)[32:])

    left = fully_connected(clk, reset, accept, left_ready, x, left_valid, left_out, data.banks[0])
    right = fully_connected(clk, reset, accept, right_ready, x, right_valid, right_out, data.banks[1])
    left_collect = collect_lane(clk, clear, left_valid, left_out, left_done, left_packed, left_size)
    right_collect = collect_lane(clk, clear, right_valid, right_out, right_done, right_packed, right_size)

    @always_comb
    def datapath():
        in_ready.next = phase == phases.LOAD and left_ready and right_ready
        accept.next = in_valid and phase == phases.LOAD and left_ready and right_ready
        clear.next = reset or phase == phases.LOAD
        right_bank.next = from_right[int(row)]
        bit_offset.next = shift_rom[int(row)]

    @always_comb
    def select_logit():
        if right_bank:
            word.next = right_packed >> bit_offset
        else:
            word.next = left_packed >> bit_offset

    @always(clk.posedge)
    def step():
        out_valid.next = False
        if reset:
            phase.next = phases.LOAD
            load_index.next = 0
            row.next = 0
            y.next = 0
        elif phase == phases.LOAD:
            if accept:
                if load_index == INPUTS - 1:
                    phase.next = phases.WAIT
                    load_index.next = 0
                else:
                    load_index.next = load_index + 1
        elif phase == phases.WAIT:
            if left_done and right_done:
                phase.next = phases.EMIT
        else:
            out_valid.next = True
            y.next = word.signed()
            if row == OUTPUTS - 1:
                row.next = 0
                phase.next = phases.LOAD
            else:
                row.next = row + 1

    return left, right, left_collect, right_collect, datapath, select_logit, step


def instantiate(data, io):
    design = parallel_layer if isinstance(data, ParallelCoefficients) else fully_connected
    return design(*io, data)


def simulate(data, vectors, expected):
    clk, reset, in_valid, in_ready, x, out_valid, y = ports()
    dut = instantiate(data, (clk, reset, in_valid, in_ready, x, out_valid, y))
    measured_cycles = []

    @instance
    def stimulus():
        reset.next = True
        yield tick()
        reset.next = False
        yield delay(1)
        for vector, answer in zip(vectors, expected, strict=True):
            cycles = 0
            for index, value in enumerate(vector):
                if index == 3:
                    in_valid.next = False
                    yield tick()
                    assert in_ready and not out_valid
                assert in_ready
                x.next = value
                in_valid.next = True
                yield tick()
                cycles += 1
                assert not out_valid
            assert not in_ready
            in_valid.next = False
            received = []
            for _ in range(data.cycles - INPUTS):
                yield tick()
                cycles += 1
                if out_valid:
                    received.append(int(y))
            assert received == answer, (received, answer)
            assert out_valid and in_ready, "The last output must complete the vector."
            measured_cycles.append(cycles)
        raise StopSimulation

    def tick():
        yield delay(1)
        clk.next = True
        yield delay(5)
        clk.next = False
        yield delay(5)

    Simulation(dut, stimulus).run(quiet=1)
    assert len(measured_cycles) == len(vectors)
    assert set(measured_cycles) == {data.cycles}
    return measured_cycles[0]


def convert(data, directory, top):
    design = instantiate(data, ports())
    design.convert(hdl="Verilog", path=str(directory), name=top, testbench=False)


def write_test_vectors(directory, vectors, expected):
    for filename, rows, bits in (("input.hex", vectors, 8), ("expected.hex", expected, 32)):
        mask = (1 << bits) - 1
        with (directory / filename).open("w", encoding="ascii") as stream:
            for row in rows:
                stream.write(" ".join(f"{value & mask:0{bits // 4}x}" for value in row) + "\n")


def verify_verilog(directory, top, count, cycles, compiler, runtime):
    bench = Path(__file__).with_name("tb_fc.v").resolve()
    with TemporaryDirectory() as build:
        simulation = str(Path(build) / "test.vvp")
        compiled = subprocess.run(
            [compiler, "-g2012", "-s", "tb_fc", f"-DDUT={top}", f"-DVECTORS={count}", f"-DINPUTS={INPUTS}",
             f"-DCYCLES={cycles}", "-o", simulation, f"{top}.v", str(bench)],
            cwd=directory,
        )
        # Some Windows builds exit after writing VVP.
        windows_cleanup_error = (sys.platform == "win32" and compiled.returncode & 0xFFFFFFFF == 0xC0000005
                                 and Path(simulation).is_file())
        if not windows_cleanup_error:
            compiled.check_returncode()
        replay = subprocess.run([runtime, simulation], cwd=directory, capture_output=True,
                                text=True, errors="replace", check=True)
        message = f"Verilog: {count} vectors passed, {cycles} cycles/vector"
        if message not in replay.stdout:
            raise RuntimeError(f"Icarus did not report a completed bitwise comparison for {top}.")
        (directory / "icarus.log").write_text(
            f"iverilog exit status: {compiled.returncode}\n{replay.stdout}{replay.stderr}", encoding="utf-8",
        )
