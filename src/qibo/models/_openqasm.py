"""Qibo wrapper for QASM 3.0 parser."""

import math
import re

import openqasm3

import qibo
from qibo.config import raise_error
from qibo.gates import FusedGate


class CustomQASMGate:
    """Object that handles the definition of custom gates in QASM via the `gate` command.

    Args:
        gates (list): List of gates composing the defined gate.
        qubits (list or tuple): Qubits identifiers (e.g. (q0, q1, q2, ...)).
        args (list or tuple): Arguments identifiers (e.g. (theta, alpha, gamma, ...)).
    """

    def __init__(
        self,
        name: str,
        gates: list,
        qubits: list | tuple,
        args: list | tuple,
    ):
        self.name = name
        self.gates = gates
        self.qubits = qubits
        self.args = args

    def get_gate(self, qubits: list | tuple, args: list | tuple):
        """Returns the gates composing the defined gate applied on the
        specified qubits with the specified ``args`` as a unique
        :class:`qibo.gates.special.FusedGate`.

        Args:
            qubits (list or tuple): Qubits where to apply the gates.
            args (list or tuple): Arguments to evaluate the gates on.

        Returns:
            :class:`qibo.gates.special.FusedGate`: the composed gate evaluated
            on the input qubits with the input arguments.
        """
        if len(self.args) != len(args):
            raise_error(
                ValueError,
                f"Invalid `args` argument passed to the user-defined gate `{self.name}`"
                + f"upon construction. {args} was passed but something of the form {self.args}"
                + "is expected.",
            )
        elif len(self.qubits) != len(qubits):
            raise_error(
                ValueError,
                f"Invalid `qubits` argument passed to the user-defined gate `{self.name}` "
                + f"upon construction. {qubits} was passed but something of the form "
                + f"{self.qubits} is expected.",
            )
        qubit_map = dict(zip(self.qubits, qubits))
        args_map = dict(zip(self.args, args))
        return self._construct_fused_gate(self.gates, qubits, qubit_map, args_map)

    def _construct_fused_gate(self, gates, qubits, qubit_map, args_map):
        """Constructs a :class:`qibo.gates.special.FusedGate` out of the provided
        list of gates on the specified qubits.

        Args:
            gates (list(:class:`qibo.gates.Gate`)): List of gates to build the fused gate from.
            qubits (list(int)): List of qubits to construct the gate on.
            qubit_map (dict): Mapping between the placeholders for the qubits contained
                in `gates` and the actual qubits indices to apply them on.
            args_map (dict): Mapping between the placeholders for the kwargs contained
                in `gates` and the actual kwargs values.

        Returns:
            :class:`qibo.gates.special.FusedGate`: The resulting fused gate.
        """
        fused_gate = FusedGate(*qubits)
        for gate in gates:
            if not isinstance(gate, FusedGate):
                new_qubits, new_args = self._compile_gate_qubits_and_args(
                    gate, qubit_map, args_map
                )
                fused_gate.append(gate.__class__(*new_qubits, *new_args))
            else:
                qubits = [qubit_map[q] for q in gate.qubits]
                fused_gate.append(
                    self._construct_fused_gate(gate.gates, qubits, qubit_map, args_map)
                )
        return fused_gate

    def _compile_gate_qubits_and_args(self, gate, qubit_map, args_map):
        """Compile the qubits and arguments placeholders contained in the
        input gate with their actual values.

        Args:
            gate (:class:`qibo.gates.Gate`): The input gate containing the
                qubits and arguments placeholders.
            qubit_map (dict): Mapping between the placeholders for the
                qubits contained in `gate` and the actual qubits indices
                to apply them on.
            args_map (dict): Mapping between the placeholders for the kwargs
                contained in `gate` and the actual kwargs values.

        Returns:
            Tuple(List[int], List[int]): The compiled qubits and arguments.
        """
        new_qubits = [qubit_map[q] for q in gate.qubits]
        new_args = []
        for arg in gate.init_kwargs.values():
            # expressions of the gate parameters, e.g. ``a/2``, are kept as strings
            if isinstance(arg, str):
                name = r"(?<![\w.])[A-Za-z_]\w*"
                arg = re.sub(
                    name,
                    lambda m: (
                        f"({args_map[m.group()]})"
                        if m.group() in args_map
                        else m.group()
                    ),
                    arg,
                )
                # names left over (other than ``pi``) belong to an enclosing gate definition
                if all(token == "pi" for token in re.findall(name, arg)):
                    arg = eval(arg, {"pi": math.pi})
            new_args.append(arg)
        return new_qubits, new_args


def _qibo_gate_name(gate):
    if gate == "cx":
        return "CNOT"

    if gate == "id":
        return "I"

    if gate == "ccx":
        return "TOFFOLI"

    if gate == "p":
        return "U1"

    if gate in ("u", "U"):
        # `u` for QASM 2.0, `U` for QASM 3.0
        return "U3"
    if gate.lower() == "iswap":
        return "iSWAP"

    if gate.lower() == "iswapdg":
        return "iSWAPDG"

    return gate.upper()


class QASMParser:
    """Wrapper around the :class:`openqasm3.parser` for QASM 3.0."""

    def __init__(
        self,
    ):
        self.parser = openqasm3.parser
        self.defined_gates = {}
        self.q_registers = {}
        self.c_registers = {}
        self._scalar_q_registers = set()
        self._scalar_c_registers = set()

    def to_circuit(self, qasm_string: str, **circuit_kwargs):
        """Converts a QASM program into a :class:`qibo.models.Circuit`.

        Args:
            qasm_string (str): QASM program.
            accelerators (dict, optional): Maps device names to the number of times each
                device will be used. Defaults to ``None``.
            density_matrix (bool, optional): If ``True``, the constructed circuit would
                evolve density matrices.

        Returns:
            :class:`qibo.models.Circuit`: circuit constructed from QASM string.
        """
        parsed = self.parser.parse(qasm_string, ignore_version=True)
        gates = []
        self.defined_gates, self.q_registers, self.c_registers = {}, {}, {}
        self._scalar_q_registers, self._scalar_c_registers = set(), set()

        nqubits = 0
        for statement in parsed.statements:
            if isinstance(statement, openqasm3.ast.QuantumGate):
                gates.append(self._get_gate(statement))
            elif isinstance(statement, openqasm3.ast.QuantumMeasurementStatement):
                gates.append(self._get_measurement(statement))
            elif isinstance(statement, openqasm3.ast.QubitDeclaration):
                nqubits = self._declare_qubit(statement, nqubits)
            elif isinstance(statement, openqasm3.ast.QuantumGateDefinition):
                self._def_gate(statement)
            elif isinstance(statement, openqasm3.ast.QuantumBarrier):
                gates.append(self._get_barrier(statement))
            elif isinstance(statement, openqasm3.ast.Include):
                continue
            elif isinstance(statement, openqasm3.ast.ClassicalDeclaration):
                measurement = self._declare_classical(statement)
                if measurement is not None:
                    gates.append(measurement)
            else:
                raise_error(RuntimeError, f"Unsupported {type(statement)} statement.")
        circ = qibo.Circuit(nqubits, **circuit_kwargs)
        circ.add(self._merge_measurements(gates))
        return circ

    def _declare_qubit(self, statement, nqubits: int) -> int:
        """Registers a qubit declaration and returns the updated qubit count."""
        q_name, q_size = self._get_qubit(statement)
        self.q_registers.update({q_name: list(range(nqubits, nqubits + q_size))})
        if statement.size is None:
            self._scalar_q_registers.add(q_name)
        return nqubits + q_size

    def _declare_classical(self, statement):
        """Registers a classical bit declaration and returns any
        initializer measurement."""
        if not isinstance(statement.type, openqasm3.ast.BitType):
            raise_error(
                RuntimeError,
                f"Unsupported classical declaration type `{type(statement.type)}`.",
            )
        name = statement.identifier.name
        size = 1 if statement.type.size is None else statement.type.size.value
        self.c_registers.update({name: [None] * size})
        if statement.type.size is None:
            self._scalar_c_registers.add(name)
        if isinstance(statement.init_expression, openqasm3.ast.QuantumMeasurement):
            return self._get_measurement(
                openqasm3.ast.QuantumMeasurementStatement(
                    measure=statement.init_expression,
                    target=statement.identifier,
                )
            )
        if statement.init_expression is not None:
            raise_error(
                RuntimeError,
                f"Unsupported initializer `{type(statement.init_expression)}` "
                f"for classical declaration `{name}`.",
            )
        return None

    def _resolve_measurement_qubits(self, qubit_node):
        """Resolves the source operand of a measurement to ``(label, list[int])``."""
        qubit = self._get_qubit(qubit_node)
        if isinstance(qubit, str):
            if qubit not in self.q_registers:
                raise_error(KeyError, f"Undefined qubit register `{qubit}`.")
            return qubit, list(self.q_registers[qubit])
        return f"{qubit_node.name.name}[{qubit_node.indices[0][0].value}]", [qubit]

    def _get_measurement(self, measurement):
        """Converts a :class:`openqasm3.ast.QuantumMeasurementStatement` statement
        into :class:`qibo.gates.measurements.M`."""
        src_label, source_qubits = self._resolve_measurement_qubits(
            measurement.measure.qubit
        )
        if measurement.target is None:
            return qibo.gates.M(*source_qubits)

        if hasattr(measurement.target, "indices"):
            return self._assign_indexed_measurement(
                measurement.target, src_label, source_qubits
            )
        return self._assign_register_measurement(
            measurement.target.name, src_label, source_qubits
        )

    def _assign_indexed_measurement(
        self, target, src_label: str, source_qubits: list[int]
    ):
        register = target.name.name
        if register not in self.c_registers:
            raise_error(ValueError, f"Undefined measurement register `{register}`.")
        if register in self._scalar_c_registers:
            raise_error(
                ValueError,
                f"Cannot index scalar classical bit `{register}`.",
            )
        if len(source_qubits) != 1:
            raise_error(
                RuntimeError,
                f"Trying to store quantum measurements from quantum register "
                f"{src_label}: {source_qubits} to a single classical bit of "
                f"register {register}, the lengths of the quantum and classical "
                "targets should match.",
            )
        ind = target.indices[0][0].value
        if ind >= len(self.c_registers[register]):
            raise_error(
                IndexError,
                f"Index `{ind}` is out of bounds of register `{register}`.",
            )
        if self.c_registers[register][ind] is not None:
            raise_error(
                ValueError,
                f"Classical bit `{register}[{ind}]` is already measured.",
            )
        self.c_registers[register][ind] = source_qubits[0]
        return qibo.gates.M(source_qubits[0], register_name=register)

    def _assign_register_measurement(
        self, register: str, src_label: str, source_qubits: list[int]
    ):
        if register not in self.c_registers:
            raise_error(ValueError, f"Undefined measurement register `{register}`.")
        if len(self.c_registers[register]) != len(source_qubits):
            raise_error(
                RuntimeError,
                f"Trying to store quantum measurements from quantum register "
                f"{src_label}: {source_qubits} to the classical register {register} "
                f"of length {len(self.c_registers[register])}, the lengths of the "
                "quantum and classical registers should match.",
            )
        if any(q is not None for q in self.c_registers[register]):
            raise_error(
                ValueError,
                f"Classical register `{register}` already contains measurements.",
            )
        self.c_registers[register] = list(source_qubits)
        return qibo.gates.M(*source_qubits, register_name=register)

    def _get_barrier(self, barrier):
        """Converts a :class:`openqasm3.ast.QuantumBarrier` statement
        into :class:`qibo.gates.special.Barrier`."""
        qubits = []
        for qubit in barrier.qubits:
            target = self._get_qubit(qubit)
            # a bare register name (``barrier q;``) means every qubit of it
            if isinstance(target, str):
                qubits.extend(self.q_registers[target])
            else:
                qubits.append(target)
        return qibo.gates.Barrier(*qubits)

    def _get_qubit(self, qubit):
        """Extracts the qubit from a :class:`openqasm3.ast.QubitDeclaration`."""
        if isinstance(qubit, openqasm3.ast.QubitDeclaration):
            q_size = 1 if qubit.size is None else qubit.size.value
            return qubit.qubit.name, q_size

        if not isinstance(qubit, openqasm3.ast.Identifier):
            name = qubit.name.name
            if name in self._scalar_q_registers:
                raise_error(ValueError, f"Cannot index scalar qubit `{name}`.")
            return self.q_registers[name][qubit.indices[0][0].value]

        return qubit.name

    def _resolve_gate_qubits(self, gate_name: str, qubits: list) -> list[int]:
        """Resolves scalar or single-qubit register identifiers to qubit indices."""
        resolved = []
        for q in qubits:
            if isinstance(q, str):
                if q not in self.q_registers:
                    raise_error(KeyError, f"Undefined qubit `{q}`.")
                reg = self.q_registers[q]
                if len(reg) != 1:
                    raise_error(
                        ValueError,
                        f"Cannot apply gate `{gate_name}` to multi-qubit "
                        f"register `{q}` of size {len(reg)} without indexing.",
                    )
                resolved.append(reg[0])
            else:
                resolved.append(q)
        return resolved

    def _get_gate(self, gate, *, in_gate_def: bool = False):
        """Converts a :class:`openqasm3.ast.QuantumGate` statement
        into :class:`qibo.gates.Gate`."""
        qubits = [self._get_qubit(q) for q in gate.qubits]
        if not in_gate_def:
            qubits = self._resolve_gate_qubits(gate.name.name, qubits)
        init_args = []
        for arg in gate.arguments:
            arg = self._unroll_expression(arg)
            try:
                arg = eval(arg, {"pi": math.pi})
            except Exception:  # noqa: S110
                pass
            init_args.append(arg)
        # check whether the gate exists in qibo.gates already
        if hasattr(qibo.gates, _qibo_gate_name(gate.name.name)):
            try:
                gate = getattr(qibo.gates, _qibo_gate_name(gate.name.name))(
                    *qubits, *init_args
                )
            # the gate exists in qibo.gates but invalid construction
            except TypeError:
                raise_error(
                    ValueError, f"Invalid gate declaration at span: {gate.span}"
                )
        # check whether the gate was defined by the user
        elif gate.name.name in self.defined_gates:
            try:
                gate = self.defined_gates.get(gate.name.name).get_gate(
                    qubits, init_args
                )
            # the gate exists in self.defined_gates but invalid construction
            except (ArithmeticError, ValueError):
                raise_error(
                    ValueError, f"Invalid gate declaration at span: {gate.span}"
                )
        # undefined gate
        else:
            stripped_gate_name = gate.name.name.lstrip("c")
            ncontrols = len(gate.name.name) - len(stripped_gate_name)
            if ncontrols > 0 and hasattr(
                qibo.gates, _qibo_gate_name(stripped_gate_name)
            ):
                control_qubits = qubits[:ncontrols]
                remaining_qubits = qubits[ncontrols:]
                try:
                    base_gate_cls = getattr(
                        qibo.gates, _qibo_gate_name(stripped_gate_name)
                    )
                    gate_instance = base_gate_cls(
                        *remaining_qubits, *init_args
                    ).controlled_by(*control_qubits)
                # the gate exists in qibo.gates but invalid construction
                except TypeError:
                    raise_error(
                        ValueError, f"Invalid gate declaration at span: {gate.span}"
                    )
                return gate_instance
            # undefined gate
            raise_error(ValueError, f"Undefined gate at span: {gate.span}")
        return gate

    def _unroll_expression(self, expr):
        """Unrolls an argument definition expression to retrieve the
        complete argument as a string."""
        # check whether the expression is a simple string, e.g. `pi` or `theta`
        if "name" in dir(expr):
            return expr.name
        # check whether the expression is a single value, e.g. `0.1234`
        if "value" in dir(expr):
            return expr.value
        # the expression is composite, e.g. `2*pi` or `3*theta/2`
        expr_dict = {}
        for attr in ("lhs", "op", "expression", "rhs"):
            expr_dict[attr] = ""
            if attr in dir(expr):
                val = self._unroll_expression(getattr(expr, attr))
                expr_dict[attr] += str(val)

        return f"({''.join(expr_dict.values())})"

    def _def_gate(self, definition):
        """Converts a :class:`openqasm3.ast.QuantumGateDefinition` statement
        into :class:`qibo.parser.CustomQASMGate` object."""
        name = definition.name.name
        qubits = [self._get_qubit(q) for q in definition.qubits]
        args = [self._unroll_expression(expr) for expr in definition.arguments]
        gates = [self._get_gate(gate, in_gate_def=True) for gate in definition.body]
        self.defined_gates.update({name: CustomQASMGate(name, gates, qubits, args)})

    def _merge_measurements(self, gates):
        """Merges separated measurements of a same register into a single one.

        This is needed because qibo doesn't allow to separetely define
        two measurements in a same register:

        # not allowed
        circuit.add(gates.M(0, register="m0"))
        circuit.add(gates.M(1, register="m0"))
        """
        updated_queue = []
        for gate in gates:
            if isinstance(gate, qibo.gates.M):
                if gate.register_name is None:
                    updated_queue.append(gate)
                elif gate.register_name in self.c_registers:
                    qubits = [
                        q
                        for q in self.c_registers.pop(gate.register_name)
                        if q is not None
                    ]
                    updated_queue.append(
                        qibo.gates.M(
                            *qubits,
                            register_name=gate.register_name,
                        )
                    )
            else:
                updated_queue.append(gate)
        return updated_queue
