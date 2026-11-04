"""Open-chain Ising pair priors and analytic first derivatives.

State axes are (-1,+1); parameter columns follow ALPHABET, then J.
A four-Cα window j0 uses states (j0+1,j0+2) in its complete sequence.
Unknown residues have zero field.
"""
from __future__ import annotations

ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
STATES = (-1, 1)


class IsingPairs:
    """Fixed input rows; construct another instance for candidate sequences.

    Inputs are copied. j0 must be integral and its pair must lie in the chain.
    j0=-1 is accepted to expose the first edge for boundary checks; ordinary
    four-CA observations use nonnegative j0. No four-residue truncation occurs.
    unknown_records contains (unique_sequence_index, zero_based_site, symbol),
    once per unknown site, not once per repeated observation.
    """

    def __init__(self, sequences_per_row, j0_rows):
        import operator
        import numpy as np

        if isinstance(sequences_per_row, str):
            raise TypeError('Pass one complete sequence string per row')
        sequences = tuple(sequences_per_row)
        raw_j0 = tuple(j0_rows)
        if len(sequences) != len(raw_j0):
            raise ValueError('Sequence and j0 row counts differ')
        alphabet_index = {aa: i for i, aa in enumerate(ALPHABET)}
        unique, lookup, row_sequence, left, unknown = [], {}, [], [], []
        j0_copy = []
        for row, (seq, j0) in enumerate(zip(sequences, raw_j0)):
            if not isinstance(seq, str):
                raise TypeError('Every sequence must be a complete string')
            if isinstance(j0, (bool, np.bool_)):
                raise TypeError('Boolean j0 is not a residue index')
            try:
                j0 = operator.index(j0)
            except TypeError as exc:
                raise TypeError('j0 must be integral') from exc
            if not (-1 <= j0 and j0 + 2 < len(seq)):
                raise ValueError('Pair outside complete sequence at row ' + str(row))
            if seq not in lookup:
                index = len(unique)
                lookup[seq] = index
                unique.append(seq)
                unknown.extend((index, site, aa) for site, aa in enumerate(seq)
                               if aa not in alphabet_index)
            row_sequence.append(lookup[seq])
            left.append(j0 + 1)
            j0_copy.append(j0)
        self.sequences_per_row = sequences
        self.j0_rows = tuple(j0_copy)
        self.unique_sequences = tuple(unique)
        self.unknown_records = tuple(unknown)
        self.n_rows = len(sequences)
        self.n_unique_sequences = len(unique)
        self._lengths = np.array([len(seq) for seq in unique], dtype=np.intp)
        self.max_length = max(map(len, unique), default=0)

        self._encoded = np.full((self.max_length, len(unique)), 20, dtype=np.int8)
        for column, seq in enumerate(unique):
            self._encoded[:len(seq), column] = [alphabet_index.get(aa, 20) for aa in seq]
        row_sequence = np.asarray(row_sequence, dtype=np.intp)
        left = np.asarray(left, dtype=np.intp)

        edge_lookup, edge_sequences, edge_left, inverse = {}, [], [], []
        for seq_id, site in zip(row_sequence.tolist(), left.tolist()):
            key = (seq_id, site)
            if key not in edge_lookup:
                edge_lookup[key] = len(edge_sequences)
                edge_sequences.append(seq_id)
                edge_left.append(site)
            inverse.append(edge_lookup[key])
        self._edge_sequences = np.asarray(edge_sequences, dtype=np.intp)
        edge_left = np.asarray(edge_left, dtype=np.intp)
        self._inverse = np.asarray(inverse, dtype=np.intp)

        self._forward_queries = [[] for _ in range(self.max_length)]
        self._backward_queries = [[] for _ in range(self.max_length)]
        for edge, site in enumerate(edge_left.tolist()):
            self._forward_queries[site].append(edge)
            self._backward_queries[site + 1].append(edge)
        self._forward_queries = tuple(np.asarray(q, dtype=np.intp)
                                      for q in self._forward_queries)
        self._backward_queries = tuple(np.asarray(q, dtype=np.intp)
                                       for q in self._backward_queries)
        for array in (self._encoded, self._lengths, self._edge_sequences, self._inverse):
            array.setflags(write=False)
        self._cache_parameters = None
        self._cache_value = None
        self._cache_jacobian = None

    @staticmethod
    def _message(previous, derivative, codes, fields, coupling, with_jac):
        """One inclusive normalized log message and its normalized sensitivity."""
        import numpy as np

        local = fields[codes]
        if previous is None:
            value = np.stack((-local, local), axis=1)
            sensitivity = np.zeros((len(codes), 2, 21)) if with_jac else None
        else:

            minus = np.logaddexp(previous[:, 0] + coupling, previous[:, 1] - coupling)
            plus = np.logaddexp(previous[:, 0] - coupling, previous[:, 1] + coupling)
            value = np.stack((minus - local, plus + local), axis=1)
            sensitivity = None
            if with_jac:
                p_minus = np.exp(previous[:, 0] + coupling - minus)
                p_plus = np.exp(previous[:, 0] - coupling - plus)
                d0, d1 = derivative[:, 0], derivative[:, 1]
                sensitivity = np.stack((
                    p_minus[:, None]*d0 + (1-p_minus[:, None])*d1,
                    p_plus[:, None]*d0 + (1-p_plus[:, None])*d1), axis=1)
                sensitivity[:, 0, 20] += 2*p_minus - 1
                sensitivity[:, 1, 20] += 1 - 2*p_plus
        if with_jac:
            known = np.flatnonzero(codes < 20)
            sensitivity[known, 0, codes[known]] -= 1
            sensitivity[known, 1, codes[known]] += 1
        value -= np.logaddexp(value[:, 0], value[:, 1])[:, None]
        if with_jac:
            expectation = np.sum(np.exp(value)[:, :, None]*sensitivity, axis=1)
            sensitivity -= expectation[:, None, :]
        return value, sensitivity

    def evaluate(self, fields20, J, with_jac=True):
        """Return (log_pair, jac_log_pair) as read-only float64 NumPy arrays.

        Shapes: (n,2,2), (n,2,2,21). With with_jac=False the second result is
        None and sensitivities are skipped, unless the exact point is cached.
        J may be zero or negative. Cache is a single exact parameter point,
        private to this fixed-input instance; no source or disk cache is used.
        """
        import numpy as np

        fields20 = np.asarray(fields20, dtype=np.float64)
        coupling_array = np.asarray(J, dtype=np.float64)
        if fields20.shape != (20,) or not np.isfinite(fields20).all():
            raise ValueError('fields20 must be a finite array of shape (20,)')
        if coupling_array.ndim != 0 or not np.isfinite(coupling_array):
            raise ValueError('J must be one finite scalar')
        coupling = float(coupling_array)
        parameters = fields20.tobytes(), coupling
        if (parameters == self._cache_parameters
                and (not with_jac or self._cache_jacobian is not None)):
            return self._cache_value, self._cache_jacobian if with_jac else None
        fields = np.concatenate((fields20, [0.]))
        n_edges = len(self._edge_sequences)
        log_pair = np.empty((n_edges, 2, 2))
        jac = np.empty((n_edges, 2, 2, 21)) if with_jac else None
        alpha = np.empty((n_edges, 2))
        d_alpha = np.empty((n_edges, 2, 21)) if with_jac else None
        previous = derivative = None
        for site in range(max(0, self.max_length - 1)):
            previous, derivative = self._message(
                previous, derivative, self._encoded[site], fields, coupling, with_jac)
            queries = self._forward_queries[site]
            if len(queries):
                seq_ids = self._edge_sequences[queries]
                alpha[queries] = previous[seq_ids]
                if with_jac:
                    d_alpha[queries] = derivative[seq_ids]
        previous = derivative = None
        interaction = np.array(((1., -1.), (-1., 1.)))
        for site in range(self.max_length - 1, 0, -1):
            previous, derivative = self._message(
                previous, derivative, self._encoded[site], fields, coupling, with_jac)


            padding = site >= self._lengths
            previous[padding] = -np.log(2.)
            if with_jac:
                derivative[padding] = 0.
            queries = self._backward_queries[site]
            if not len(queries):
                continue
            seq_ids = self._edge_sequences[queries]
            value = (alpha[queries, :, None] + previous[seq_ids, None, :]
                     + coupling*interaction[None, :, :])
            normalizer = np.logaddexp.reduce(value.reshape(-1, 4), axis=1)
            value -= normalizer[:, None, None]
            log_pair[queries] = value
            if with_jac:
                sensitivity = (d_alpha[queries, :, None, :]
                               + derivative[seq_ids, None, :, :])
                sensitivity[:, :, :, 20] += interaction[None, :, :]
                expectation = np.sum(np.exp(value)[:, :, :, None]*sensitivity, axis=(1, 2))
                jac[queries] = sensitivity - expectation[:, None, None, :]
        log_pair = log_pair[self._inverse]
        if with_jac:
            jac = jac[self._inverse]
        if not np.isfinite(log_pair).all() or (with_jac and not np.isfinite(jac).all()):
            raise FloatingPointError('Nonfinite Ising messages or pair sensitivities')
        log_pair.setflags(write=False)
        if with_jac:
            jac.setflags(write=False)
        self._cache_parameters = parameters
        self._cache_value, self._cache_jacobian = log_pair, jac
        return log_pair, jac

    def differentiable_log_pair(self, fields_tensor20, J_tensor):
        """First-order torch wrapper using a saved analytic Jacobian.

        Both inputs must be real floating tensors on the same device. Fields
        have shape (20,), J has one element (its shape is preserved in backward).
        Output is (n,2,2) on that device with the promoted input dtype. Forward
        does NumPy float64 CPU message passing; no long-chain autograd graph is
        constructed. Backward contracts the saved Jacobian on the input device.
        Higher derivatives are intentionally unsupported.
        """
        import torch
        from torch.autograd.function import once_differentiable

        if not (isinstance(fields_tensor20, torch.Tensor) and isinstance(J_tensor, torch.Tensor)):
            raise TypeError('Both fields and J must be torch tensors')
        if (fields_tensor20.shape != (20,) or J_tensor.numel() != 1
                or not fields_tensor20.is_floating_point() or not J_tensor.is_floating_point()):
            raise ValueError('Use floating fields of shape (20,) and a one-element J')
        if fields_tensor20.device != J_tensor.device:
            raise ValueError('Fields and J must be on the same device')
        owner = self

        class PairFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, fields, coupling):
                need_jac = any(ctx.needs_input_grad)
                values, jacobian = owner.evaluate(
                    fields.detach().to(device='cpu', dtype=torch.float64).numpy(),
                    coupling.detach().to(device='cpu', dtype=torch.float64).item(),
                    with_jac=need_jac)
                dtype = torch.promote_types(fields.dtype, coupling.dtype)
                ctx.fields_dtype, ctx.coupling_dtype = fields.dtype, coupling.dtype
                ctx.coupling_shape = coupling.shape
                if need_jac:


                    accumulation_dtype = torch.promote_types(dtype, torch.float32)
                    ctx.save_for_backward(torch.tensor(jacobian, device=fields.device,
                                                        dtype=accumulation_dtype))
                return torch.tensor(values, device=fields.device, dtype=dtype)

            @staticmethod
            @once_differentiable
            def backward(ctx, grad_output):
                (jacobian,) = ctx.saved_tensors
                gradient = torch.einsum('nab,nabp->p', grad_output.to(jacobian.dtype), jacobian)
                grad_fields = (gradient[:20].to(ctx.fields_dtype)
                               if ctx.needs_input_grad[0] else None)
                grad_coupling = (gradient[20].to(ctx.coupling_dtype).reshape(ctx.coupling_shape)
                                 if ctx.needs_input_grad[1] else None)
                return grad_fields, grad_coupling

        return PairFunction.apply(fields_tensor20, J_tensor)

