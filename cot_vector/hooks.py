"""Residual-stream capture hooks for Qwen2-style decoder stacks.

Layer index l means "the residual stream after decoder block l" (0-indexed), which is
what `output_hidden_states=True` returns at hidden_states[l + 1].
"""
import torch


def _blocks(model):
    inner = model.model
    # VLMs (Qwen2.5-VL) keep the text decoder under model.model.language_model
    return inner.language_model.layers if hasattr(inner, "language_model") else inner.layers


class ResidualCapture:
    """Context manager capturing block outputs at the given layers.

    After a forward pass, `.acts[l]` holds a [batch, seq, hidden] tensor (float32, on CPU)
    for each requested layer. Capture is read-only: it never modifies the residual stream.
    """

    def __init__(self, model, layers):
        self.model = model
        self.layers = list(layers)
        self.acts = {}
        self._handles = []

    def _make_hook(self, l):
        def hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            self.acts[l] = h.detach().to(torch.float32).cpu()
        return hook

    def __enter__(self):
        blocks = _blocks(self.model)
        for l in self.layers:
            self._handles.append(blocks[l].register_forward_hook(self._make_hook(l)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False


class ResidualSteer:
    """Add `alpha * ||h[pos]|| * v_hat` to the residual stream at one layer and position.

    One-shot (default): applied only on the first forward pass (the prefill), so the
    intervention happens once, at the final input token, before any answer token is produced.
    Later decoding steps see it only through the KV cache, via attention over that one position.

    With `every_step=True` the addition is re-applied at each decoding step, to the residual of
    the token being generated. The layer is unchanged - this axis is "when/where", not "which
    layer". One-shot is the faithful test of "CoT induces a reusable latent state"; every-step
    is the stronger intervention that prior work uses when one-shot has no effect.

    `v` is normalized internally; alpha is therefore expressed as a fraction of the residual
    norm at the target position, which makes it comparable across layers (residual norms grow
    ~28x from layer 0 to 27 in Qwen2.5-7B).

    With `norm_preserving=True` the result is rescaled back to the original residual norm, so
    the intervention is a pure rotation. Plain addition grows the norm by ~sqrt(1 + alpha^2)
    for a direction orthogonal to h, which takes the model off-distribution past alpha ~2 and
    confounds "direction" with "magnitude".
    """

    def __init__(self, model, layer, v, alpha, pos=-1, norm_preserving=False, every_step=False,
                 generated_only=False):
        self.model = model
        self.layer = layer
        self.alpha = alpha
        self.pos = pos
        self.norm_preserving = norm_preserving
        self.every_step = every_step
        # generated_only: with every_step, skip the prefill pass and act only on generated tokens,
        # so this vector never touches the last prompt token (where a one-shot vector may act)
        self.generated_only = generated_only
        self.v_hat = (v / v.norm()).to(torch.float32)
        self.applied = 0
        self.last_delta_norm = None
        self._handle = None

    def _hook(self, module, args, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        if not self.every_step and (self.applied or h.shape[1] == 1):   # prefill only
            return output
        if self.generated_only and h.shape[1] != 1:                      # decode steps only
            return output
        h = h.clone()
        ref = h[:, self.pos].to(torch.float32).norm(dim=-1, keepdim=True)
        delta = (self.alpha * ref * self.v_hat.to(h.device)).to(h.dtype)
        new = h[:, self.pos] + delta
        if self.norm_preserving:
            new = new * (ref / new.to(torch.float32).norm(dim=-1, keepdim=True)).to(h.dtype)
        self.last_delta_norm = (new - h[:, self.pos]).to(torch.float32).norm().item()
        # mean over the steered positions (pos may be a list, e.g. K thinking slots)
        self.last_norm_ratio = (new.to(torch.float32).norm(dim=-1, keepdim=True) / ref).mean().item()
        h[:, self.pos] = new
        self.applied += 1
        return (h,) + output[1:] if is_tuple else h

    def __enter__(self):
        self._handle = _blocks(self.model)[self.layer].register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self._handle.remove()
        self._handle = None
        return False
