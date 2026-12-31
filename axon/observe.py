"""Ephemeral inference observers. All tensors and native pointers stay in one worker."""

import ctypes as c
import hashlib
import re
import weakref

import numpy as np

from . import paths
from .structure import digest

MAX_VERSIONS = 8
MAX_NODES = 32000


class Node(c.Structure):
    _fields_ = [
        ("dims", c.c_int64 * 4),
        ("stride", c.c_uint64 * 4),
        ("offset", c.c_uint64),
        ("src", c.c_int32 * 10),
        ("view", c.c_int32),
        ("order", c.c_int32),
        ("flags", c.c_int32),
        ("name", c.c_char * 64),
        ("op", c.c_char * 64),
        ("kind", c.c_char * 24),
        ("buffer", c.c_char * 64),
    ]


def _label(raw):
    v = raw.decode("utf8", errors="replace")
    if not v.isprintable() or "/" in v or "\\" in v or re.search(r"0x[0-9a-f]{9,}", v, re.I):
        return "(unavailable)"
    return v


def _decode(raw, n, scheduled):
    records, seen = [], set()
    for i, t in enumerate((Node * n).from_buffer(raw)):
        args = list(t.src)
        while args and args[-1] == -1:
            args.pop()
        if any(v < -1 or v >= n or v == i for v in [*args, t.view]) or min(t.dims) < 0:
            return None
        if t.order >= 0:
            if t.order >= scheduled or t.order in seen:
                return None
            seen.add(t.order)
        # Shared format with the module observer. Inputs are ordered, with -1
        # for unused slots. A view's backing storage is a distinct relationship.
        records.append(
            [
                _label(t.name),
                _label(t.op),
                _label(t.kind),
                list(t.dims),
                args,
                t.view,
                t.order,
                _label(t.buffer),
                list(t.stride),
                t.offset,
                t.flags,
            ]
        )
    return records if len(seen) == scheduled else None


class Schedules:
    """Assign an ID only to an observed graph. Keep running when the budget is exhausted."""

    def __init__(self):
        self.versions = {}
        self.last = None
        self.nodes = 0

    def snapshot(self, key, kind, count, scheduled, read):
        if key in self.versions:
            return self.versions[key], None
        if (
            len(self.versions) >= MAX_VERSIONS
            or self.nodes + count > 64000
            or not 0 < scheduled <= count <= MAX_NODES
        ):
            return None, None
        nodes = read()
        if not nodes:
            return None, None
        self.nodes += count
        index = len(self.versions)
        self.versions[key] = index
        return index, {
            "event": "graph",
            "id": index,
            "kind": kind,
            "scheduled": scheduled,
            "digest": key,
            "nodes": nodes,
        }


class Native:
    """Observe the scheduler on the pinned llama.cpp backend."""

    def __init__(self, model, device, profile, graph, config, coordinate, focus=None, *, context=None):
        from .gg_engine import INT, GGEngine, P

        fast = paths.RUNTIME / "observer-fast.so"
        retained = profile == "retained" or (profile == "auto" and fast.is_file())
        self.profile = "retained" if retained else "synchronous"
        path = fast if retained else paths.RUNTIME / "observe.so"
        if not path.is_file():
            raise ValueError(
                "Build the retained observer with ./setup.sh --fast"
                if retained
                else "Run ./setup.sh to build the GGUF observer"
            )
        self.schedules = Schedules()
        self.graph = graph
        self.streams = config["streams"]
        self.k = config["top_k"] or 0
        self.coord = coordinate
        self.focus = focus
        self.detail = None
        self.engine = e = GGEngine(model, device, library=path, context=context)
        self.lib = lib = e.lib
        for name, result, args in (
            ("watch", INT, [P, P, c.c_size_t, INT, INT, INT, INT]),
            ("read", INT, [P]),
            ("piece", INT, [P, INT, P, INT]),
            ("graph_begin", INT, []),
            ("graph_same", c.c_bool, []),
            ("graph_end", P, [c.POINTER(INT), c.POINTER(INT)]),
        ):
            f = getattr(lib, "ax_" + name)
            f.argtypes = args
            f.restype = result

        if self.focus is not None:
            if not hasattr(lib, "ax_focus"):
                self.close()
                raise ValueError("Rebuild the native observer to capture full residuals")
            lib.ax_focus.argtypes = [P, P, c.c_size_t, INT]
            lib.ax_focus.restype = INT

    def start(self, prompt):
        self.ids = self.engine.tokens(prompt)
        return self.ids.tolist()

    def piece(self, token):
        buf = c.create_string_buffer(4096)
        n = self.lib.ax_piece(self.engine.handle, token, buf, len(buf))
        return buf.raw[:n].decode("utf8", errors="replace") if 0 <= n <= len(buf) else ""

    def text(self, result):
        return self.engine.decode(result)

    def stopped(self, token):
        return token == self.engine.channel_start or bool(self.lib.ax_end(self.engine.handle, token))

    def forward(self, token):
        ids = self.ids if token is None else np.array([token], dtype=np.int32)
        return self.batch(ids, reset=token is None)

    def batch(self, ids, *, reset, tail=False):
        e = self.engine
        out = np.empty((len(ids), e.layers, 4 * self.streams + 2 * self.k), dtype=np.float32)
        if self.graph and self.lib.ax_graph_begin() != c.sizeof(Node):
            raise ValueError("Observer ABI mismatch. Rebuild the native runtime")
        if self.lib.ax_watch(
            e.handle, out.ctypes.data, out.size, len(ids), self.streams, self.k, self.coord
        ):
            raise ValueError("Unsupported native observation shape")
        if self.focus is not None:
            x = self.detail = np.empty((len(ids), self.streams, e.width), dtype=np.float32)
            if self.lib.ax_focus(e.handle, x.ctypes.data, x.size, self.focus):
                raise ValueError("Unsupported full residual shape")
        if getattr(self, "heads", None):
            self.heads.begin(self, len(ids))
        if tail and hasattr(self.lib, "ax_tail"):
            self.lib.ax_tail.argtypes = [c.c_void_p]
            self.lib.ax_tail.restype = c.c_int
            if self.lib.ax_tail(e.handle):
                raise ValueError("Invalid chat sample")
        scores = e.step(ids, reset=reset)
        if self.lib.ax_read(e.handle):
            raise ValueError("The runtime returned ambiguous observations")
        return scores, out

    def schedule(self):
        if not self.graph:
            return None, None
        s = self.schedules
        same = self.lib.ax_graph_same()
        n, scheduled = c.c_int(), c.c_int()
        p = self.lib.ax_graph_end(c.byref(n), c.byref(scheduled))
        if same:
            return s.last, None
        s.last = None
        if not p or not 0 < scheduled.value <= n.value <= MAX_NODES:
            return None, None
        raw = (c.c_uint8 * (n.value * c.sizeof(Node))).from_address(p)
        key = hashlib.sha256(raw).hexdigest()
        s.last, table = s.snapshot(
            key, "ggml", n.value, scheduled.value, lambda: _decode(raw, n.value, scheduled.value)
        )
        return s.last, table

    def close(self):
        self.engine.close()


class Modules:
    """PyTorch module returns, with edges only for identical input/output tensor objects."""

    profile = "hooks"

    def __init__(self, model, device, profile, graph, config, coordinate, focus=None):
        from .hf_engine import HFEngine

        if profile != "auto":
            raise ValueError("Choose Auto for Transformers module hooks")
        if config["streams"] != 1:
            raise ValueError("The module observer needs a single residual stream")
        self.k = config["top_k"] or 0
        self.experts = config["experts"]
        self.graph = graph
        self.schedules = Schedules()
        self.coord = coordinate
        self.focus = focus
        self.detail = None
        self.hooks = []
        self.past = None
        self.engine = e = HFEngine(model, device, tracing=True)
        self.torch = e.torch
        self.blocks = {block: i for i, block in enumerate(e.blocks)}
        # Only the observed return contract (logits, selected scores, expert
        # indices) is supported. Never recompute selections from router logits.
        self.routers = {}
        if self.k and self.experts:
            for block, i in self.blocks.items():
                routers = [
                    sub
                    for sub in block.modules()
                    if type(sub).__name__
                    in {
                        "Qwen2MoeTopKRouter",
                        "Qwen3MoeTopKRouter",
                        "MixtralTopKRouter",
                        "OlmoeTopKRouter",
                        "GptOssTopKRouter",
                    }
                    and getattr(sub, "top_k", None) == self.k
                    and getattr(sub, "num_experts", None) == self.experts
                ]
                if len(routers) == 1:
                    self.routers[routers[0]] = i

    def start(self, prompt):
        self.ids = self.engine.tokens(prompt)
        self.listen()
        return self.ids[0].tolist()

    def listen(self):
        if self.hooks:
            return
        for name, module in self.engine.network.named_modules():
            if self.graph or module in self.blocks or module in self.routers:
                self.hooks.append(module.register_forward_hook(self._hook(name), with_kwargs=True))

    def silence(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def _hook(self, name):
        def observe(module, args, kwargs, out):
            t = self.torch
            if module in self.routers and isinstance(out, tuple) and len(out) == 3:
                logits, scores, ids = out
                if (
                    all(t.is_tensor(a) and a.ndim == 2 for a in out)
                    and ids.shape == scores.shape
                    and ids.shape[1] == self.k
                    and ids.dtype in (t.int32, t.int64)
                    and t.is_floating_point(scores)
                    and logits.shape == (ids.shape[0], self.experts)
                ):
                    i = self.routers[module]
                    if i in self.gates:
                        raise ValueError("Multiple router invocations for the same block")
                    self.gates[i] = t.cat([ids.float(), scores.float()], dim=-1)
            x = out[0] if isinstance(out, tuple) and out else out
            if hasattr(x, "logits"):
                x = x.logits
            elif hasattr(x, "last_hidden_state"):
                x = x.last_hidden_state
            if not t.is_tensor(x):
                return
            if (
                module in self.blocks
                and x.ndim == 3
                and x.shape[0] == 1
                and x.shape[-1] == self.engine.width
            ):
                # Leave reductions on device. Transfer all blocks together after the forward pass.
                if self.blocks[module] in self.stats:
                    raise ValueError("Multiple decoder invocations for the same block")
                h = x[0].float()
                if self.blocks[module] == self.focus:
                    self.vector = h.clone()
                idx = h.abs().argmax(dim=-1, keepdim=True)
                self.stats[self.blocks[module]] = t.stack(
                    [
                        h.square().mean(dim=-1).sqrt(),
                        h[:, self.coord],
                        h.gather(-1, idx).squeeze(-1),
                        idx.squeeze(-1).float(),
                    ],
                    dim=-1,
                )
            if self.graph and len(self.nodes) <= MAX_NODES:
                inputs = []
                for v in (*args, *kwargs.values()):
                    if t.is_tensor(v):
                        found = self.origins.get(id(v))
                        inputs.append(found[1] if found and found[0]() is v else -1)
                j = len(self.nodes)
                self.origins[id(x)] = (weakref.ref(x), j)
                self.nodes.append(
                    [
                        name or "(model)",
                        type(module).__name__,
                        str(x.dtype).removeprefix("torch."),
                        list(x.shape),
                        inputs,
                        -1,
                        j,
                        str(x.device),
                        [a * x.element_size() for a in x.stride()],
                        x.storage_offset() * x.element_size(),
                        0,
                    ]
                )

        return observe

    def piece(self, token):
        return self.engine.tokenizer.decode([token], skip_special_tokens=False)

    def text(self, result):
        return self.engine.tokenizer.decode(result, skip_special_tokens=True)

    def stopped(self, token):
        return token in self.engine.stop

    def forward(self, token):
        e, t = self.engine, self.torch
        self.stats, self.nodes, self.origins, self.gates = {}, [], {}, {}
        self.vector = None
        with t.inference_mode():
            ids = self.ids if token is None else t.tensor([[token]], dtype=t.long, device=e.device)
            if getattr(self, "heads", None):
                self.heads.begin(self, ids.shape[1])
            out = e.network(input_ids=ids, cache=self.past, use_cache=True, logits_to_keep=1)
            self.past = out.cache
            scores = out.logits[0, -1].float().cpu().numpy()
            rows = np.full((ids.shape[1], e.layers, 4 + 2 * self.k), np.nan, dtype=np.float32)
            for table, values in ((self.stats, slice(0, 4)), (self.gates, slice(4, None))):
                for n in {v.shape[0] for v in table.values()}:
                    if n in (1, ids.shape[1]):
                        layers = [i for i, v in table.items() if v.shape[0] == n]
                        rows[-n:, layers, values] = (
                            t.stack([table[i] for i in layers], dim=1).cpu().numpy()
                        )
            if self.focus is not None:
                self.detail = np.full((ids.shape[1], 1, e.width), np.nan, dtype=np.float32)
                if self.vector is not None and self.vector.shape[0] in (1, ids.shape[1]):
                    self.detail[-self.vector.shape[0] :, 0, :] = self.vector.cpu().numpy()
                self.vector = None
            return scores, rows

    def schedule(self):
        n = len(self.nodes)
        if not self.graph or not n or n > MAX_NODES:
            return None, None
        return self.schedules.snapshot(digest(self.nodes), "modules", n, n, lambda: self.nodes)

    def close(self):
        self.silence()
        self.past = None
        self.engine.close()
