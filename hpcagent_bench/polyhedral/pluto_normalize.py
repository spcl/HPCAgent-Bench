# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rewrites of translator-emitted ``*_pluto_input.c`` that only polycc/ppcg see.

Each rewrite avoids a pet/Pluto defect (``pluto_affine.KNOWN_POLYCC_ISSUES``): POLYCC-010
(:func:`floord_subscripts`, :func:`opaque_helper_calls`), 012 (:func:`isolate_scops`),
014 (:func:`externalize_scop_scalars`), 015 (:func:`normalize_strided_loops`),
016 (:func:`inline_pinned_constants`), 017 (:func:`forward_substitute_scalars`,
:func:`fold_constant_sign_ternaries`, :func:`substitute_induction_scalars`).

Applied to scratch copies only; the file on disk stays the build's freshness key.
"""

import re

from hpcagent_bench.translators.numpyto_common.emit_helpers.tokens import split_top_level

__all__ = [
    "CONSTEXPR_RE",
    "FUNC_RE",
    "INT_DECL_RE",
    "KEEP_CALLS",
    "OPAQUE_PREFIX",
    "SCALAR_DECL_RE",
    "SCOP_BLOCK_RE",
    "SCOP_REGION_RE",
    "STRIDED_FOR_RE",
    "UNIT_FOR_RE",
    "block_end",
    "closed_form_body",
    "externalize_scop_scalars",
    "floord_subscripts",
    "fold_constant_sign_ternaries",
    "forward_substitute_scalars",
    "ident_re",
    "inline_pinned_constants",
    "isolate_scops",
    "normalize_ppcg_input",
    "normalize_scop_input",
    "normalize_strided_loops",
    "opaque_helper_calls",
    "param_names",
    "restore_output",
    "step_delta",
    "step_state",
    "substitute_induction_scalars",
]

#: Function-top scalar declaration emitted by ``_emit_body``.
SCALAR_DECL_RE = re.compile(
    r"^(?P<indent>[ \t]+)(?P<ctype>(?:double|float) _Complex|double|float|_Float16|bool|u?int(?:8|16|32|64)_t)"
    r" (?P<name>[A-Za-z_]\w*);$",
    re.MULTILINE,
)

#: Emitted entry point: one-line ``void <symbol>(<params>) {``, closed by column-0 ``}``.
FUNC_RE = re.compile(r"^void (?P<name>\w+)\((?P<params>[^\n]*)\) \{\n(?P<body>.*?)^\}\n", re.MULTILINE | re.DOTALL)

#: Non-unit literal-step for header: ``i += s`` or reverse ``--i``.
STRIDED_FOR_RE = re.compile(
    r"^(?P<indent>[ \t]*)for \(int64_t (?P<var>\w+) = (?P<lo>[^;\n]+); (?P=var) (?P<op>[<>]) (?P<hi>[^;\n]+); "
    r"(?:(?P=var) \+= \(?(?P<step>-?\d+)\)?|(?P<down>--)(?P=var))\) \{$",
    re.MULTILINE,
)

SCOP_REGION_RE = re.compile(r"#pragma scop.*?#pragma endscop", re.DOTALL)
#: Scop region with its opening pragma's indentation.
SCOP_BLOCK_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<region>#pragma scop\b.*?#pragma endscop\b)", re.DOTALL | re.MULTILINE
)


def ident_re(name: str) -> "re.Pattern[str]":
    """``name`` as a whole C identifier not preceded by ``.`` or ``->``."""
    return re.compile(rf"(?<![\w.>]){re.escape(name)}(?!\w)")


def _closing(text: str, open_idx: int, pair: tuple[str, str]) -> int:
    """Index of the bracket closing ``open_idx``; ``len(text)`` when unbalanced."""
    depth = 0
    for j in range(open_idx, len(text)):
        if text[j] == pair[0]:
            depth += 1
        elif text[j] == pair[1]:
            depth -= 1
            if not depth:
                return j
    return len(text)


def _index_spans(body: str) -> list[tuple[int, int]]:
    """Spans where names act as integers polycc must model: subscripts, for headers, conditions."""
    spans: list[tuple[int, int]] = []
    spans.extend((m.start(), _closing(body, m.start(), ("[", "]"))) for m in re.finditer(r"\[", body))
    spans.extend(
        (m.end() - 1, _closing(body, m.end() - 1, ("(", ")"))) for m in re.finditer(r"\b(?:for|if|while) \(", body)
    )
    return spans


def param_names(params: str) -> list[str]:
    """Parameter names of a one-line C parameter list, skipping commas inside calls."""
    names: list[str] = []
    for part in split_top_level(params):
        m = re.search(r"(\w+)\s*(?:\[.*)?$", part)
        if m is None:
            raise ValueError(f"unparseable parameter {part!r}")
        names.append(m.group(1))
    return names


def externalize_scop_scalars(text: str) -> str:
    """POLYCC-014: local scalars used only as values inside scops become ``name[0]`` cells passed
    to a static ``<symbol>_pluto_scop``.

    Scalars used outside scops or inside subscripts/headers/conditions stay local, since
    ``name[0]`` would make an affine index data-dependent.
    """
    out: list[str] = []
    pos = 0
    for fm in FUNC_RE.finditer(text):
        body = fm.group("body")
        regions = [(m.start(), m.end()) for m in SCOP_REGION_RE.finditer(body)]
        if not regions:
            continue
        index_spans = _index_spans(body)
        moved: list[tuple[str, str, str]] = []  # (decl line, ctype, name)
        for dm in SCALAR_DECL_RE.finditer(body):
            uses = [
                m.start() for m in ident_re(dm.group("name")).finditer(body) if not dm.start() <= m.start() < dm.end()
            ]
            if not uses:
                continue
            if not all(any(lo <= u < hi for lo, hi in regions) for u in uses):
                continue
            if any(lo <= u <= hi for u in uses for lo, hi in index_spans):
                continue
            moved.append((dm.group(0), dm.group("ctype"), dm.group("name")))
        if not moved:
            continue
        name, params = fm.group("name"), fm.group("params")
        inner_body = body
        for line, _ctype, var in moved:
            inner_body = inner_body.replace(line + "\n", "", 1)
            inner_body = ident_re(var).sub(f"{var}[0]", inner_body)
        inner = f"{name}_pluto_scop"
        extra = ", ".join(f"{ctype} *restrict {var}" for _line, ctype, var in moved)
        args = ", ".join([*param_names(params), *(f"&{var}" for _l, _c, var in moved)])
        decls = "".join(f"{line}\n" for line, _c, _v in moved)
        indent = moved[0][0][: len(moved[0][0]) - len(moved[0][0].lstrip())]
        out.append(text[pos : fm.start()])
        out.append(f"static void {inner}({params}, {extra}) {{\n{inner_body}}}\n")
        out.append(f"void {name}({params}) {{\n{decls}{indent}{inner}({args});\n}}\n")
        pos = fm.end()
    out.append(text[pos:])
    return "".join(out)


def normalize_strided_loops(text: str) -> str:
    """POLYCC-015: rewrite literal non-unit or reverse loops as forward unit-stride loops."""
    while True:
        m = STRIDED_FOR_RE.search(text)
        if m is None:
            return text
        step = -1 if m.group("down") else int(m.group("step"))
        indent, var = m.group("indent"), m.group("var")
        if step in (0, 1):
            raise ValueError(f"step {step} spelled as += in {m.group(0)!r}")
        counter = f"{var}_pn"
        serial = 0
        while re.search(rf"\b{counter}\b", text):
            serial += 1
            counter = f"{var}_pn{serial}"
        end = text.find(f"\n{indent}}}", m.end())
        if end < 0:
            raise ValueError(f"no closing brace for {m.group(0)!r}")
        value = f"({m.group('lo')} + ({step}) * {counter})"
        header = f"{indent}for (int64_t {counter} = 0; {value} {m.group('op')} {m.group('hi')}; ++{counter}) {{"
        body = ident_re(var).sub(value, text[m.end() : end])
        text = text[: m.start()] + header + body + text[end:]


#: Pinned knob (``numpyto_c.emit.pinned_const_block``); C23 ``constexpr`` breaks pet's parser.
CONSTEXPR_RE = re.compile(r"^constexpr (?P<ctype>[\w ]+?) (?P<name>\w+) = (?P<value>[^;\n]+);$", re.MULTILINE)

#: Emitter's integer scalar locals that can carry an index.
INT_DECL_RE = re.compile(r"^(?P<indent>[ \t]+)(?P<ctype>u?int(?:8|16|32|64)_t) (?P<name>[A-Za-z_]\w*);$", re.MULTILINE)

#: Scalar-helper calls in a scop whose body pet may see.
KEEP_CALLS = frozenset({"floord", "ceild", "min", "max", "for", "if", "while", "return", "sizeof"})

#: Prefix of body-less helper stand-ins; stripped by :func:`restore_output`.
OPAQUE_PREFIX = "__pluto_opaque_"


def inline_pinned_constants(text: str) -> str:
    """POLYCC-016: inline each ``constexpr`` knob as ``static const`` plus literal substitution."""
    for m in list(CONSTEXPR_RE.finditer(text)):
        name, value = m.group("name"), m.group("value")
        head, tail = text[: m.start()], text[m.end() :]
        text = f"{head}static const {m.group('ctype')} {name} = {value};{ident_re(name).sub(f'({value})', tail)}"
    return text


def block_end(text: str, start: int, indent: str) -> int:
    """End index of the block at ``indent`` starting at ``start``."""
    pos = text.find("\n", start)
    while pos >= 0:
        line_end = text.find("\n", pos + 1)
        line = text[pos + 1 : line_end if line_end >= 0 else len(text)]
        stripped = line.lstrip()
        if stripped and (len(line) - len(stripped) < len(indent) or stripped.startswith("#pragma")):
            return pos
        pos = line_end
    return len(text)


def forward_substitute_scalars(text: str) -> str:
    """POLYCC-017: substitute a single-assignment integer local with its expression at every use.

    pet treats such a scalar as data, losing affine subscripts and loop steps.
    """
    changed = True
    while changed:
        changed = False
        for dm in INT_DECL_RE.finditer(text):
            name = dm.group("name")
            assigns = list(
                re.finditer(rf"^(?P<indent>[ \t]+){re.escape(name)} = (?P<rhs>[^;\n]+);$", text, re.MULTILINE)
            )
            if len(assigns) != 1:
                continue
            am = assigns[0]
            rhs = am.group("rhs")
            if "[" in rhs or "?" in rhs:
                continue
            locals_ = {d.group("name") for d in SCALAR_DECL_RE.finditer(text)}
            if any(tok in locals_ for tok in re.findall(r"[A-Za-z_]\w*", rhs)):
                continue
            region = next((r for r in SCOP_REGION_RE.finditer(text) if r.start() < am.start() < r.end()), None)
            if region is None:
                continue
            end = min(block_end(text, am.start(), am.group("indent")), region.end())
            uses = [
                u.start()
                for u in ident_re(name).finditer(text)
                if u.start() not in (dm.start("name"), am.start("indent") + len(am.group("indent")))
            ]
            if not uses or not all(am.end() <= u < end for u in uses):
                continue
            body = ident_re(name).sub(f"({rhs})", text[am.end() : end])
            text = text[: dm.start()] + text[dm.end() + 1 : am.start()] + body[1:] + text[end:]
            changed = True
            break
    return text


def fold_constant_sign_ternaries(text: str) -> str:
    """Fold ``((<literal>) > 0 ? a : b)`` loop conditions once the step is literal."""
    while True:
        m = re.search(r"\(\(\((?P<lit>-?\d+)\)\) > 0 \? |\(\((?P<lit2>-?\d+)\) > 0 \? ", text)
        if m is None:
            return text
        lit = int(m.group("lit") or m.group("lit2"))
        close = _closing(text, m.start(), ("(", ")"))
        inner = text[m.end() : close]
        depth, split = 0, -1
        for j, ch in enumerate(inner):
            depth += (ch in "([" and 1) or 0
            depth -= (ch in ")]" and 1) or 0
            if ch == ":" and depth == 0:
                split = j
                break
        if split < 0:
            return text
        pick = inner[:split].strip() if lit > 0 else inner[split + 1 :].strip()
        text = text[: m.start()] + pick + text[close + 1 :]


UNIT_FOR_RE = re.compile(
    r"^(?P<indent>[ \t]*)for \(int64_t (?P<var>\w+) = (?P<lo>[^;\n]+); [^;\n]+; \+\+(?P=var)\) \{$", re.MULTILINE
)
_STEP_ASSIGN_RE = re.compile(r"^(?P<var>\w+) = \(?(?P<src>\w+)(?: (?P<op>[-+]) (?P<c>\d+))?\)?;$")


def step_delta(sm: "re.Match[str]") -> tuple[str, int]:
    """``(source variable, signed literal)`` of a :data:`_STEP_ASSIGN_RE` match."""
    return sm.group("src"), int(sm.group("c") or 0) * (-1 if sm.group("op") == "-" else 1)


def step_state(lines: list[str], inner: str, ints: set[str]) -> dict[str, tuple[str, int]]:
    """Top-level literal-step integer locals as ``{var: (base, offset)}``."""
    state: dict[str, tuple[str, int]] = {}
    for line in lines:
        if not line.startswith(inner) or line.startswith(inner + " "):
            continue
        sm = _STEP_ASSIGN_RE.match(line.strip())
        if sm is None or sm.group("var") not in ints:
            continue
        src, c = step_delta(sm)
        if src not in ints:
            return {}
        base, off = state.get(src, (src, 0))
        state[sm.group("var")] = (base, off + c)
    return state


def closed_form_body(
    lines: list[str], step_lines: list[str], cands: set[str], steps: dict[str, tuple[str, int]], trip: str
) -> list[str] | None:
    """Body with step lines dropped and candidates replaced by their closed form; ``None`` if a
    candidate is read before any value is known."""
    cur: dict[str, tuple[str, int]] = {b: (b, 0) for b in steps}
    new_lines: list[str] = []
    for source_line in lines:
        sm = _STEP_ASSIGN_RE.match(source_line.strip())
        if sm is not None and sm.group("var") in cands and source_line in step_lines:
            src, c = step_delta(sm)
            b, off = cur[src]
            cur[sm.group("var")] = (b, off + c)
            continue
        line = source_line
        for v in cands:
            if ident_re(v).search(line):
                if v not in cur:
                    return None
                b, off = cur[v]
                init, step = steps[b]
                line = ident_re(v).sub(f"({init} + ({step}) * {trip} + ({off}))", line)
        new_lines.append(line)
    return new_lines


def substitute_induction_scalars(text: str) -> str:
    """POLYCC-017: replace literal-step induction scalars with closed forms of the loop counter."""
    for lm in UNIT_FOR_RE.finditer(text):
        indent, var, lo = lm.group("indent"), lm.group("var"), lm.group("lo")
        end = text.find(f"\n{indent}}}", lm.end())
        if end < 0:
            continue
        body = text[lm.end() : end]
        lines = body.split("\n")
        inner = indent + "  "
        ints = {d.group("name") for d in INT_DECL_RE.finditer(text)}
        state = step_state(lines, inner, ints)
        if not state:
            continue
        cands = set(state)
        # Candidate assignments inside the loop must be among the step lines above.
        step_lines = [ln for ln in lines if (m2 := _STEP_ASSIGN_RE.match(ln.strip())) and m2.group("var") in cands]
        if any(re.match(rf"\s*{re.escape(v)} = ", ln) for v in cands for ln in lines if ln not in step_lines):
            continue
        bases = {b for b, _ in state.values()}
        if not bases <= cands or any(state[b][0] != b for b in bases):
            continue
        head = text[: lm.start()]
        inits: dict[str, re.Match[str]] = {}
        for b in bases:
            ims = list(re.finditer(rf"^{re.escape(indent)}{re.escape(b)} = (?P<lit>-?\d+);$", head, re.MULTILINE))
            if ims:
                inits[b] = ims[-1]
        if set(inits) != bases:
            continue
        tail = text[end:]
        if any(
            ident_re(v).search(tail[: tail.find("#pragma endscop") if "#pragma endscop" in tail else len(tail)])
            for v in cands
        ):
            continue
        if any(ident_re(v).search(head[inits[b].end() :]) for v in cands for b in inits):
            continue
        steps = {b: (inits[b].group("lit"), state[b][1]) for b in bases}
        new_lines = closed_form_body(lines, step_lines, cands, steps, f"({var} - ({lo}))")
        if new_lines is None:
            continue
        new_head = head
        for b in sorted(bases, key=lambda n: inits[n].start(), reverse=True):
            im = inits[b]
            new_head = new_head[: im.start()] + new_head[im.end() + 1 :]
        for v in cands:
            new_head = re.sub(
                rf"^[ \t]+u?int(?:8|16|32|64)_t {re.escape(v)};\n", "", new_head, count=1, flags=re.MULTILINE
            )
        header = lm.group(0)
        return substitute_induction_scalars(new_head + header + "\n".join(new_lines) + tail)
    return text


def floord_subscripts(text: str) -> str:
    """POLYCC-010: spell ``floord(a, c)`` in scop subscripts as the ternary pet models."""
    out: list[str] = []
    pos = 0
    for region in SCOP_REGION_RE.finditer(text):
        chunk = region.group(0)
        spans = [(m.start(), _closing(chunk, m.start(), ("[", "]"))) for m in re.finditer(r"\[", chunk)]

        def repl(m: "re.Match[str]", spans: list[tuple[int, int]] = spans) -> str:
            if not any(lo < m.start() < hi for lo, hi in spans):
                return m.group(0)
            a, c = m.group("a"), m.group("c")
            return f"((({a}) < 0) ? -((-({a}) + {c} - 1) / {c}) : ({a}) / {c})"

        chunk = re.sub(r"floord\((?P<a>[^,()]+(?:\([^()]*\)[^,()]*)*), (?P<c>[1-9]\d*)\)", repl, chunk)
        out.append(text[pos : region.start()])
        out.append(chunk)
        pos = region.end()
    out.append(text[pos:])
    return "".join(out)


def opaque_helper_calls(text: str) -> str:
    """POLYCC-010: route prelude helper calls in scops to body-less stand-ins pet keeps as calls."""
    arity = {
        m.group(1): len(m.group(2).split(",")) for m in re.finditer(r"^#define (\w+)\(([^)]*)\)", text, re.MULTILINE)
    }
    for m in re.finditer(r"^static inline [\w ]+?\b(\w+)\(([^)]*)\)", text, re.MULTILINE):
        arity.setdefault(m.group(1), len(m.group(2).split(",")))
    helpers = set(arity) - KEEP_CALLS
    used: set[str] = set()
    out: list[str] = []
    pos = 0
    for region in SCOP_REGION_RE.finditer(text):
        chunk = region.group(0)
        for h in helpers:
            if re.search(rf"(?<![\w.]){h}\(", chunk):
                used.add(h)
                chunk = re.sub(rf"(?<![\w.]){h}\(", f"{OPAQUE_PREFIX}{h}(", chunk)
        out.append(text[pos : region.start()])
        out.append(chunk)
        pos = region.end()
    out.append(text[pos:])
    text = "".join(out)
    if not used:
        return text
    protos = "".join(f"double {OPAQUE_PREFIX}{h}({', '.join(['double'] * arity[h])});\n" for h in sorted(used))
    fm = FUNC_RE.search(text)
    at = fm.start() if fm else 0
    return text[:at] + protos + text[at:]


def restore_output(transformed: str) -> str:
    """polycc's output with :func:`opaque_helper_calls` stand-ins renamed back."""
    transformed = re.sub(rf"^double {OPAQUE_PREFIX}\w+\([^)\n]*\);\n", "", transformed, flags=re.MULTILINE)
    return transformed.replace(OPAQUE_PREFIX, "")


def normalize_ppcg_input(text: str) -> str:
    """Rewrites PPCG's pet needs, preserving the signature and adding no host local.

    Local scalars stay put (a pointer cell would be a host stack address on the device), and
    helper calls keep their names.
    """
    text = inline_pinned_constants(text)
    text = forward_substitute_scalars(text)
    text = fold_constant_sign_ternaries(text)
    text = normalize_strided_loops(text)
    text = substitute_induction_scalars(text)
    return floord_subscripts(text)


def isolate_scops(text: str) -> str:
    """Wrap each ``#pragma scop`` region in its own block when there are several (POLYCC-012)."""
    if len(SCOP_REGION_RE.findall(text)) < 2:
        return text
    return SCOP_BLOCK_RE.sub(r"\g<indent>{\n\g<region>\n\g<indent>}", text)


def normalize_scop_input(text: str) -> str:
    """Apply every rewrite in dependency order; see the module docstring."""
    return isolate_scops(externalize_scop_scalars(opaque_helper_calls(normalize_ppcg_input(text))))
