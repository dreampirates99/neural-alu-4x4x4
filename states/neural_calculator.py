from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import sys
import threading
import time
import webbrowser

# =========================================================
# 1. LOAD COMPILED FROZEN NEURAL LUTS (SHA-256: 3a0b79bf...)
# =========================================================
EXPECTED_SHA = (
    "3a0b79bfb51d476db13fc4dc76eaba8252fdc4e334abb8367cd71c326d730b15"
)
COMPILED_FILE = "neural_alu_compiled.py"
WEIGHTS_CANDIDATES = [
    "unified_64digit_body.pt",
    "/kaggle/input/datasets/manishkhutade/unified-64digit-body/unified_64digit_body.pt",
]


def load_luts():
  for search_dir in [".", "/kaggle/working"]:
    candidate = os.path.join(search_dir, COMPILED_FILE)
    if os.path.exists(candidate):
      if search_dir not in sys.path:
        sys.path.insert(0, search_dir)
      from neural_alu_compiled import LUT_ADD_C, LUT_ADD_D, LUT_MUL_C, LUT_MUL_D

      return LUT_ADD_D, LUT_ADD_C, LUT_MUL_D, LUT_MUL_C

  # Auto-extract from unified_64digit_body.pt if neural_alu_compiled.py is not yet present
  import hashlib
  import torch
  import torch.nn as nn

  weights_path = next(
      (p for p in WEIGHTS_CANDIDATES if os.path.exists(p)), None
  )
  if weights_path is None:
    raise FileNotFoundError(
        "Place 'neural_alu_compiled.py' or 'unified_64digit_body.pt' in the"
        " same directory."
    )

  torch.set_default_dtype(torch.float64)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

  class NeuralCell4x4x4(nn.Module):

    def __init__(self):
      super().__init__()
      self.weights = nn.Parameter(torch.randn(4, 4, 4) * 0.3)
      self.bias = nn.Parameter(torch.randn(4, 4, 4) * 0.2)
      self.mix_x = nn.Parameter(torch.eye(4) + torch.randn(4, 4) * 0.25)
      self.mix_y = nn.Parameter(torch.eye(4) + torch.randn(4, 4) * 0.25)
      self.mix_z = nn.Parameter(torch.eye(4) + torch.randn(4, 4) * 0.25)

    def forward(self, cube):
      h = torch.einsum("ij,bjkl->bikl", self.mix_x, cube)
      h = torch.einsum("ik,bjkl->bjil", self.mix_y, h)
      h = torch.einsum("il,bjkl->bjki", self.mix_z, h)
      return torch.nn.functional.silu(h * self.weights + self.bias)

  class NeuralColumnALUOrgan(nn.Module):

    def __init__(self, carry_scale=2.0, num_cells=5):
      super().__init__()
      self.carry_scale = carry_scale
      self.proj_a = nn.Parameter(torch.randn(1, 4, 4, 4) * 0.5)
      self.proj_b = nn.Parameter(torch.randn(1, 4, 4, 4) * 0.5)
      self.proj_c = nn.Parameter(torch.randn(1, 4, 4, 4) * 0.5)
      self.proj_op = nn.Parameter(torch.randn(1, 4, 4, 4) * 0.5)
      self.proj_bias = nn.Parameter(torch.randn(1, 4, 4, 4) * 0.3)
      self.core_cells = nn.ModuleList(
          [NeuralCell4x4x4() for _ in range(num_cells)]
      )
      self.out_digit_readout = nn.Parameter(torch.randn(4, 4, 4) * 0.1)
      self.out_carry_readout = nn.Parameter(torch.randn(4, 4, 4) * 0.1)

    def forward(self, da, db, carry_in, op_code):
      cube = (
          (da / 10.0).view(-1, 1, 1, 1) * self.proj_a
          + (db / 10.0).view(-1, 1, 1, 1) * self.proj_b
          + (carry_in / self.carry_scale).view(-1, 1, 1, 1) * self.proj_c
          + op_code.view(-1, 1, 1, 1) * self.proj_op
          + self.proj_bias
      )
      state = torch.tanh(cube)
      for cell in self.core_cells:
        state = state + cell(state)
      digit_out = (state * self.out_digit_readout).sum(dim=(1, 2, 3)) * 10.0
      carry_out = (state * self.out_carry_readout).sum(
          dim=(1, 2, 3)
      ) * self.carry_scale
      return digit_out, carry_out

  class Unified64DigitBody(nn.Module):

    def __init__(self):
      super().__init__()
      self.add_sub_organ = NeuralColumnALUOrgan(carry_scale=2.0, num_cells=5)
      self.mul_organ = NeuralColumnALUOrgan(carry_scale=9.0, num_cells=7)

  body = Unified64DigitBody().to(device)
  body.load_state_dict(
      torch.load(weights_path, map_location=device, weights_only=True)
  )
  body.eval()

  h = hashlib.sha256()
  for k in sorted(body.state_dict().keys()):
    h.update(k.encode())
    h.update(body.state_dict()[k].detach().cpu().contiguous().numpy().tobytes())
  assert h.hexdigest() == EXPECTED_SHA, "Weight SHA-256 mismatch!"

  with torch.no_grad():
    vd = torch.arange(-9, 10, device=device, dtype=torch.float64)
    vc = torch.arange(-1, 2, device=device, dtype=torch.float64)
    vo = torch.tensor([-1.0, 0.0], device=device, dtype=torch.float64)
    ga, gb, gc, go = torch.meshgrid(vd, vd, vc, vo, indexing="ij")
    pd, pc = body.add_sub_organ(
        ga.flatten(), gb.flatten(), gc.flatten(), go.flatten()
    )
    add_d = torch.round(pd).cpu().to(torch.int64).view(19, 19, 3, 2).tolist()
    add_c = torch.round(pc).cpu().to(torch.int64).view(19, 19, 3, 2).tolist()

    vm = torch.arange(0, 10, device=device, dtype=torch.float64)
    ma, mb = torch.meshgrid(vm, vm, indexing="ij")
    md, mc = body.mul_organ(
        ma.flatten(),
        mb.flatten(),
        torch.zeros(100, device=device),
        torch.ones(100, device=device),
    )
    mul_d = torch.round(md).cpu().to(torch.int64).view(10, 10).tolist()
    mul_c = torch.round(mc).cpu().to(torch.int64).view(10, 10).tolist()

  with open(COMPILED_FILE, "w") as f:
    f.write(
        f"# Compiled from Unified64DigitBody (SHA-256: {EXPECTED_SHA})\n"
        f"LUT_ADD_D = {repr(add_d)}\n"
        f"LUT_ADD_C = {repr(add_c)}\n"
        f"LUT_MUL_D = {repr(mul_d)}\n"
        f"LUT_MUL_C = {repr(mul_c)}\n"
    )
  return add_d, add_c, mul_d, mul_c


LUT_ADD_D, LUT_ADD_C, LUT_MUL_D, LUT_MUL_C = load_luts()


# =========================================================
# 2. ARBITRARY-PRECISION NEURAL ENGINE (+, -, *, /, sqrt, e, pi)
# =========================================================
def strip_zeros(digits):
  i = 0
  n = len(digits)
  while i < n - 1 and digits[i] == 0:
    i += 1
  return digits[i:]


def cmp_mag(a, b):
  a, b = strip_zeros(a), strip_zeros(b)
  if len(a) != len(b):
    return 1 if len(a) > len(b) else -1
  for x, y in zip(a, b):
    if x != y:
      return 1 if x > y else -1
  return 0


def str_to_digits(s):
  return [int(ch) for ch in s]


def digits_to_str(d):
  return "".join(map(str, d))


def add_mag(a, b):
  a, b = strip_zeros(a), strip_zeros(b)
  n = max(len(a), len(b)) + 1
  pa = [0] * (n - len(a)) + a
  pb = [0] * (n - len(b)) + b
  out = [0] * n
  c = 0
  for i in range(n - 1, -1, -1):
    ai, bi, ci = pa[i] + 9, pb[i] + 9, c + 1
    out[i] = LUT_ADD_D[ai][bi][ci][1]
    c = LUT_ADD_C[ai][bi][ci][1]
  return strip_zeros(out)


def sub_mag(a, b):
  a, b = strip_zeros(a), strip_zeros(b)
  n = len(a)
  pb = [0] * (n - len(b)) + b
  signed_out = [0] * n
  c = 0
  for i in range(n - 1, -1, -1):
    ai, bi, ci = a[i] + 9, pb[i] + 9, c + 1
    signed_out[i] = LUT_ADD_D[ai][bi][ci][0]
    c = LUT_ADD_C[ai][bi][ci][0]

  borrow = 0
  for i in range(n - 1, -1, -1):
    val = signed_out[i] + borrow
    if val < 0:
      signed_out[i] = val + 10
      borrow = -1
    else:
      signed_out[i] = val
      borrow = 0
  return strip_zeros(signed_out)


def schoolbook_mul_mag(a, b):
  a, b = strip_zeros(a), strip_zeros(b)
  if a == [0] or b == [0]:
    return [0]
  n, m = len(a), len(b)
  diag = [0] * (n + m)
  for i in range(n):
    ai = a[i]
    if ai == 0:
      continue
    row_d = LUT_MUL_D[ai]
    row_c = LUT_MUL_C[ai]
    for j in range(m):
      bj = b[j]
      diag[i + j + 1] += row_d[bj]
      diag[i + j] += row_c[bj]

  acc = [0]
  shift = 0
  while any(x > 0 for x in diag):
    plane = [x % 10 for x in diag] + [0] * shift
    acc = add_mag(acc, plane)
    diag = [x // 10 for x in diag]
    shift += 1
  return strip_zeros(acc)


def karatsuba_mul_mag(a, b, cutoff=64):
  a, b = strip_zeros(a), strip_zeros(b)
  if a == [0] or b == [0]:
    return [0]
  raw_n = max(len(a), len(b))
  if raw_n <= cutoff:
    return schoolbook_mul_mag(a, b)

  n = 1 << (raw_n - 1).bit_length()
  m = n // 2
  pa = [0] * (n - len(a)) + a
  pb = [0] * (n - len(b)) + b
  a1, a0 = pa[:m], pa[m:]
  b1, b0 = pb[:m], pb[m:]

  z0 = karatsuba_mul_mag(a0, b0, cutoff)
  z2 = karatsuba_mul_mag(a1, b1, cutoff)
  z1_full = karatsuba_mul_mag(add_mag(a1, a0), add_mag(b1, b0), cutoff)
  z1 = sub_mag(sub_mag(z1_full, z2), z0)

  res = add_mag(z2 + [0] * (2 * m), z1 + [0] * m)
  return strip_zeros(add_mag(res, z0))


def div_mag_exact(a, b, frac_digits=50):
  a, b = strip_zeros(a), strip_zeros(b)
  if b == [0]:
    raise ZeroDivisionError("Cannot divide by zero")
  if a == [0]:
    return [0] * (frac_digits + 1)

  num = a + [0] * frac_digits
  q = []
  rem = [0]
  mults = [[0]]
  cur = [0]
  for _ in range(9):
    cur = add_mag(cur, b)
    mults.append(cur)

  for d in num:
    rem = strip_zeros(rem + [d])
    digit = 0
    for k in range(9, 0, -1):
      if cmp_mag(rem, mults[k]) >= 0:
        rem = sub_mag(rem, mults[k])
        digit = k
        break
    q.append(digit)
  return q


def sqrt_mag_exact(a, frac_digits=50):
  a = strip_zeros(a)
  if a == [0]:
    return [0] * (frac_digits + 1)
  scaled = a + [0] * (2 * frac_digits)
  x = [1] + [0] * ((len(scaled) + 1) // 2)
  two = [2]
  while True:
    q = strip_zeros(div_mag_exact(scaled, x, frac_digits=0))
    x_next = strip_zeros(div_mag_exact(add_mag(x, q), two, frac_digits=0))
    if cmp_mag(x_next, x) >= 0:
      return x
    x = x_next


def compute_e(precision=50):
  guard = precision + 8
  one = [1] + [0] * guard
  total = list(one)
  term = list(one)
  k = 1
  while term != [0]:
    term = strip_zeros(div_mag_exact(term, str_to_digits(str(k)), frac_digits=0))
    if term == [0]:
      break
    total = add_mag(total, term)
    k += 1
  return format_number(1, total[:-8], precision)


def compute_pi(precision=50):
  guard = precision + 8

  def arctan_inv(x_int):
    one = [1] + [0] * guard
    x_d = str_to_digits(str(x_int))
    x2_d = str_to_digits(str(x_int * x_int))
    term = strip_zeros(div_mag_exact(one, x_d, frac_digits=0))
    total = list(term)
    k = 3
    sign = -1
    while term != [0]:
      term = strip_zeros(div_mag_exact(term, x2_d, frac_digits=0))
      if term == [0]:
        break
      addend = strip_zeros(
          div_mag_exact(term, str_to_digits(str(k)), frac_digits=0)
      )
      if addend == [0]:
        break
      total = add_mag(total, addend) if sign == 1 else sub_mag(total, addend)
      sign = -sign
      k += 2
    return total

  t1 = karatsuba_mul_mag([1, 6], arctan_inv(5))
  t2 = karatsuba_mul_mag([4], arctan_inv(239))
  pi_raw = sub_mag(t1, t2)
  return format_number(1, pi_raw[:-8], precision)


def parse_number(s):
  s = s.strip().replace("_", "").replace(" ", "")
  if not s:
    raise ValueError("Empty input")
  sign = 1
  if s.startswith("-"):
    sign = -1
    s = s[1:]
  elif s.startswith("+"):
    s = s[1:]
  if "." in s:
    ip, fp = s.split(".", 1)
    ip = ip or "0"
    fp = fp or "0"
  else:
    ip, fp = s, ""
  if not ip.isdigit() or (fp and not fp.isdigit()):
    raise ValueError(f"Invalid number: {s}")
  digits = strip_zeros(str_to_digits(ip + fp))
  if digits == [0]:
    sign = 1
  return sign, digits, len(fp)


def format_number(sign, digits, frac_len):
  digits = strip_zeros(digits)
  if digits == [0]:
    return "0"
  prefix = "-" if sign < 0 else ""
  if frac_len == 0:
    return prefix + digits_to_str(digits)
  if len(digits) <= frac_len:
    digits = [0] * (frac_len - len(digits) + 1) + digits
  int_part = digits_to_str(digits[:-frac_len])
  frac_part = digits_to_str(digits[-frac_len:]).rstrip("0")
  return prefix + (f"{int_part}.{frac_part}" if frac_part else int_part)


def calculate_neural(a_str, op, b_str="", precision=50):
  precision = max(1, min(1000, int(precision)))
  if op == "const_e":
    return compute_e(precision)
  if op == "const_pi":
    return compute_pi(precision)

  sa, da, fa = parse_number(a_str)
  if op == "sqrt":
    if sa < 0:
      raise ValueError("Square root of negative number")
    if fa % 2 == 1:
      da = da + [0]
      fa += 1
    return format_number(1, sqrt_mag_exact(da, precision), (fa // 2) + precision)

  if op == "inv":
    return calculate_neural("1", "/", a_str, precision)

  if op == "sqr":
    return format_number(1, karatsuba_mul_mag(da, da), fa * 2)

  sb, db, fb = parse_number(b_str)

  if op in ("+", "-"):
    if op == "-":
      sb = -sb
    f = max(fa, fb)
    da_al = da + [0] * (f - fa)
    db_al = db + [0] * (f - fb)
    if sa == sb:
      return format_number(sa, add_mag(da_al, db_al), f)
    c = cmp_mag(da_al, db_al)
    if c == 0:
      return "0"
    if c > 0:
      return format_number(sa, sub_mag(da_al, db_al), f)
    return format_number(sb, sub_mag(db_al, da_al), f)

  if op == "*":
    return format_number(sa * sb, karatsuba_mul_mag(da, db), fa + fb)

  if op == "/":
    if fa >= fb:
      da_al, db_al = da, db + [0] * (fa - fb)
    else:
      da_al, db_al = da + [0] * (fb - fa), db
    return format_number(sa * sb, div_mag_exact(da_al, db_al, precision), precision)

  if op == "^":
    if fb != 0:
      raise ValueError("Exponent must be an integer")
    exp_val = int(digits_to_str(db))
    if exp_val == 0:
      return "1"

    # Estimate output digit count instead of capping the exponent directly
    est_digits = len(da) * exp_val
    if est_digits > 250000:
      raise ValueError(
          f"Output (~{est_digits:,} digits) exceeds 250,000-digit UI display"
          " limit"
      )

    res_d, res_f = [1], 0
    base_d, base_f = da, fa
    e_rem = exp_val
    while e_rem > 0:
      if e_rem & 1:
        res_d = karatsuba_mul_mag(res_d, base_d)
        res_f += base_f
      e_rem >>= 1
      if e_rem > 0:
        base_d = karatsuba_mul_mag(base_d, base_d)
        base_f *= 2

    out_sign = -1 if (sa < 0 and (exp_val % 2 == 1)) else 1
    pow_str = format_number(out_sign, res_d, res_f)
    if sb < 0:
      return calculate_neural("1", "/", pow_str, precision)
    return pow_str

  raise ValueError(f"Unknown op: {op}")


# =========================================================
# 3. DARK-MODE WEB CALCULATOR UI (#0a0a0a / #121212)
# =========================================================
HTML_PAGE = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Neural ALU Calculator — 4×4×4 Frozen Cellular Automaton</title>
<style>
  :root {{
    --bg: #0a0a0a;
    --panel: #121212;
    --panel-alt: #18181b;
    --border: #27272a;
    --text: #f4f4f5;
    --muted: #a1a1aa;
    --accent: #22d3ee;
    --accent-dim: rgba(34, 211, 238, 0.14);
    --op-bg: #1e293b;
    --eq-bg: #0891b2;
  }}
  * {{ box-sizing: border-box; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    display: flex; justify-content: center; align-items: flex-start;
    min-height: 100vh; padding: 24px 16px;
  }}
  .app {{
    width: 100%; max-width: 920px;
    display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px;
  }}
  @media (max-width: 780px) {{ .app {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px;
  }}
  .header {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 14px; border-bottom: 1px solid var(--border); padding-bottom: 10px;
  }}
  .title {{ font-size: 15px; font-weight: 600; letter-spacing: 0.2px; }}
  .badge {{
    font-family: monospace; font-size: 11px; color: var(--accent);
    background: var(--accent-dim); padding: 3px 8px; border-radius: 6px;
  }}
  .display {{
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px; margin-bottom: 12px;
  }}
  .expr-line {{
    font-family: monospace; font-size: 13px; color: var(--muted);
    min-height: 18px; word-break: break-all; margin-bottom: 6px;
  }}
  textarea#screen {{
    width: 100%; background: transparent; border: none; outline: none;
    color: var(--text); font-family: 'JetBrains Mono', monospace;
    font-size: 20px; font-weight: 600; resize: vertical; min-height: 68px;
  }}
  .meta-bar {{
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11px; color: var(--muted); margin-top: 6px; font-family: monospace;
  }}
  .controls {{
    display: flex; gap: 10px; align-items: center; margin-bottom: 12px;
    font-size: 12px; color: var(--muted);
  }}
  .controls input {{
    width: 72px; background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px;
    font-family: monospace;
  }}
  .keypad {{
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px;
  }}
  button {{
    background: var(--panel-alt); color: var(--text);
    border: 1px solid var(--border); border-radius: 9px;
    padding: 13px 6px; font-size: 15px; font-weight: 500;
    cursor: pointer; transition: 0.12s ease;
  }}
  button:hover {{ border-color: var(--accent); background: #202025; }}
  button.op {{ background: var(--op-bg); color: var(--accent); font-weight: 600; }}
  button.fn {{ font-size: 13px; color: #cbd5e1; }}
  button.eq {{ background: var(--eq-bg); color: #fff; font-weight: 700; border-color: var(--eq-bg); }}
  button.eq:hover {{ background: #06b6d4; }}
  .history-list {{
    max-height: 440px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px;
  }}
  .hist-item {{
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px; cursor: pointer;
  }}
  .hist-item:hover {{ border-color: var(--accent); }}
  .hist-q {{ font-family: monospace; font-size: 12px; color: var(--muted); word-break: break-all; }}
  .hist-a {{ font-family: monospace; font-size: 13px; color: var(--accent); word-break: break-all; margin-top: 4px; }}
  .hist-t {{ font-size: 10px; color: #71717a; margin-top: 4px; }}
</style>
</head>
<body>
<div class="app">
  <div class="card">
    <div class="header">
      <div class="title">4×4×4 Frozen Neural ALU</div>
      <div class="badge">3,008 params • SHA-256: {EXPECTED_SHA[:10]}…</div>
    </div>

    <div class="display">
      <div class="expr-line" id="exprLine">Ready (type or click any arbitrary-length number)</div>
      <textarea id="screen" placeholder="0" spellcheck="false"></textarea>
      <div class="meta-bar">
        <span id="digitCount">0 digits</span>
        <span id="latency">0.00 ms</span>
      </div>
    </div>

    <div class="controls">
      <label for="prec">Decimal Precision (/ &amp; √):</label>
      <input id="prec" type="number" value="60" min="1" max="1000" />
      <button class="fn" style="padding:5px 10px;margin-left:auto" onclick="copyOut()">Copy Result</button>
    </div>

    <div class="keypad">
      <button class="fn" onclick="unary('sqrt')">√x</button>
      <button class="fn" onclick="unary('sqr')">x²</button>
      <button class="fn" onclick="setOp('^')">xⁿ</button>
      <button class="fn" onclick="constant('const_pi')">π</button>
      <button class="fn" onclick="constant('const_e')">e</button>

      <button onclick="append('7')">7</button>
      <button onclick="append('8')">8</button>
      <button onclick="append('9')">9</button>
      <button class="fn" onclick="backspace()">⌫</button>
      <button class="fn" style="color:#f87171" onclick="clearAll()">AC</button>

      <button onclick="append('4')">4</button>
      <button onclick="append('5')">5</button>
      <button onclick="append('6')">6</button>
      <button class="op" onclick="setOp('*')">×</button>
      <button class="op" onclick="setOp('/')">÷</button>

      <button onclick="append('1')">1</button>
      <button onclick="append('2')">2</button>
      <button onclick="append('3')">3</button>
      <button class="op" onclick="setOp('+')">+</button>
      <button class="op" onclick="setOp('-')">−</button>

      <button onclick="toggleSign()">±</button>
      <button onclick="append('0')">0</button>
      <button onclick="append('.')">.</button>
      <button class="fn" onclick="unary('inv')">1/x</button>
      <button class="eq" onclick="compute()">=</button>
    </div>
  </div>

  <div class="card">
    <div class="header">
      <div class="title">Neural Execution Tape</div>
      <span style="font-size:11px;color:var(--muted)">Click item to load</span>
    </div>
    <div class="history-list" id="history"></div>
  </div>
</div>

<script>
let operandA = null;
let pendingOp = null;
let resetNext = false;
const screen = document.getElementById('screen');
const exprLine = document.getElementById('exprLine');

screen.addEventListener('input', updateCount);
screen.addEventListener('keydown', (e) => {{
  if (e.key === 'Enter' && !e.shiftKey) {{ e.preventDefault(); compute(); }}
}});

function updateCount() {{
  const digits = screen.value.replace(/[^0-9]/g, '').length;
  document.getElementById('digitCount').textContent = digits + ' digits';
}}

function append(ch) {{
  if (resetNext) {{ screen.value = ''; resetNext = false; }}
  if (ch === '.' && screen.value.includes('.')) return;
  screen.value += ch;
  updateCount();
}}

function backspace() {{
  screen.value = screen.value.slice(0, -1);
  updateCount();
}}

function clearAll() {{
  operandA = null; pendingOp = null; resetNext = false;
  screen.value = '';
  exprLine.textContent = 'Cleared';
  updateCount();
}}

function toggleSign() {{
  if (!screen.value) return;
  screen.value = screen.value.startsWith('-') ? screen.value.slice(1) : '-' + screen.value;
  updateCount();
}}

function setOp(op) {{
  const cur = screen.value.trim() || '0';
  operandA = cur;
  pendingOp = op;
  resetNext = true;
  exprLine.textContent = `${{cur}} ${{op}}`;
}}

async function callBackend(payload, label) {{
  const prec = parseInt(document.getElementById('prec').value || '60', 10);
  payload.precision = prec;
  const res = await fetch('/calc', {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(payload)
  }});
  const data = await res.json();
  if (data.error) {{
    exprLine.textContent = 'Error: ' + data.error;
    return;
  }}
  screen.value = data.result;
  resetNext = true;
  exprLine.textContent = label + ' =';
  document.getElementById('latency').textContent = data.ms.toFixed(2) + ' ms';
  updateCount();
  addHistory(label, data.result, data.ms);
}}

function compute() {{
  if (!pendingOp || operandA === null) return;
  const operandB = screen.value.trim() || '0';
  const label = `${{operandA}} ${{pendingOp}} ${{operandB}}`;
  callBackend({{ a: operandA, op: pendingOp, b: operandB }}, label);
  operandA = null; pendingOp = null;
}}

function unary(op) {{
  const a = screen.value.trim() || '0';
  callBackend({{ a: a, op: op }}, `${{op}}(${{a}})`);
}}

function constant(op) {{
  const prec = document.getElementById('prec').value || '60';
  callBackend({{ a: '0', op: op }}, `${{op === 'const_pi' ? 'π' : 'e'}} (${{prec}} digits)`);
}}

function addHistory(q, a, ms) {{
  const list = document.getElementById('history');
  const div = document.createElement('div');
  div.className = 'hist-item';
  div.innerHTML = `<div class="hist-q">${{q}}</div><div class="hist-a">${{a}}</div><div class="hist-t">${{ms.toFixed(2)}} ms • frozen 4×4×4 LUTs</div>`;
  div.onclick = () => {{ screen.value = a; resetNext = false; updateCount(); }};
  list.prepend(div);
}}

function copyOut() {{
  navigator.clipboard.writeText(screen.value);
  exprLine.textContent = 'Copied result to clipboard';
}}
</script>
</body>
</html>
"""


class CalcHandler(BaseHTTPRequestHandler):

  def log_message(self, format, *args):
    pass

  def do_GET(self):
    self.send_response(200)
    self.send_header("Content-Type", "text/html; charset=utf-8")
    self.end_headers()
    self.wfile.write(HTML_PAGE.encode("utf-8"))

  def do_POST(self):
    if self.path != "/calc":
      self.send_response(404)
      self.end_headers()
      return
    length = int(self.headers.get("Content-Length", "0"))
    body = json.loads(self.rfile.read(length).decode("utf-8"))
    t0 = time.perf_counter()
    try:
      result = calculate_neural(
          body.get("a", "0"),
          body.get("op", "+"),
          body.get("b", "0"),
          body.get("precision", 60),
      )
      dt_ms = (time.perf_counter() - t0) * 1000.0
      resp = {"result": result, "ms": dt_ms}
    except Exception as exc:
      resp = {"error": str(exc)}

    encoded = json.dumps(resp).encode("utf-8")
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(encoded)))
    self.end_headers()
    self.wfile.write(encoded)


if __name__ == "__main__":
  PORT = 8765
  server = HTTPServer(("127.0.0.1", PORT), CalcHandler)
  url = f"http://127.0.0.1:{PORT}"
  print(f"Neural ALU Calculator running at {url} (SHA-256: {EXPECTED_SHA})")
  threading.Timer(0.6, lambda: webbrowser.open(url)).start()
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    print("\nShutting down Neural ALU Calculator.")
    server.server_close()