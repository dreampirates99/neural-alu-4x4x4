# 4×4×4 Frozen Neural ALU (`Unified64DigitBody`)

**Scale-Invariant Arbitrary-Precision Arithmetic via a 3,008-Parameter Tensor Cellular Automaton**

[![SHA-256 Verified](https://img.shields.io/badge/Weights_SHA--256-3a0b79bf...d730b15-22d3ee)](#weight-integrity--verification)
[![Parameters](https://img.shields.io/badge/Parameters-3%2C008_(~24_KB)-0891b2)](#architecture)
[![Zero Dependencies](https://img.shields.io/badge/Compiled_Runtime-Pure_Python_3-10b981)](#quickstart-zero-pytorch-calculator)

`Unified64DigitBody` is a compact, frozen **4×4×4 Tensor Cellular Automaton (TCA)** trained on single-column base-10 arithmetic transitions and decoupled from external register length. Once frozen, its continuous `tanh`/`SiLU` tensor contractions extrapolate without retraining across **1,000,000 sequential digits** and compile ahead-of-time into **2,266 exact discrete transitions** (`neural_alu_compiled.py`) requiring zero PyTorch or GPU dependencies at runtime.

---

## Architecture

* **Core Cell (`NeuralCell4x4x4`):** $4 \times 4 \times 4$ tensor state updated via orthogonal axis contractions (`einsum` along X, Y, Z axes) and `SiLU` activations.
* **Organ 1 — `add_sub_organ` (1,328 params):** 5 stacked cellular steps operating on signed base-10 column digits `[-9..9]`, carry/borrow `[-1..1]`, and operation code `{-1 (sub), 0 (add)}`.
* **Organ 2 — `mul_organ` (1,680 params):** 7 stacked cellular steps computing single-digit base-10 partial products (`digit` and `carry` planes).
* **Total Model Size:** **3,008 frozen parameters** (`float64`, ~24 KB).

---

## Verified Benchmarks

| Benchmark | Precision / Scale | Execution Backend | Status | Runtime |
| :--- | :--- | :--- | :--- | :--- |
| **Addition & Subtraction** | **1,000,000 digits** (cascading carry/borrow) | PyTorch GPU (`float64`) | **EXACT PASS** (32/32 + cascades) | — |
| **Integer Multiplication** | **1,024 digits** (`512 × 512`) | PyTorch GPU (`float64`) | **EXACT PASS** (16/16) | — |
| **Square Root ($\sqrt{2}$)** | **1,001 digits** (Newton-Raphson) | PyTorch GPU (`float64`) | **EXACT PASS** (1,000 decimals) | `71.95s` |
| **Euler's Number ($e$)** | **200 decimal places** | Compiled CPU LUTs (Zero PyTorch) | **EXACT PASS** | `0.11s` |
| **Archimedes' Constant ($\pi$)** | **200 decimal places** (Machin's formula) | Compiled CPU LUTs (Zero PyTorch) | **EXACT PASS** | `0.27s` |
| **Arbitrary Division** | **200-digit $\div$ 100-digit** | Compiled CPU LUTs (Zero PyTorch) | **EXACT PASS** (100-digit quotient) | `0.01s` |

---

## Weight Integrity & Verification

All checkpoints and compiled lookup tables are cryptographically bound to the frozen checkpoint `weights/unified_64digit_body.pt`:

```text
SHA-256: 3a0b79bfb51d476db13fc4dc76eaba8252fdc4e334abb8367cd71c326d730b15
