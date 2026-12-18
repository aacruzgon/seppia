#!/usr/bin/env python3
"""Offline nsys SQLite & ncu CSV roofline analyzer for Seppia Qwen4-35B-A3B on RTX 3070.

Subcommands:
  nsys      Parse an nsys .sqlite export (strictly read-only) into per-token decode kernel
            timings, verify-width breakdowns, GPU-wide idle gaps, stream overlap, and CUDA API
            stats.
  roofline  Join measured roofline_bw.json + nsys JSON + ncu raw CSVs against exact S5 byte
            lower bounds and output ranked Markdown + JSON roofline tables.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import pathlib
import re
import sqlite3
import statistics
import sys
from collections import defaultdict
from typing import Any


# ---------------------------------------------------------------------------
# Safe output helper
# ---------------------------------------------------------------------------

def validate_outputs(
    output_paths: list[str], input_paths: list[str], overwrite: bool = False
) -> None:
    """Validate all output paths before writing any file to prevent partial writes."""
    in_resolved = {pathlib.Path(inp).resolve() for inp in input_paths if inp}
    seen_out: set[pathlib.Path] = set()
    for path in output_paths:
        if not path:
            continue
        p = pathlib.Path(path)
        out_res = p.resolve()
        if out_res in in_resolved:
            sys.exit(f"error: refusing to overwrite input file with output path: {path}")
        if out_res in seen_out:
            sys.exit(f"error: duplicate output path specified: {path}")
        seen_out.add(out_res)
        if not p.parent.is_dir():
            sys.exit(f"error: output directory does not exist: {p.parent}")
        if not overwrite and p.exists():
            sys.exit(
                f"error: output file already exists (pass --overwrite to replace): {path}"
            )


def safe_write_text(path: str, content: str, overwrite: bool = False) -> None:
    if not path:
        return
    mode = "w" if overwrite else "x"
    try:
        with open(path, mode, encoding="utf-8") as f:
            f.write(content)
    except FileExistsError:
        sys.exit(
            f"error: output file already exists (pass --overwrite to replace): {path}"
        )


# ---------------------------------------------------------------------------
# Canonical kernel naming & exact S5 (UD-Q4_K_XL-trunk5) byte lower bounds
# ---------------------------------------------------------------------------

def canonical_kernel(name: str) -> str:
    s = re.sub(r"^void\s+", "", (name or "").strip())
    s = s.replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
    depth = 0
    for i, ch in enumerate(s):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif ch == "(" and depth == 0:
            s = s[:i]
            break
    return s.strip()


def norm_join_name(canon: str) -> str:
    """Normalize demangler differences between nsys and ncu (casts, namespace depth, spaces)."""
    s = re.sub(r"\([^()]*\)", "", canon)
    s = re.sub(r"[A-Za-z_]\w*::", "", s)
    return re.sub(r"\s+", "", s)


def base_func_name(canon: str) -> str:
    return canon.partition("<")[0].rsplit("::", 1)[-1]


def short_kernel_label(canon: str) -> str:
    head, sep, tail = canon.partition("<")
    base = head.rsplit("::", 1)[-1]
    if not sep:
        return base
    tail = (
        tail.replace("seppia::weights::DenseFormat", "DF")
        .replace("seppia::weights::DenseLayout", "DL")
        .replace("seppia::weights::Storage", "ST")
        .replace("seppia::kernels::ExpertFormat", "EF")
        .replace("seppia::kernels::l2::Evict", "L2")
        .replace("seppia::kernels::attn::detail::GqaFmtTag", "GqaFmt")
        .replace("seppia::kernels::attn::detail::GqaKvKind", "Kv")
        .replace("seppia::kernels::attn::PackAppendKind", "PA")
        .replace("seppia::kernels::dense::GemvEpi", "Epi")
        .replace("seppia::kernels::moe::detail::WgemmMode", "WM")
        .replace("(int)", "")
        .replace("(bool)", "")
    )
    return base + sep + tail


def parse_template_args(canon: str) -> list[str]:
    """Extract top-level template arguments from a canonical kernel name."""
    start = canon.find("<")
    end = canon.rfind(">")
    if start < 0 or end <= start:
        return []
    inner = canon[start + 1 : end]
    args: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in inner:
        if ch == "<":
            depth += 1
            cur.append(ch)
        elif ch == ">":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return args


def _strip_cast(arg: str) -> str:
    return re.sub(r"^\([^)]+\)\s*", "", arg.strip())


# Exact S5 (UD-Q4_K_XL-trunk5) per-call analytical byte lower bounds.
# Returns: (logical_label, min_bytes_floor, repacked_bytes, rw_mode, floor_source, moe_per_expert_bytes)
#   rw_mode:      "read" | "rw" | "pcie" | "wait" | "lat"
#   floor_source: "gguf" | "runtime_fmt" | "moe_per_expert" | "dynamic_multi" | "ambiguous" |
#                 "latency_guess" | "host_pcie" | "none"
#   moe_per_expert_bytes: >0 for m=1 VRAM MoE kernels (scaled by --moe-hits-per-call in roofline)
def classify_and_byte_floor(
    canon: str, grid_x: int, grid_y: int, grid_z: int, block_x: int
) -> tuple[str, int, int, str, str, int]:
    targs = parse_template_args(canon)

    # Dense trunk Q5_K (DenseFormat=8): GGUF Q5_K = 176/256 B/wt; S8tcTileQ5_K = 384/512 B/wt (+9.09%)
    # Template: s8tc_gemv_16r_sk_kernel<Fmt, BT, Warps, OutF32, Evict, IsM1>
    if "s8tc_gemv_16r_sk_kernel<(seppia::weights::DenseFormat)8" in canon:
        if grid_y == 768:  # GDN qkv_z: 12288 x 2048 (30 layers)
            return ("trunk: gdn.qkv_z (12288x2048 Q5_K)", 17_301_504, 18_874_368, "read", "gguf", 0)
        if grid_y == 576:  # QSA qkv: 9216 x 2048 (10 layers)
            return ("trunk: qsa.qkv (9216x2048 Q5_K)", 12_976_128, 14_155_776, "read", "gguf", 0)
        if grid_y == 128:
            # Disambiguate attn.out (2048x4096) vs shared_down (2048x512) ONLY when BT==1 and IsM1==true
            bt_is_1 = len(targs) >= 2 and _strip_cast(targs[1]) == "1"
            is_m1 = len(targs) >= 6 and _strip_cast(targs[5]) in ("1", "true")
            if bt_is_1 and is_m1:
                if block_x == 256:  # gdn.out (30) + qsa.o (10): 2048 x 4096
                    return ("trunk: attn.out (2048x4096 Q5_K)", 5_767_168, 6_291_456, "read", "gguf", 0)
                if block_x == 128:  # shared_down (40): 2048 x 512
                    return ("shared_exp: down (2048x512 Q5_K)", 720_896, 786_432, "read", "gguf", 0)
            return (
                f"trunk/shared: s8tc_q5k (gy=128, bx={block_x}, ambiguous BT>1)",
                0,
                0,
                "read",
                "ambiguous",
                0,
            )
        return (f"trunk: s8tc_q5k (gy={grid_y}, bx={block_x})", 0, 0, "read", "none", 0)

    # Shared expert gate+up+SwiGLU+q8 (40 layers): 2 x 512 x 2048 Q5_K
    if "s8tc_swiglu_q8_kernel<(seppia::weights::DenseFormat)8" in canon:
        return ("shared_exp: gate+up+SwiGLU (2x512x2048 Q5_K)", 1_441_792, 1_572_864, "read", "gguf", 0)

    # Hyper-connection down+inject + SiLU + q8 (80 layer sites 260x8192, 1 output site 256x8192, Q8_0)
    if "s8tc_silu_q8_fused_kernel<(seppia::weights::DenseFormat)6" in canon:
        if grid_x == 16:  # output site: 256 x 8192 Q8_0
            return ("hc: out down+SiLU (256x8192 Q8_0)", 2_228_224, 2_228_224, "read", "gguf", 0)
        return ("hc: down_inject+SiLU (260x8192 Q8_0)", 2_263_040, 2_263_040, "read", "gguf", 0)

    # Hyper-connection up + gated mix (81 sites: 8192 x 256 Q8_0)
    if "s8tc_gated_mix" in canon:
        return ("hc: up+gated_mix (8192x256 Q8_0)", 2_228_224, 2_228_224, "read", "gguf", 0)

    # GDN ssm_beta_alpha (30 layers: 64 x 2048 Q8_0 = 139,264 B)
    if "s8tc_gemv_16r_splitk_fused_kernel<(seppia::weights::DenseFormat)6" in canon:
        return ("gdn: beta_alpha (64x2048 Q8_0)", 139_264, 139_264, "read", "gguf", 0)

    # MoE VRAM routed experts (m = 1): per-expert bytes scaled by --moe-hits-per-call in roofline
    # Layers 0-23: Q4_K repacked MoeS8tcTileQ4_K (exact 4.5 bpw = 1,179,648 B/expert for gate+up)
    if "moe_up_s8tc_m1_kernel" in canon:
        return ("moe_vram: up Q4_K m1 (L0-23)", 0, 0, "read", "moe_per_expert", 1_179_648)
    # Layers 24-39: Q5_K raw GGUF (5.5 bpw = 1,441,792 B/expert for gate+up)
    if "moe_up_q8_m1_fast_kernel" in canon:
        return ("moe_vram: up Q5_K m1 (L24-39)", 0, 0, "read", "moe_per_expert", 1_441_792)
    # Down m = 1: ExpertFormat 10 = Q5_K (720,896 B/expert); ExpertFormat 11 = Q6_K (860,160 B/expert)
    if ("moe_down_kquant_m1_direct_kernel" in canon or "moe_down_s8tc_m1_kernel" in canon or "moe_down_q8_m1_fast_kernel" in canon):
        if "ExpertFormat)10" in canon:
            return ("moe_vram: down Q5_K m1 (L0-15)", 0, 0, "read", "moe_per_expert", 720_896)
        if "ExpertFormat)11" in canon:
            return ("moe_vram: down Q6_K m1 (L16-39)", 0, 0, "read", "moe_per_expert", 860_160)
        return ("moe_vram: down m1", 0, 0, "read", "none", 0)

    # MoE VRAM routed experts (m > 1 multi-token verify): dynamic expert union per step
    if "moe_up_s8tc_persistent_kernel" in canon or "moe_up_q8_multi_fast_kernel" in canon:
        return (f"moe_vram: up multi ({short_kernel_label(canon).split('<')[0]})", 0, 0, "read", "dynamic_multi", 0)
    if (
        "moe_down_s8tc_persistent_kernel" in canon
        or "moe_down_q8_multi" in canon
        or "moe_down_kquant_s8_sb_db_kernel" in canon
    ):
        return (f"moe_vram: down multi ({short_kernel_label(canon).split('<')[0]})", 0, 0, "read", "dynamic_multi", 0)

    # GDN recurrent step + conv + gated norm + q8 (30 layers):
    # State = 32x128x128 fp32 R+W (4,194,304 B) + conv state 3x8192 fp32 R+W (196,608 B)
    # + conv1d weights 4x8192 fp32 read (131,072 B) = 4,521,984 B
    if "recurrent_step_" in canon:
        return ("gdn: recurrent+conv+norm (fp32 state R+W)", 4_521_984, 4_521_984, "rw", "runtime_fmt", 0)

    # Router GEMV + softmax + top-8 (40 layers): 256 x 2048 BF16 runtime (+ 4 KB shared gate)
    # Note: GGUF stores ffn_gate_inp as F32; Seppia loads it as BF16 at runtime.
    if "router_softmax_256_fused_kernel" in canon:
        return ("moe: router+top8 (256x2048 BF16)", 1_052_672, 1_052_672, "read", "runtime_fmt", 0)

    # LM Head (Pruned Unembed, 248320 x 2048):
    # Pass 1 reads 2 bitplanes (127,139,840 B) + meta01 (1,986,560 B) = 129,126,400 B
    if "pass1_plane01" in canon:
        return ("lm_head: pruned pass1 (2-bit 248kx2048)", 129_126_400, 129_126_400, "read", "runtime_fmt", 0)
    if "refine_plane2" in canon:
        return ("lm_head: pruned refine plane2", 0, 0, "read", "none", 0)
    if "refine_plane3" in canon:
        return ("lm_head: pruned refine plane3", 0, 0, "read", "none", 0)
    if "seed_exact_kernel" in canon:
        return ("lm_head: pruned seed_exact", 0, 0, "lat", "latency_guess", 0)
    if "verify_finalize_kernel" in canon:
        return ("lm_head: pruned verify_finalize", 0, 0, "lat", "latency_guess", 0)
    if "filter_kernel" in canon:
        return ("lm_head: pruned filter", 0, 0, "lat", "latency_guess", 0)
    if "prep_query_kernel" in canon:
        return ("lm_head: pruned prep_query", 0, 0, "lat", "latency_guess", 0)

    # Full-attention GQA + QSA + Seal2 (10 layers, dynamic KV length)
    if "gqa_decode_tc_coop" in canon:
        return ("attn: gqa_decode_tc_coop (seal2)", 0, 0, "read", "none", 0)
    if "gqa_reduce_splits" in canon:
        return ("attn: gqa_reduce_splits", 0, 0, "lat", "latency_guess", 0)
    if "gqa_pack_and_index_append" in canon:
        return ("attn: gqa_pack_and_index_append", 0, 0, "lat", "latency_guess", 0)
    if "qsa_qkv_prep_bf16" in canon:
        return ("attn: qsa_qkv_prep_bf16", 0, 0, "lat", "latency_guess", 0)
    if "gqa_seal_step" in canon:
        return ("attn: gqa_seal_step", 0, 0, "lat", "latency_guess", 0)
    if "qsa_index" in canon:
        return ("attn: qsa_index_select", 0, 0, "read", "none", 0)

    # Norms / residual / HC post-combine (small latency-bound kernels)
    if "hc_post_combine_vec8_kernel" in canon:
        return ("hc: post_combine+norm+q8", 0, 0, "lat", "latency_guess", 0)
    if "grouped_rms_norm_bf16_vec8" in canon:
        return ("norm: grouped_rms_norm_bf16", 0, 0, "lat", "latency_guess", 0)
    if "quantize_x_q8_1_flat" in canon:
        return ("norm: quantize_x_q8_1_flat", 0, 0, "lat", "latency_guess", 0)
    if "broadcast_hc_init" in canon:
        return ("hc: broadcast_hc_init", 0, 0, "lat", "latency_guess", 0)

    # PLE layer 1 & QSA indexer (runtime INT8 quantized by Seppia from GGUF BF16)
    if "gemv_vec_kernel<(seppia::weights::DenseFormat)2" in canon:
        if grid_x == 1024:  # ple_key: 8192 x 2048 INT8
            return ("ple: key GEMV (8192x2048 INT8)", 16_777_216, 16_777_216, "read", "runtime_fmt", 0)
        if grid_x == 256:  # ple_value: 2048 x 2048 INT8
            return ("ple: value GEMV (2048x2048 INT8)", 4_194_304, 4_194_304, "read", "runtime_fmt", 0)
        return (f"ple: gemv_vec INT8 (gx={grid_x})", 0, 0, "read", "none", 0)
    if "gemv_row_wide_kernel<(seppia::weights::DenseFormat)2" in canon:
        if grid_x == 128:  # idx_k: 128 x 2048 INT8
            return ("attn: idx_k GEMV (128x2048 INT8)", 262_144, 262_144, "read", "runtime_fmt", 0)
        if grid_x == 512:  # idx_q: 512 x 2048 INT8
            return ("attn: idx_q GEMV (512x2048 INT8)", 1_048_576, 1_048_576, "read", "runtime_fmt", 0)
        return (f"attn: gemv_row_wide INT8 (gx={grid_x})", 0, 0, "read", "none", 0)
    if "ple_uva_gather" in canon:
        return ("ple: uva_gather_dequant (PCIe)", 0, 0, "pcie", "host_pcie", 0)
    if "ple_dilated_conv" in canon or "ple_gate_value" in canon:
        return (f"ple: {short_kernel_label(canon)}", 0, 0, "lat", "latency_guess", 0)

    # Host / PCIe expert miss path (tracked in its own table)
    if "fill_kernel" in canon:
        return ("moe_miss: fill_kernel (PCIe SM copy)", 0, 0, "pcie", "host_pcie", 0)
    if "collect_kernel" in canon:
        return ("moe_miss: collect_kernel (CPU wait)", 0, 0, "wait", "host_pcie", 0)
    if "publish_kernel" in canon:
        return ("moe_miss: publish_kernel (classify+doorbell)", 0, 0, "lat", "latency_guess", 0)

    # DFlash2 drafter kernels
    if "dflash2::" in canon:
        return (f"dflash2: {short_kernel_label(canon)}", 0, 0, "read", "none", 0)

    return (short_kernel_label(canon), 0, 0, "lat", "latency_guess", 0)


# ---------------------------------------------------------------------------
# Subcommand 1: nsys SQLite analyzer
# ---------------------------------------------------------------------------

def infer_step_width(step_kernels: list[tuple[str, int, int, int, int]]) -> int:
    """Infer decode/verify token count m for a single step bounded by broadcast_hc_init_kernel."""
    for canon, _gx, gy, _gz, _bx in step_kernels:
        m_rt = re.search(r"router_softmax_256_fused_kernel<\(int\)(\d+),", canon)
        if m_rt:
            return int(m_rt.group(1))
        if "moe_up_" in canon and gy >= 8 and (gy % 8) == 0:
            cand = gy // 8
            if 1 <= cand <= 128:
                return cand
    return 1


def analyze_nsys(args: argparse.Namespace) -> None:
    if not os.path.isfile(args.sqlite):
        sys.exit(f"error: nsys sqlite file not found: {args.sqlite}")

    uri = pathlib.Path(args.sqlite).resolve().as_uri() + "?mode=ro&immutable=1"
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as con:
        con.row_factory = sqlite3.Row

        tables = {
            row["name"]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        required = {"StringIds", "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_RUNTIME"}
        missing = sorted(required - tables)
        if missing:
            sys.exit(f"error: sqlite missing required nsys table(s): {', '.join(missing)}")

        kern_cols = {
            row["name"] for row in con.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")
        }
        has_graph_id = "graphId" in kern_cols

        strings = {row["id"]: row["value"] for row in con.execute("SELECT id, value FROM StringIds")}

        gpu_info: dict[str, Any] = {}
        if "TARGET_INFO_GPU" in tables:
            gpu_row = con.execute("SELECT * FROM TARGET_INFO_GPU LIMIT 1").fetchone()
            if gpu_row:
                gpu_info = dict(gpu_row)

        sess_epoch_ns: int | None = None
        if "TARGET_INFO_SESSION_START_TIME" in tables:
            sess_row = con.execute(
                "SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME LIMIT 1"
            ).fetchone()
            if sess_row and sess_row["utcEpochNs"] is not None:
                sess_epoch_ns = int(sess_row["utcEpochNs"])

        req_windows: list[dict[str, Any]] = []
        if args.requests:
            if sess_epoch_ns is None:
                sys.exit(
                    "error: --requests provided but TARGET_INFO_SESSION_START_TIME is missing in sqlite"
                )
            with open(args.requests, "r", encoding="utf-8") as rf:
                req_data = json.load(rf)
            for r in req_data.get("requests", []):
                req_windows.append({
                    "name": r["name"],
                    "start_ns": int(r["start_epoch_s"] * 1e9) - sess_epoch_ns,
                    "end_ns": int(r["end_epoch_s"] * 1e9) - sess_epoch_ns,
                    "usage": r.get("usage", {}),
                    "elapsed_s": r.get("elapsed_s", 0.0),
                })

        graph_sel = "graphId" if has_graph_id else "0 AS graphId"
        q = f"""
            SELECT start, end, streamId, demangledName, gridX, gridY, gridZ,
                   blockX, blockY, blockZ, registersPerThread,
                   staticSharedMemory, dynamicSharedMemory, {graph_sel}
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            ORDER BY start ASC
        """
        all_kerns = []
        for row in con.execute(q):
            raw_name = strings.get(row["demangledName"], str(row["demangledName"]))
            canon = canonical_kernel(raw_name)
            all_kerns.append((
                int(row["start"]),
                int(row["end"]),
                int(row["streamId"]),
                canon,
                int(row["gridX"]),
                int(row["gridY"]),
                int(row["gridZ"]),
                int(row["blockX"]),
                int(row["blockY"]),
                int(row["blockZ"]),
                int(row["registersPerThread"]),
                int(row["staticSharedMemory"]),
                int(row["dynamicSharedMemory"]),
                int(row["graphId"]) if row["graphId"] is not None else 0,
            ))

        api_summary: dict[str, dict[str, Any]] = {}
        for row in con.execute(
            "SELECT nameId, COUNT(*) AS cnt, SUM(end - start) AS tot_ns "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY nameId ORDER BY tot_ns DESC LIMIT 20"
        ):
            nm = strings.get(row["nameId"], str(row["nameId"]))
            api_summary[nm] = {"calls": int(row["cnt"]), "total_ms": int(row["tot_ns"]) / 1e6}

    # Segment into forward passes anchored at broadcast_hc_init_kernel
    step_starts = [i for i, k in enumerate(all_kerns) if "broadcast_hc_init_kernel" in k[3]]
    if not step_starts:
        sys.exit("error: no broadcast_hc_init_kernel events found in sqlite (0 steps detected)")

    steps: list[dict[str, Any]] = []
    for si, idx in enumerate(step_starts):
        end_idx = step_starts[si + 1] if si + 1 < len(step_starts) else len(all_kerns)
        slice_k = all_kerns[idx:end_idx]
        t0 = slice_k[0][0]
        # Track running max end across all streams so concurrent long kernels never trigger false trim
        trimmed = [slice_k[0]]
        run_end = slice_k[0][1]
        for k in slice_k[1:]:
            if k[0] - run_end > 5_000_000:
                break
            trimmed.append(k)
            if k[1] > run_end:
                run_end = k[1]
        t1 = run_end
        is_prefill = any(
            (
                "prefill_chunk" in k[3]
                or "gqa_prefill" in k[3]
                or "wgemm_" in k[3]
                or "stage_fill" in k[3]
            )
            for k in trimmed
        )
        graphed = sum(1 for k in trimmed if k[13] > 0) > (len(trimmed) // 2)
        m_width = infer_step_width([(k[3], k[4], k[5], k[6], k[7]) for k in trimmed])
        req_name = "unmapped" if req_windows else "all"
        for rw in req_windows:
            if rw["start_ns"] <= t0 <= rw["end_ns"]:
                req_name = rw["name"]
                break
        steps.append({
            "step_idx": si,
            "req_name": req_name,
            "is_prefill": is_prefill,
            "graphed": graphed,
            "width_m": m_width,
            "start_ns": t0,
            "end_ns": t1,
            "span_ns": t1 - t0,
            "kernels": trimmed,
        })

    if req_windows:
        mapped = sum(1 for s in steps if s["req_name"] != "unmapped")
        if mapped == 0:
            sys.exit(
                "error: --requests was given but 0 steps mapped to any request window "
                "(check session start epoch vs requests.json timestamps)"
            )

    # Select steady-state decode steps: exclude prefill; if requests.json given, exclude warmup_*
    # and unmapped steps; otherwise skip first min(64, n // 5) decode steps.
    decode_steps = [s for s in steps if not s["is_prefill"]]
    if not decode_steps:
        sys.exit("error: 0 decode steps detected in sqlite (only prefill steps found)")
    if req_windows:
        steady_steps = [
            s
            for s in decode_steps
            if s["req_name"] != "unmapped" and not s["req_name"].startswith("warmup")
        ]
    else:
        skip = min(64, max(0, len(decode_steps) // 5))
        steady_steps = decode_steps[skip:]

    if not steady_steps:
        sys.exit(
            "error: 0 steady decode steps remain after excluding warmup/unmapped steps"
        )

    def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not intervals:
            return []
        iv = sorted(intervals)
        merged: list[tuple[int, int]] = []
        cur_s, cur_e = iv[0]
        for s, e in iv[1:]:
            if s <= cur_e:
                if e > cur_e:
                    cur_e = e
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))
        return merged

    def summarize_steps(sel_steps: list[dict[str, Any]]) -> dict[str, Any]:
        n_steps = len(sel_steps)
        sum_width = sum(s["width_m"] for s in sel_steps)
        span_list = [s["span_ns"] for s in sel_steps]

        kern_agg: dict[tuple[str, int, int, int, int, int, int], dict[str, Any]] = {}
        stream_ns: dict[int, int] = defaultdict(int)
        total_union_busy_ns = 0
        total_sum_kern_ns = 0
        gpu_idle_gaps_ns: list[int] = []
        gaps_gt_50us = 0
        gaps_gt_50us_ns = 0

        for s in sel_steps:
            iv_all = []
            for k in s["kernels"]:
                st, en, sid, canon, gx, gy, gz, bx, by, bz, regs, ssmem, dsmem, _gid = k
                dur = en - st
                iv_all.append((st, en))
                stream_ns[sid] += dur
                total_sum_kern_ns += dur

                key = (canon, gx, gy, gz, bx, by, bz)
                rec = kern_agg.get(key)
                if rec is None:
                    label, min_b, rep_b, rw_mode, floor_src, moe_per_exp = (
                        classify_and_byte_floor(canon, gx, gy, gz, bx)
                    )
                    rec = {
                        "canon": canon,
                        "label": label,
                        "grid": [gx, gy, gz],
                        "block": [bx, by, bz],
                        "block_threads": bx * by * bz,
                        "regs": regs,
                        "static_smem": ssmem,
                        "dynamic_smem": dsmem,
                        "min_bytes_floor": min_b,
                        "repacked_bytes": rep_b,
                        "rw_mode": rw_mode,
                        "floor_source": floor_src,
                        "moe_per_expert_bytes": moe_per_exp,
                        "durs": [],
                        "total_ns": 0,
                        "calls": 0,
                    }
                    kern_agg[key] = rec
                rec["durs"].append(dur)
                rec["total_ns"] += dur
                rec["calls"] += 1

            merged = merge_intervals(iv_all)
            total_union_busy_ns += sum(e - st for st, e in merged)
            for a, b in zip(merged, merged[1:]):
                gap = b[0] - a[1]
                if gap > 0:
                    gpu_idle_gaps_ns.append(gap)
                    if gap > 50_000:
                        gaps_gt_50us += 1
                        gaps_gt_50us_ns += gap

        total_span_ns = sum(span_list)
        kern_rows = []
        for rec in kern_agg.values():
            durs = sorted(rec["durs"])
            cnt = len(durs)
            p90 = durs[min(cnt - 1, int(0.9 * cnt))]
            kern_rows.append({
                "canon": rec["canon"],
                "label": rec["label"],
                "grid": rec["grid"],
                "block": rec["block"],
                "block_threads": rec["block_threads"],
                "regs": rec["regs"],
                "static_smem": rec["static_smem"],
                "dynamic_smem": rec["dynamic_smem"],
                "min_bytes_floor": rec["min_bytes_floor"],
                "repacked_bytes": rec["repacked_bytes"],
                "rw_mode": rec["rw_mode"],
                "floor_source": rec["floor_source"],
                "moe_per_expert_bytes": rec["moe_per_expert_bytes"],
                "calls": cnt,
                "calls_per_step": cnt / n_steps,
                "total_ns": rec["total_ns"],
                "us_per_step": rec["total_ns"] / n_steps / 1e3,
                "avg_us": (rec["total_ns"] / cnt) / 1e3,
                "med_us": statistics.median(durs) / 1e3,
                "p90_us": p90 / 1e3,
                "pct_sum_kern": 100.0 * rec["total_ns"] / max(1, total_sum_kern_ns),
                "pct_step_span": 100.0 * rec["total_ns"] / max(1, total_span_ns),
            })
        kern_rows.sort(key=lambda r: -r["total_ns"])

        return {
            "steps": n_steps,
            "graphed_steps": sum(1 for s in sel_steps if s["graphed"]),
            "sum_width_m": sum_width,
            "avg_width_m": sum_width / n_steps,
            "med_step_ms": statistics.median(span_list) / 1e6,
            "avg_step_ms": (total_span_ns / n_steps) / 1e6,
            "p90_step_ms": sorted(span_list)[min(n_steps - 1, int(0.9 * n_steps))] / 1e6,
            "gpu_busy_ms_per_step": (total_union_busy_ns / n_steps) / 1e6,
            "gpu_busy_pct_of_span": 100.0 * total_union_busy_ns / max(1, total_span_ns),
            "stream_overlap_ratio": total_sum_kern_ns / max(1, total_union_busy_ns),
            "streams_ms_per_step": {
                str(k): v / n_steps / 1e6 for k, v in sorted(stream_ns.items())
            },
            "gpu_idle_gaps_count_per_step": len(gpu_idle_gaps_ns) / n_steps,
            "gpu_idle_gaps_us_per_step": sum(gpu_idle_gaps_ns) / n_steps / 1e3,
            "gpu_idle_gap_med_us": (statistics.median(gpu_idle_gaps_ns) / 1e3)
            if gpu_idle_gaps_ns
            else 0.0,
            "gpu_idle_gaps_gt_50us_count": gaps_gt_50us,
            "gpu_idle_gaps_gt_50us_us_per_step": gaps_gt_50us_ns / n_steps / 1e3,
            "kernels": kern_rows,
        }

    by_width: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_req: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in steady_steps:
        by_width[s["width_m"]].append(s)
        by_req[s["req_name"]].append(s)

    result = {
        "sqlite": args.sqlite,
        "gpu": {
            "name": gpu_info.get("name"),
            "smCount": gpu_info.get("smCount"),
            "l2CacheSize": gpu_info.get("l2CacheSize"),
            "clockRate": gpu_info.get("clockRate"),
            "memoryBandwidth": gpu_info.get("memoryBandwidth"),
            "asyncEngines": gpu_info.get("asyncEngines"),
        },
        "total_steps_detected": len(steps),
        "prefill_steps": sum(1 for s in steps if s["is_prefill"]),
        "decode_steps": len(decode_steps),
        "steady_steps": len(steady_steps),
        "requests": req_windows,
        "cuda_api": api_summary,
        "overall_steady": summarize_steps(steady_steps),
        "by_width": {str(w): summarize_steps(sl) for w, sl in sorted(by_width.items())},
        "by_request": {rn: summarize_steps(sl) for rn, sl in sorted(by_req.items())},
    }

    ov = result["overall_steady"]
    lines = [
        f"# nsys Decode Timeline Summary (`{args.sqlite}`)",
        "",
        f"- Steady decode steps: **{ov['steps']}** (graphed: {ov['graphed_steps']}/{ov['steps']}), "
        f"avg width `m = {ov['avg_width_m']:.2f}`",
        f"- Step span: median **{ov['med_step_ms']:.3f} ms**, mean **{ov['avg_step_ms']:.3f} ms**, "
        f"p90 **{ov['p90_step_ms']:.3f} ms**",
        f"- GPU busy: **{ov['gpu_busy_pct_of_span']:.1f}%** ({ov['gpu_busy_ms_per_step']:.3f} ms/step); "
        f"stream overlap ratio: **{ov['stream_overlap_ratio']:.2f}x**",
        f"- GPU-wide idle gaps (all streams): **{ov['gpu_idle_gaps_count_per_step']:.0f}/step**, "
        f"total **{ov['gpu_idle_gaps_us_per_step']:.1f} us/step** (med {ov['gpu_idle_gap_med_us']:.2f} us), "
        f"gaps >50 us: {ov['gpu_idle_gaps_gt_50us_count']} ({ov['gpu_idle_gaps_gt_50us_us_per_step']:.1f} us/step)",
        "",
        "## Width distribution",
        "| Width m | Steps | Med step (ms) | Avg step (ms) | GPU busy % | Overlap | GPU idle gaps (us/step) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for w, ws in sorted(result["by_width"].items(), key=lambda kv: int(kv[0])):
        lines.append(
            f"| {w} | {ws['steps']} | {ws['med_step_ms']:.3f} | {ws['avg_step_ms']:.3f} | "
            f"{ws['gpu_busy_pct_of_span']:.1f}% | {ws['stream_overlap_ratio']:.2f}x | "
            f"{ws['gpu_idle_gaps_us_per_step']:.1f} |"
        )

    lines += [
        "",
        "## Top 30 Steady-Decode Kernels (by time/step)",
        "| Kernel / Role | Grid | Blk | Regs | Calls/step | Avg (us) | Med (us) | us/step | % Span |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ov["kernels"][:30]:
        g_str = "x".join(str(x) for x in k["grid"])
        b_str = "x".join(str(x) for x in k["block"])
        lines.append(
            f"| {k['label']} | {g_str} | {b_str} | {k['regs']} | {k['calls_per_step']:.2f} | "
            f"{k['avg_us']:.2f} | {k['med_us']:.2f} | {k['us_per_step']:.1f} | {k['pct_step_span']:.1f}% |"
        )

    md_text = "\n".join(lines) + "\n"
    inputs = [args.sqlite, args.requests]
    outputs = [args.out_json, args.out_md]
    validate_outputs(outputs, inputs, args.overwrite)
    if args.out_json:
        safe_write_text(args.out_json, json.dumps(result, indent=2) + "\n", args.overwrite)
    if args.out_md:
        safe_write_text(args.out_md, md_text, args.overwrite)
    print(md_text)


# ---------------------------------------------------------------------------
# Subcommand 2: Roofline joiner (roofline_bw.json + nsys JSON + ncu raw CSV)
# ---------------------------------------------------------------------------

STALL_METRICS = [
    ("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct", "long_sb"),
    ("smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct", "short_sb"),
    ("smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct", "mio"),
    ("smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct", "lg"),
    ("smsp__warp_issue_stalled_tex_throttle_per_warp_active.pct", "tex"),
    ("smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct", "math_pipe"),
    ("smsp__warp_issue_stalled_barrier_per_warp_active.pct", "barrier"),
    ("smsp__warp_issue_stalled_wait_per_warp_active.pct", "wait"),
    ("smsp__warp_issue_stalled_not_selected_per_warp_active.pct", "not_sel"),
    ("smsp__warp_issue_stalled_drain_per_warp_active.pct", "drain"),
    ("smsp__warp_issue_stalled_membar_per_warp_active.pct", "membar"),
    ("smsp__warp_issue_stalled_no_instruction_per_warp_active.pct", "no_inst"),
    ("smsp__warp_issue_stalled_sleeping_per_warp_active.pct", "sleep"),
]


def parse_opt_float(s: str) -> float | None:
    s = (s or "").strip().replace(",", "")
    if not s or s.lower() in ("n/a", "nan", "inf", "-inf", "none"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_dim3(s: str) -> tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", s or "")]
    if len(nums) >= 3:
        return (nums[0], nums[1], nums[2])
    if len(nums) == 2:
        return (nums[0], nums[1], 1)
    if len(nums) == 1:
        return (nums[0], 1, 1)
    return (0, 0, 0)


def unit_to_bytes_scale(unit: str, metric: str, path: str) -> float:
    u = (unit or "").strip().lower()
    table = {
        "": 1.0,
        "byte": 1.0,
        "bytes": 1.0,
        "b": 1.0,
        "kbyte": 1e3,
        "kb": 1e3,
        "kilobyte": 1e3,
        "mbyte": 1e6,
        "mb": 1e6,
        "megabyte": 1e6,
        "gbyte": 1e9,
        "gb": 1e9,
        "gigabyte": 1e9,
        "tbyte": 1e12,
        "tb": 1e12,
        "terabyte": 1e12,
        "kib": 1024.0,
        "mib": float(1024**2),
        "gib": float(1024**3),
    }
    if u not in table:
        sys.exit(f"error: unknown ncu byte unit '{unit}' for {metric} in {path}")
    return table[u]


def load_ncu_raw_csv(
    paths: list[str],
) -> dict[tuple[str, int, int, int, int, int, int], dict[str, Any]]:
    """Load `ncu --csv --page raw` files keyed by (canon, gx, gy, gz, bx, by, bz)."""
    agg: dict[tuple[str, int, int, int, int, int, int], list[dict[str, float | None]]] = defaultdict(
        list
    )
    for path in paths:
        if not path:
            continue
        if not os.path.isfile(path):
            sys.exit(f"error: ncu CSV file not found: {path}")
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            raw_lines = fh.read().splitlines()
        hidx = next(
            (i for i, ln in enumerate(raw_lines) if '"Kernel Name"' in ln or "Kernel Name," in ln),
            None,
        )
        if hidx is None:
            sys.stderr.write(f"warning: no 'Kernel Name' header found in ncu CSV: {path}\n")
            continue
        rows = list(csv.reader(raw_lines[hidx:]))
        if len(rows) < 2:
            sys.stderr.write(f"warning: 0 data rows in ncu CSV: {path}\n")
            continue
        header = rows[0]
        col = {name: i for i, name in enumerate(header)}
        kcol = col["Kernel Name"]
        units = (
            rows[1]
            if len(rows) > 1 and (kcol >= len(rows[1]) or not rows[1][kcol].strip())
            else []
        )
        start = 2 if units else 1

        def get_u(metric: str) -> str:
            idx = col.get(metric)
            return units[idx] if (idx is not None and idx < len(units)) else ""

        rd_scale = (
            unit_to_bytes_scale(get_u("dram__bytes_read.sum"), "dram__bytes_read.sum", path)
            if "dram__bytes_read.sum" in col
            else 1.0
        )
        wr_scale = (
            unit_to_bytes_scale(get_u("dram__bytes_write.sum"), "dram__bytes_write.sum", path)
            if "dram__bytes_write.sum" in col
            else 1.0
        )
        tot_scale = (
            unit_to_bytes_scale(get_u("dram__bytes.sum"), "dram__bytes.sum", path)
            if "dram__bytes.sum" in col
            else 1.0
        )

        parsed_rows = 0
        for r in rows[start:]:
            if len(r) <= col["Kernel Name"]:
                continue
            kname = r[col["Kernel Name"]].strip()
            if not kname:
                continue
            parsed_rows += 1
            canon = canonical_kernel(kname)
            gx, gy, gz = parse_dim3(r[col["Grid Size"]] if "Grid Size" in col else "")
            bx, by, bz = parse_dim3(r[col["Block Size"]] if "Block Size" in col else "")

            def val(m: str) -> float | None:
                idx = col.get(m)
                if idx is None or idx >= len(r):
                    return None
                return parse_opt_float(r[idx])

            def scaled(m: str, scale: float) -> float | None:
                v = val(m)
                return (v * scale) if v is not None else None

            sysmem_sec = val("lts__t_sectors_aperture_sysmem.sum")
            rec: dict[str, float | None] = {
                "dram_read_bytes": scaled("dram__bytes_read.sum", rd_scale),
                "dram_write_bytes": scaled("dram__bytes_write.sum", wr_scale),
                "dram_bytes": scaled("dram__bytes.sum", tot_scale),
                "sysmem_bytes": (sysmem_sec * 32.0) if sysmem_sec is not None else None,
                "dram_pct": val("dram__throughput.avg.pct_of_peak_sustained_elapsed"),
                "l2_hit_pct": val("lts__t_sector_hit_rate.pct"),
                "l2_pct": val("lts__throughput.avg.pct_of_peak_sustained_elapsed"),
                "l1_hit_pct": val("l1tex__t_sector_hit_rate.pct"),
                "l1_sectors_per_req": val(
                    "l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio"
                ),
                "sm_pct": val("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                "occ_pct": val("sm__warps_active.avg.pct_of_peak_sustained_active"),
                "tc_pct": val("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"),
                "fma_pct": val("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"),
                "issue_pct": val("smsp__issue_active.avg.pct_of_peak_sustained_active"),
                "regs": val("launch__registers_per_thread"),
                "smem_static": val("launch__shared_mem_per_block_static"),
                "smem_dynamic": val("launch__shared_mem_per_block_dynamic"),
                "waves_per_sm": val("launch__waves_per_multiprocessor"),
            }
            for m, lbl in STALL_METRICS:
                rec[f"stall_{lbl}"] = val(m)
            agg[(canon, gx, gy, gz, bx, by, bz)].append(rec)

        if parsed_rows == 0:
            sys.stderr.write(f"warning: 0 kernel rows parsed from ncu CSV: {path}\n")

    out: dict[tuple[str, int, int, int, int, int, int], dict[str, Any]] = {}
    for key, samples in agg.items():
        avg_rec: dict[str, Any] = {"samples": len(samples)}
        for mk in samples[0].keys():
            vals = [s[mk] for s in samples if s[mk] is not None]
            avg_rec[mk] = statistics.median(vals) if vals else None
        stalls = sorted(
            [
                (avg_rec[f"stall_{lbl}"], lbl)
                for _, lbl in STALL_METRICS
                if avg_rec[f"stall_{lbl}"] is not None
            ],
            key=lambda x: -x[0],
        )
        avg_rec["top2_stalls"] = (
            ", ".join(f"{lbl}:{v:.0f}%" for v, lbl in stalls[:2] if v >= 1.0) or "-"
        )
        out[key] = avg_rec
    return out


def _fmt_opt(val: float | None, fmt: str, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:{fmt}}{suffix}"


def analyze_roofline(args: argparse.Namespace) -> None:
    if bool(args.nsys_df2) != bool(args.ncu_df2):
        sys.exit("error: --nsys-df2 and --ncu-df2 must either both be provided or both omitted")
    if not math.isfinite(args.df2_tok_per_round) or args.df2_tok_per_round < 1.0:
        sys.exit(
            f"error: --df2-tok-per-round must be finite and >= 1.0 (got {args.df2_tok_per_round})"
        )
    if args.moe_hits_per_call is not None and (
        not math.isfinite(args.moe_hits_per_call) or not (0.0 < args.moe_hits_per_call <= 8.0)
    ):
        sys.exit(
            f"error: --moe-hits-per-call must be finite and in (0, 8] (got {args.moe_hits_per_call})"
        )

    inputs = [args.bw, args.nsys_plain, args.ncu_plain, args.nsys_df2, args.ncu_df2]
    for p in inputs:
        if p and not os.path.isfile(p):
            sys.exit(f"error: input file not found: {p}")
    validate_outputs([args.out_json, args.out_md], inputs, args.overwrite)

    with open(args.bw, "r", encoding="utf-8") as bf:
        bw_data = json.load(bf)
    benches = bw_data.get("benchmarks", [])

    def pick_bw(ops: tuple[str, ...], min_mib: int, max_mib: int) -> float:
        vals = [
            b["med_gbps"]
            for b in benches
            if b.get("op") in ops and (min_mib << 20) <= b.get("size_bytes", 0) <= (max_mib << 20)
        ]
        return max(vals) if vals else 0.0

    bw_dram_read_cs = pick_bw(("read_uint4_cs", "read_uint4_cs_2w"), 128, 1024)
    bw_dram_read_ca = pick_bw(("read_uint4_ca",), 128, 1024)
    bw_dram_read = max(bw_dram_read_cs, bw_dram_read_ca)
    bw_dram_rw = pick_bw(("copy_uint4_cs", "d2d_memcpy"), 128, 1024)
    bw_l2_read = pick_bw(("read_uint4_ca", "read_uint4_cs", "read_uint4_cs_2w"), 1, 2)
    bw_l2_rw = pick_bw(("copy_uint4_cs", "d2d_memcpy"), 1, 2)

    if bw_dram_read <= 0.0 or bw_dram_rw <= 0.0:
        sys.exit(
            f"error: missing achievable DRAM bandwidth in {args.bw} "
            f"(dram_read={bw_dram_read:.2f}, dram_rw={bw_dram_rw:.2f} GB/s across 128-1024 MiB)"
        )

    with open(args.nsys_plain, "r", encoding="utf-8") as nf:
        nsys_plain = json.load(nf)
    ncu_plain = load_ncu_raw_csv([args.ncu_plain])

    def build_analysis(
        nsys_summary: dict[str, Any],
        ncu_map: dict[tuple[str, int, int, int, int, int, int], dict[str, Any]],
        tok_per_step: float,
    ) -> dict[str, Any]:
        step_ms = nsys_summary["avg_step_ms"]
        ms_per_tok = step_ms / tok_per_step

        # Exact normalized 3D index + unambiguous base_func 3D index (zero unsafe name-only fallback)
        ncu_by_norm_cfg: dict[tuple[str, int, int, int, int, int, int], dict[str, Any]] = {}
        ncu_by_base_cfg: dict[tuple[str, int, int, int, int, int, int], list[dict[str, Any]]] = (
            defaultdict(list)
        )
        for (c, ngx, ngy, ngz, nbx, nby, nbz), v in ncu_map.items():
            ncu_by_norm_cfg[(norm_join_name(c), ngx, ngy, ngz, nbx, nby, nbz)] = v
            ncu_by_base_cfg[(base_func_name(c), ngx, ngy, ngz, nbx, nby, nbz)].append(v)

        nsys_base_cfg_counts: dict[tuple[str, int, int, int, int, int, int], int] = defaultdict(int)
        for k in nsys_summary["kernels"]:
            if "floor_source" not in k:
                sys.exit(
                    "error: nsys JSON is missing 'floor_source' (legacy r1 format); "
                    "regenerate it with the current analyze_roofline.py nsys subcommand"
                )
            gx, gy, gz = k["grid"]
            blk = k["block"]
            bx, by, bz = (blk[0], blk[1], blk[2]) if isinstance(blk, list) else (int(blk), 1, 1)
            nsys_base_cfg_counts[(base_func_name(k["canon"]), gx, gy, gz, bx, by, bz)] += 1

        rows_bw_known: list[dict[str, Any]] = []
        rows_lat_small: list[dict[str, Any]] = []
        rows_unbounded: list[dict[str, Any]] = []
        rows_host_pcie: list[dict[str, Any]] = []

        for k in nsys_summary["kernels"]:
            if "floor_source" not in k:
                sys.exit(
                    "error: nsys JSON is missing 'floor_source' (legacy r1 format); "
                    "regenerate it with the current analyze_roofline.py nsys subcommand"
                )
            gx, gy, gz = k["grid"]
            blk = k["block"]
            bx, by, bz = (blk[0], blk[1], blk[2]) if isinstance(blk, list) else (int(blk), 1, 1)
            n_can = norm_join_name(k["canon"])
            b_fn = base_func_name(k["canon"])
            cfg_key_norm = (n_can, gx, gy, gz, bx, by, bz)
            cfg_key_base = (b_fn, gx, gy, gz, bx, by, bz)

            match_tier = "none"
            nc = ncu_by_norm_cfg.get(cfg_key_norm)
            if nc is not None:
                match_tier = "exact"
            else:
                cands = ncu_by_base_cfg.get(cfg_key_base, [])
                if len(cands) == 1 and nsys_base_cfg_counts[cfg_key_base] == 1:
                    nc = cands[0]
                    match_tier = "base_cfg"

            us_per_tok = k["us_per_step"] / tok_per_step
            calls_per_tok = k["calls_per_step"] / tok_per_step
            avg_us = k["avg_us"]
            rw_mode = k["rw_mode"]
            floor_src = k.get("floor_source", "none")
            bw_ref = bw_dram_rw if rw_mode == "rw" else bw_dram_read

            min_b = k.get("min_bytes_floor", k.get("min_bytes_gguf", 0))
            rep_b = k.get("repacked_bytes", 0)
            moe_per_exp = k.get("moe_per_expert_bytes", 0)

            if floor_src == "moe_per_expert" and moe_per_exp > 0:
                if args.moe_hits_per_call is not None:
                    min_b = int(round(args.moe_hits_per_call * moe_per_exp))
                    rep_b = min_b
                    floor_src = "moe_hits"
                else:
                    min_b = 0
                    rep_b = 0
                    floor_src = "unknown_moe_hits"

            act_b: float | None = None
            sysmem_b: float | None = None
            if nc is not None:
                if nc["dram_bytes"] is not None:
                    act_b = nc["dram_bytes"]
                elif nc["dram_read_bytes"] is not None and nc["dram_write_bytes"] is not None:
                    act_b = nc["dram_read_bytes"] + nc["dram_write_bytes"]
                sysmem_b = nc["sysmem_bytes"]

            ncu_cold_gbps = (act_b / (avg_us * 1e3)) if (act_b is not None and avg_us > 0) else None
            eff_gbps = (min_b / (avg_us * 1e3)) if (min_b > 0 and avg_us > 0) else None
            pct_ach = (100.0 * eff_gbps / bw_ref) if (eff_gbps is not None and bw_ref > 0) else None
            byte_amp = (act_b / min_b) if (min_b > 0 and act_b is not None) else None
            floor_suspect = bool(eff_gbps is not None and eff_gbps > 1.05 * bw_ref)

            floor_us_tok: float | None = None
            recov_ms_tok: float | None = None
            pct_speedup: float | None = None

            if rw_mode in ("pcie", "wait"):
                floor_src = "host_pcie"
            elif rw_mode in ("read", "rw"):
                if min_b > 0:
                    floor_us_tok = (min_b * calls_per_tok) / (bw_ref * 1e3)
                    recov_ms_tok = max(0.0, us_per_tok - floor_us_tok) / 1e3
                    pct_speedup = (
                        100.0 * recov_ms_tok / max(1e-6, ms_per_tok - recov_ms_tok)
                        if recov_ms_tok > 0 and ms_per_tok > recov_ms_tok
                        else 0.0
                    )
            else:
                # Latency-bound small kernel (explicitly separated; never mixed with read/rw)
                floor_src = "latency_guess"
                floor_us_tok = min(us_per_tok, 0.5 * calls_per_tok)
                recov_ms_tok = max(0.0, us_per_tok - floor_us_tok) / 1e3
                pct_speedup = (
                    100.0 * recov_ms_tok / max(1e-6, ms_per_tok - recov_ms_tok)
                    if recov_ms_tok > 0 and ms_per_tok > recov_ms_tok
                    else 0.0
                )

            smem_bytes: int | None
            if nc is not None and nc["smem_static"] is not None and nc["smem_dynamic"] is not None:
                smem_bytes = int(round(nc["smem_static"] + nc["smem_dynamic"]))
            else:
                smem_bytes = k["static_smem"] + k["dynamic_smem"]

            row = {
                "label": k["label"],
                "canon": k["canon"],
                "grid": k["grid"],
                "block": [bx, by, bz],
                "rw_mode": rw_mode,
                "floor_source": floor_src,
                "floor_suspect": floor_suspect,
                "match_tier": match_tier,
                "calls_per_tok": calls_per_tok,
                "avg_us": avg_us,
                "us_per_tok": us_per_tok,
                "min_bytes_floor_call": min_b,
                "repacked_bytes_call": rep_b,
                "actual_dram_bytes_call": act_b,
                "sysmem_bytes_call": sysmem_b,
                "byte_amp": byte_amp,
                "ncu_cold_gbps_vs_nsys_us": ncu_cold_gbps,
                "effective_gbps": eff_gbps,
                "pct_achievable": pct_ach,
                "floor_us_tok": floor_us_tok,
                "recoverable_ms_tok": recov_ms_tok,
                "pct_decode_gain": pct_speedup,
                "l2_hit_pct": nc["l2_hit_pct"] if nc else None,
                "occ_pct": nc["occ_pct"] if nc else None,
                "regs": int(round(nc["regs"])) if (nc and nc["regs"] is not None) else k["regs"],
                "smem_bytes": smem_bytes,
                "tc_pct": nc["tc_pct"] if nc else None,
                "top2_stalls": nc["top2_stalls"] if nc else "-",
            }

            if rw_mode in ("pcie", "wait"):
                rows_host_pcie.append(row)
            elif rw_mode in ("read", "rw") and min_b > 0:
                rows_bw_known.append(row)
            elif rw_mode == "lat":
                rows_lat_small.append(row)
            else:
                rows_unbounded.append(row)

        rows_bw_known.sort(key=lambda r: (-(r["recoverable_ms_tok"] or 0.0), -r["us_per_tok"]))
        rows_lat_small.sort(key=lambda r: -r["us_per_tok"])
        rows_unbounded.sort(key=lambda r: -r["us_per_tok"])
        rows_host_pcie.sort(key=lambda r: -r["us_per_tok"])

        budget = {
            "step_span_ms_per_tok": ms_per_tok,
            "gpu_busy_ms_per_tok": nsys_summary.get("gpu_busy_ms_per_step", 0.0) / tok_per_step,
            "gpu_idle_gaps_ms_per_tok": nsys_summary.get("gpu_idle_gaps_us_per_step", 0.0)
            / tok_per_step
            / 1e3,
            "host_pcie_wait_ms_per_tok": sum(r["us_per_tok"] for r in rows_host_pcie) / 1e3,
            "known_bw_actual_ms_per_tok": sum(r["us_per_tok"] for r in rows_bw_known) / 1e3,
            "known_bw_floor_ms_per_tok": sum((r["floor_us_tok"] or 0.0) for r in rows_bw_known)
            / 1e3,
            "known_bw_recoverable_ms_per_tok": sum(
                (r["recoverable_ms_tok"] or 0.0) for r in rows_bw_known
            ),
            "latency_small_ms_per_tok": sum(r["us_per_tok"] for r in rows_lat_small) / 1e3,
            "dynamic_unbounded_ms_per_tok": sum(r["us_per_tok"] for r in rows_unbounded) / 1e3,
        }
        return {
            "tok_per_step": tok_per_step,
            "budget": budget,
            "bw_known": rows_bw_known,
            "host_pcie": rows_host_pcie,
            "latency_small": rows_lat_small,
            "unbounded": rows_unbounded,
        }

    def render_section(title: str, data: dict[str, Any]) -> list[str]:
        b = data["budget"]
        out = [
            f"## {title}",
            "",
            "### Per-Token Time Budget (Note: concurrent streams can overlap; sum of kernels >= GPU busy)",
            f"- Step wall span: **`{b['step_span_ms_per_tok']:.3f}` ms/tok** "
            f"(GPU busy `{b['gpu_busy_ms_per_tok']:.3f}` ms/tok, "
            f"GPU-wide idle gaps `{b['gpu_idle_gaps_ms_per_tok']:.3f}` ms/tok)",
            f"- Known-floor GPU streaming kernels: **`{b['known_bw_actual_ms_per_tok']:.3f}` ms/tok** "
            f"(analytical floor `{b['known_bw_floor_ms_per_tok']:.3f}` ms/tok -> "
            f"**`{b['known_bw_recoverable_ms_per_tok']:.3f}` ms/tok recoverable**)",
            f"- Host / PCIe offload path (`fill_kernel`, `collect_kernel`, `ple_uva_gather`): **`{b['host_pcie_wait_ms_per_tok']:.3f}` ms/tok**",
            f"- Small latency-bound kernels: **`{b['latency_small_ms_per_tok']:.3f}` ms/tok**",
            f"- Dynamic / unknown-floor streaming kernels: **`{b['dynamic_unbounded_ms_per_tok']:.3f}` ms/tok**",
            "",
            "### 1. Known-Floor Streaming Kernels (Ranked by Recoverable ms/token)",
            "*`Actual MB/call` is cold-L2 `ncu` DRAM bytes; `% Roof` compares analytical floor bytes against warm-graph `nsys` time. `!` flags `Eff GB/s > 1.05x` roofline (suspect floor).*",
            "| Rank | Kernel / Role | Floor Src | ms/tok | Floor ms/tok | **Recov ms/tok** | **% Speed** | Floor MB/call | Actual MB/call | Amp | Eff GB/s | % Roof | L2 Hit% | Occ% | Regs | TC% | Match | Top-2 Stalls |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for idx, r in enumerate(data["bw_known"], 1):
            flag = " !" if r["floor_suspect"] else ""
            out.append(
                f"| {idx} | {r['label']}{flag} | {r['floor_source']} | "
                f"{r['us_per_tok']/1e3:.3f} | {(r['floor_us_tok'] or 0.0)/1e3:.3f} | "
                f"**{r['recoverable_ms_tok']:.3f}** | **{r['pct_decode_gain']:.2f}%** | "
                f"{r['min_bytes_floor_call']/1e6:.2f} | "
                f"{_fmt_opt(r['actual_dram_bytes_call']/1e6 if r['actual_dram_bytes_call'] is not None else None, '.2f')} | "
                f"{_fmt_opt(r['byte_amp'], '.2f', 'x')} | "
                f"{_fmt_opt(r['effective_gbps'], '.1f')} | {_fmt_opt(r['pct_achievable'], '.1f', '%')} | "
                f"{_fmt_opt(r['l2_hit_pct'], '.0f', '%')} | {_fmt_opt(r['occ_pct'], '.0f', '%')} | "
                f"{r['regs']} | {_fmt_opt(r['tc_pct'], '.0f', '%')} | {r['match_tier']} | {r['top2_stalls']} |"
            )

        out += [
            "",
            "### 2. Host / PCIe Offload Path (Tracked Separately from GPU DRAM Roofline)",
            "| Kernel / Role | Calls/tok | Avg (us) | ms/tok | DRAM MB/call | Sysmem/PCIe MB/call | Occ% | Regs | Match | Top-2 Stalls |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in data["host_pcie"]:
            out.append(
                f"| {r['label']} | {r['calls_per_tok']:.2f} | {r['avg_us']:.2f} | {r['us_per_tok']/1e3:.3f} | "
                f"{_fmt_opt(r['actual_dram_bytes_call']/1e6 if r['actual_dram_bytes_call'] is not None else None, '.2f')} | "
                f"{_fmt_opt(r['sysmem_bytes_call']/1e6 if r['sysmem_bytes_call'] is not None else None, '.2f')} | "
                f"{_fmt_opt(r['occ_pct'], '.0f', '%')} | {r['regs']} | {r['match_tier']} | {r['top2_stalls']} |"
            )

        out += [
            "",
            "### 3. Dynamic / Unknown-Floor Streaming Kernels (No Analytical Floor Guessed)",
            "| Kernel / Role | Floor Src | Calls/tok | Avg (us) | ms/tok | Actual DRAM MB/call | Cold GB/s vs nsys | L2 Hit% | Occ% | Regs | TC% | Match | Top-2 Stalls |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in data["unbounded"][:25]:
            out.append(
                f"| {r['label']} | {r['floor_source']} | {r['calls_per_tok']:.2f} | {r['avg_us']:.2f} | {r['us_per_tok']/1e3:.3f} | "
                f"{_fmt_opt(r['actual_dram_bytes_call']/1e6 if r['actual_dram_bytes_call'] is not None else None, '.2f')} | "
                f"{_fmt_opt(r['ncu_cold_gbps_vs_nsys_us'], '.1f')} | "
                f"{_fmt_opt(r['l2_hit_pct'], '.0f', '%')} | {_fmt_opt(r['occ_pct'], '.0f', '%')} | "
                f"{r['regs']} | {_fmt_opt(r['tc_pct'], '.0f', '%')} | {r['match_tier']} | {r['top2_stalls']} |"
            )

        out += [
            "",
            "### 4. Latency-Bound Small Kernels (Fusion Candidates; 0.5 us/call Reference Only)",
            "| Kernel / Role | Calls/tok | Avg (us) | ms/tok | Fusion-Savings Ref (ms/tok) | Occ% | Regs | Match | Top-2 Stalls |",
            "|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for r in data["latency_small"][:20]:
            out.append(
                f"| {r['label']} | {r['calls_per_tok']:.2f} | {r['avg_us']:.2f} | {r['us_per_tok']/1e3:.3f} | "
                f"{_fmt_opt(r['recoverable_ms_tok'], '.3f')} | "
                f"{_fmt_opt(r['occ_pct'], '.0f', '%')} | {r['regs']} | {r['match_tier']} | {r['top2_stalls']} |"
            )
        return out

    plain_data = build_analysis(nsys_plain["overall_steady"], ncu_plain, tok_per_step=1.0)
    out_obj: dict[str, Any] = {
        "roofline_gbps": {
            "dram_read_cs": bw_dram_read_cs,
            "dram_read_ca": bw_dram_read_ca,
            "dram_read": bw_dram_read,
            "dram_rw": bw_dram_rw,
            "l2_read": bw_l2_read,
            "l2_rw": bw_l2_rw,
        },
        "moe_hits_per_call": args.moe_hits_per_call,
        "plain": plain_data,
    }

    md = [
        "# Seppia RTX 3070 Decode Roofline Ranking",
        "",
        "## Measured Achievable Roofline (P2 Decode State)",
        f"- **DRAM streaming read (`__ldcs` / `__ldg`):** `{bw_dram_read_cs:.1f}` / `{bw_dram_read_ca:.1f}` GB/s (baseline: **`{bw_dram_read:.1f}` GB/s**)",
        f"- **DRAM streaming copy (R+W):** **`{bw_dram_rw:.1f}` GB/s**",
        f"- **L2-resident read / copy (1–2 MiB):** **`{bw_l2_read:.1f}`** / **`{bw_l2_rw:.1f}` GB/s**",
        f"- **MoE VRAM hits/call (`m=1` average across all 40 layers):** `{args.moe_hits_per_call if args.moe_hits_per_call is not None else 'unset (placed in Dynamic/Unknown-Floor table)'}`",
        "",
    ]
    md += render_section("Plain Decode (`m = 1`)", plain_data)

    if args.nsys_df2 and args.ncu_df2:
        with open(args.nsys_df2, "r", encoding="utf-8") as nf2:
            nsys_df2 = json.load(nf2)
        ncu_df2 = load_ncu_raw_csv([args.ncu_df2])
        df2_data = build_analysis(
            nsys_df2["overall_steady"], ncu_df2, tok_per_step=args.df2_tok_per_round
        )
        out_obj["dflash2"] = df2_data
        md.append("")
        md += render_section(
            f"DFlash2 Verify + Draft (`tok/round = {args.df2_tok_per_round:.2f}`)", df2_data
        )

    md_text = "\n".join(md) + "\n"
    if args.out_json:
        safe_write_text(args.out_json, json.dumps(out_obj, indent=2) + "\n", args.overwrite)
    if args.out_md:
        safe_write_text(args.out_md, md_text, args.overwrite)
    print(md_text)


def main() -> None:
    p = argparse.ArgumentParser(description="Seppia RTX 3070 GPU Roofline Analyzer")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ns = sub.add_parser("nsys", help="Parse nsys .sqlite export (read-only)")
    p_ns.add_argument("sqlite", help="Path to .sqlite exported by nsys stats")
    p_ns.add_argument("--requests", default="", help="Optional requests.json with wall timestamps")
    p_ns.add_argument("--out-json", default="", help="Write structured JSON summary")
    p_ns.add_argument("--out-md", default="", help="Write Markdown summary")
    p_ns.add_argument("--overwrite", action="store_true", help="Allow replacing existing output files")

    p_rf = sub.add_parser("roofline", help="Join roofline_bw + nsys + ncu into ranked tables")
    p_rf.add_argument("--bw", required=True, help="roofline_bw.json from roofline_bw.cu")
    p_rf.add_argument("--nsys-plain", required=True, help="nsys JSON summary for plain decode")
    p_rf.add_argument("--ncu-plain", required=True, help="ncu --csv --page raw for plain decode")
    p_rf.add_argument("--nsys-df2", default="", help="Optional nsys JSON summary for DFlash2")
    p_rf.add_argument("--ncu-df2", default="", help="Optional ncu raw CSV for DFlash2")
    p_rf.add_argument(
        "--df2-tok-per-round",
        type=float,
        default=2.3,
        help="Accepted+1 tokens per DFlash2 round (must be >= 1.0)",
    )
    p_rf.add_argument(
        "--moe-hits-per-call",
        type=float,
        default=None,
        help="Measured average VRAM MoE hits per layer across all 40 layers at m=1 (0 < x <= 8); "
        "used for both Q4_K/Q5_K up and Q5_K/Q6_K down layer groups (suspect per-group mismatch flagged with '!')",
    )
    p_rf.add_argument("--out-json", default="", help="Write ranked JSON output")
    p_rf.add_argument("--out-md", default="", help="Write ranked Markdown output")
    p_rf.add_argument("--overwrite", action="store_true", help="Allow replacing existing output files")

    args = p.parse_args()
    if args.cmd == "nsys":
        analyze_nsys(args)
    else:
        analyze_roofline(args)


if __name__ == "__main__":
    main()
