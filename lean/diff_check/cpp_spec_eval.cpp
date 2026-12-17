// Copyright 2026 SNARKLens Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Differential-testing driver compiled directly against the production C++ verifier header
// `FlashProve/prover/mi/plan_rounds.h` (the exact code linked into `cp_verify`).
// Evaluates the same stdin protocol as `LeanSpecEval.lean` — covering header/causality bounds,
// production binary parser checks (`mi_tap_basis_parse`, `mi_steer_spec_parse`, `mi_tap_coords_parse`),
// heterogeneous multi-slot causality (`mi_steer_check_causal`), all 5 gate modes, and full 192-bit
// Goldilocks `E` arithmetic (`mi_tap_fold_weights`, `mi_tap_fold_rhs`, `mi_steer_eval_delta_E`,
// `mi_steer_eval_site_delta_E`, `mi_eq_table_msb`).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "mi/plan_rounds.h"

namespace {

inline bool read_e(std::istringstream &iss, blk::E &out) {
  uint64_t a0 = 0, a1 = 0, a2 = 0;
  if (!(iss >> a0 >> a1 >> a2)) return false;
  out = blk::E::from(blk::F{a0 % blk::P}, blk::F{a1 % blk::P}, blk::F{a2 % blk::P});
  return true;
}

inline void print_e(const blk::E &e) {
  std::cout << e.c[0].v << ' ' << e.c[1].v << ' ' << e.c[2].v;
}

inline void put16_le(std::vector<blk::u8> &buf, size_t off, uint16_t x) {
  buf[off + 0] = static_cast<blk::u8>(x & 0xffu);
  buf[off + 1] = static_cast<blk::u8>((x >> 8) & 0xffu);
}

inline void put32_le(std::vector<blk::u8> &buf, size_t off, uint32_t x) {
  for (size_t i = 0; i < 4; i++) {
    buf[off + i] = static_cast<blk::u8>((x >> (8 * i)) & 0xffu);
  }
}

inline void put64_le(std::vector<blk::u8> &buf, size_t off, uint64_t x) {
  for (size_t i = 0; i < 8; i++) {
    buf[off + i] = static_cast<blk::u8>((x >> (8 * i)) & 0xffu);
  }
}

// Factors `bmax` into valid SLTC header bounds (site_dim, max_abs_v, max_abs_wire)
// such that `mi::mi_tap_bmax(d, mv, mw) == bmax` and `mi_tap_check_no_overflow` passes.
inline bool factor_sltc_bmax(uint64_t bmax, uint32_t &out_d, uint32_t &out_mv, uint32_t &out_mw) {
  if (bmax == 0 || bmax > mi::MI_TAP_MAX_BMAX) return false;
  const uint64_t max_rem = static_cast<uint64_t>(mi::MI_TAP_MAX_ABS_V) *
                           static_cast<uint64_t>(mi::MI_TAP_MAX_ABS_WIRE);
  const uint32_t d_hi = static_cast<uint32_t>(std::min<uint64_t>(bmax, mi::MI_TAP_MAX_DIM));
  for (uint32_t d = d_hi; d >= 1u; d--) {
    if (bmax % d != 0) continue;
    const uint64_t rem = bmax / d;
    if (rem > max_rem) continue;
    const uint32_t mv_hi = static_cast<uint32_t>(std::min<uint64_t>(rem, mi::MI_TAP_MAX_ABS_V));
    for (uint32_t mv = mv_hi; mv >= 1u; mv--) {
      if (rem % mv != 0) continue;
      const uint64_t mw = rem / mv;
      if (mw >= 1u && mw <= mi::MI_TAP_MAX_ABS_WIRE) {
        out_d = d;
        out_mv = mv;
        out_mw = static_cast<uint32_t>(mw);
        return true;
      }
    }
  }
  return false;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream iss(line);
    std::string cmd;
    if (!(iss >> cmd)) continue;

    if (cmd == "CAUSAL") {
      uint32_t tap_layer, tap_site, steer_layer, write_site;
      if (!(iss >> tap_layer >> tap_site >> steer_layer >> write_site)) {
        std::cout << "0\n";
        continue;
      }
      bool ok = (tap_site < mi::MI_SITE_COUNT) && (write_site < mi::MI_STEER_SITE_COUNT) &&
                mi::mi_steer_is_causal_stage(tap_layer, tap_site, steer_layer, write_site);
      std::cout << (ok ? "1\n" : "0\n");
    } else if (cmd == "TAP_BOUNDS") {
      uint32_t site_dim, seq_len, rows, max_abs_v, max_abs_wire, repr_kind;
      if (!(iss >> site_dim >> seq_len >> rows >> max_abs_v >> max_abs_wire >> repr_kind)) {
        std::cout << "0\n";
        continue;
      }
      std::string err;
      bool ok = (repr_kind == mi::MI_TAP_REPR_DENSE || repr_kind == mi::MI_TAP_REPR_SPARSE) &&
                mi::mi_tap_check_no_overflow(site_dim, seq_len, rows, max_abs_v, max_abs_wire, err);
      if (ok && repr_kind == mi::MI_TAP_REPR_SPARSE && max_abs_v != 1u) ok = false;
      std::cout << (ok ? "1\n" : "0\n");
    } else if (cmd == "STEER_CHECK") {
      uint32_t version, layer, write_site, dim, repr_kind, nnz, gate_mode, flags;
      uint32_t src_tap_slot, src_row_idx, t_start, t_end, shift, max_abs_w, max_abs_u;
      int64_t alpha_i64, threshold;
      uint32_t num_layers, model_dim, seq_len, active_taps, src_tap_layer, src_tap_site, src_tap_rows;
      if (!(iss >> version >> layer >> write_site >> dim >> repr_kind >> nnz >> gate_mode >> flags
                >> src_tap_slot >> src_row_idx >> t_start >> t_end >> alpha_i64 >> shift >> max_abs_w
                >> max_abs_u >> threshold >> num_layers >> model_dim >> seq_len >> active_taps
                >> src_tap_layer >> src_tap_site >> src_tap_rows)) {
        std::cout << "0\n";
        continue;
      }
      bool ok = (version == 1u) && (num_layers > 0u) && (model_dim > 0u) &&
                (src_tap_site < mi::MI_SITE_COUNT) &&
                (alpha_i64 >= (int64_t)std::numeric_limits<int32_t>::min()) &&
                (alpha_i64 <= (int64_t)std::numeric_limits<int32_t>::max());
      mi::MISteerSpec sp{};
      sp.layer = layer;
      sp.write_site_id = write_site;
      sp.dim = dim;
      sp.repr_kind = repr_kind;
      sp.nnz = nnz;
      sp.gate_mode = gate_mode;
      sp.flags = flags;
      sp.src_tap_slot = src_tap_slot;
      sp.src_row_idx = src_row_idx;
      sp.t_start = t_start;
      sp.t_end = t_end;
      sp.alpha = ok ? (int32_t)alpha_i64 : 0;
      sp.shift = shift;
      sp.max_abs_w = max_abs_w;
      sp.max_abs_u = max_abs_u;
      sp.threshold = threshold;

      std::string err;
      if (ok) ok = mi::mi_steer_check_header(sp, num_layers, model_dim, seq_len, err);
      if (ok && gate_mode != mi::MI_STEER_GATE_CONST) {
        std::vector<mi::MITapBasis> bases(active_taps);
        for (uint32_t i = 0; i < active_taps; i++) {
          bases[i].layer = src_tap_layer;
          bases[i].site_id = src_tap_site;
          bases[i].rows = src_tap_rows;
        }
        ok = mi::mi_steer_check_causal(sp, bases, err);
      }
      std::cout << (ok ? "1\n" : "0\n");
    } else if (cmd == "STEER_CAUSAL_SLOTS") {
      uint32_t steer_layer, write_site, gate_mode, src_tap_slot, src_row_idx, n_slots;
      if (!(iss >> steer_layer >> write_site >> gate_mode >> src_tap_slot >> src_row_idx >> n_slots)) {
        std::cout << "ERR\n";
        continue;
      }
      std::vector<mi::MITapSlot> tap_slots(n_slots);
      for (uint32_t i = 0; i < n_slots; i++) {
        uint32_t act = 0, tl = 0, ts = 0, tr = 0;
        if (!(iss >> act >> tl >> ts >> tr)) {
          std::cout << "ERR\n";
          goto next_line;
        }
        tap_slots[i].active = (act != 0u);
        tap_slots[i].basis.layer = tl;
        tap_slots[i].basis.site_id = ts;
        tap_slots[i].basis.rows = tr;
      }
      mi::MISteerSpec sp{};
      sp.layer = steer_layer;
      sp.write_site_id = write_site;
      sp.gate_mode = gate_mode;
      sp.src_tap_slot = src_tap_slot;
      sp.src_row_idx = src_row_idx;
      std::string err;
      bool ok = (gate_mode < mi::MI_STEER_GATE_COUNT) && (write_site < mi::MI_STEER_SITE_COUNT) &&
                mi::mi_steer_check_causal(sp, tap_slots, err);
      std::cout << (ok ? "1\n" : "0\n");
    } else if (cmd == "GATES") {
      uint32_t gate_mode, flags, src_row_idx, t_start, t_end, shift, max_abs_w;
      int64_t alpha_i64, threshold;
      uint32_t seq_len, req_r, req_e, tap_rows;
      if (!(iss >> gate_mode >> flags >> src_row_idx >> t_start >> t_end >> alpha_i64 >> shift
                >> max_abs_w >> threshold >> seq_len >> req_r >> req_e >> tap_rows)) {
        std::cout << "ERR\n";
        continue;
      }
      if (gate_mode >= mi::MI_STEER_GATE_COUNT ||
          seq_len < 2u || seq_len > mi::MI_TAP_MAX_T ||
          alpha_i64 < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
          alpha_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
          (gate_mode == mi::MI_STEER_GATE_PROPORTIONAL && shift > mi::MI_STEER_MAX_SHIFT)) {
        std::cout << "ERR\n";
        continue;
      }
      std::vector<int64_t> c_vals;
      int64_t v;
      while (iss >> v) c_vals.push_back(v);
      if (iss.fail() && !iss.eof()) {
        std::cout << "ERR\n";
        continue;
      }

      mi::MISteerSpec sp{};
      sp.gate_mode = gate_mode;
      sp.flags = flags;
      sp.src_row_idx = src_row_idx;
      sp.t_start = t_start;
      sp.t_end = t_end;
      sp.alpha = static_cast<int32_t>(alpha_i64);
      sp.shift = shift;
      sp.max_abs_w = max_abs_w;
      sp.threshold = threshold;

      const int64_t *c_ptr = c_vals.empty() ? nullptr : c_vals.data();
      auto ws = mi::mi_steer_eval_gates(sp, c_ptr, tap_rows, seq_len, req_r, req_e);
      for (size_t i = 0; i < ws.size(); i++) {
        if (i) std::cout << ' ';
        std::cout << ws[i];
      }
      std::cout << '\n';
    } else if (cmd == "SPARSE_IDX") {
      uint32_t site_dim;
      if (!(iss >> site_dim)) {
        std::cout << "0\n";
        continue;
      }
      std::vector<uint32_t> idxs;
      uint64_t x = 0;
      bool parse_ok = true;
      while (iss >> x) {
        if (x > std::numeric_limits<uint32_t>::max()) parse_ok = false;
        idxs.push_back(static_cast<uint32_t>(x));
      }
      if (iss.fail() && !iss.eof()) {
        std::cout << "0\n";
        continue;
      }
      if (!parse_ok) {
        std::cout << "0\n";
        continue;
      }
      if (site_dim < 1u || site_dim > mi::MI_TAP_MAX_DIM ||
          idxs.empty() || idxs.size() > mi::MI_TAP_MAX_ROWS || idxs.size() > mi::MI_STEER_MAX_SPARSE) {
        std::cout << "ERR\n";
        continue;
      }
      const uint32_t rows = static_cast<uint32_t>(idxs.size());
      // 1) Build real binary SLTP sparse tap basis and invoke production `mi_tap_basis_parse`.
      std::vector<blk::u8> sltp(36u + 5u * static_cast<size_t>(rows) + 4u * static_cast<size_t>(rows), 0);
      sltp[0] = 'S'; sltp[1] = 'L'; sltp[2] = 'T'; sltp[3] = 'P';
      put32_le(sltp, 4, 1u);
      put32_le(sltp, 8, 0u);
      put32_le(sltp, 12, mi::MI_SITE_RESID_ATTN_IN);
      put32_le(sltp, 16, mi::MI_TAP_REPR_SPARSE);
      put32_le(sltp, 20, site_dim);
      put32_le(sltp, 24, rows);
      put32_le(sltp, 28, 1u);
      put32_le(sltp, 32, 2047u);
      size_t pos = 36u;
      for (uint32_t m = 0; m < rows; m++) sltp[pos++] = mi::MI_TAP_ROW_NEURON;
      const float one_f = 1.0f;
      uint32_t one_bits = 0;
      std::memcpy(&one_bits, &one_f, 4);
      for (uint32_t m = 0; m < rows; m++) {
        put32_le(sltp, pos, one_bits);
        pos += 4;
      }
      for (uint32_t m = 0; m < rows; m++) {
        put32_le(sltp, pos, idxs[m]);
        pos += 4;
      }
      mi::MITapBasis tap_out{};
      std::string tap_err;
      const bool tap_ok = mi::mi_tap_basis_parse(sltp.data(), sltp.size(), 1u, site_dim, tap_out, tap_err);

      // 2) Build real binary SLST sparse steer spec and invoke production `mi_steer_spec_parse`.
      std::vector<blk::u8> slst(mi::MI_STEER_HEADER_BYTES + 6u * static_cast<size_t>(rows), 0);
      slst[0] = 'S'; slst[1] = 'L'; slst[2] = 'S'; slst[3] = 'T';
      put32_le(slst, 4, 1u);
      put32_le(slst, 8, 0u);
      put32_le(slst, 12, mi::MI_STEER_SITE_POST_FFN);
      put32_le(slst, 16, site_dim);
      put32_le(slst, 20, mi::MI_STEER_REPR_SPARSE);
      put32_le(slst, 24, rows);
      put32_le(slst, 28, mi::MI_STEER_GATE_CONST);
      put32_le(slst, 32, 0u);
      put32_le(slst, 36, 0u);
      put32_le(slst, 40, 0u);
      put32_le(slst, 44, 0u);
      put32_le(slst, 48, 2u);
      put32_le(slst, 52, 0u);
      put32_le(slst, 56, 0u);
      put32_le(slst, 60, 1u);
      put32_le(slst, 64, 1u);
      put64_le(slst, 68, 0ull);
      size_t spos = mi::MI_STEER_HEADER_BYTES;
      for (uint32_t m = 0; m < rows; m++) {
        put32_le(slst, spos, idxs[m]);
        spos += 4;
      }
      for (uint32_t m = 0; m < rows; m++) {
        put16_le(slst, spos, 0u);
        spos += 2;
      }
      mi::MISteerSpec steer_out{};
      std::string steer_err;
      const bool steer_ok = mi::mi_steer_spec_parse(slst.data(), slst.size(), 1u, site_dim, 2u, steer_out, steer_err);

      if (tap_ok != steer_ok) {
        std::cout << "ERR\n";
      } else {
        std::cout << (tap_ok ? "1\n" : "0\n");
      }
    } else if (cmd == "COORDS_RANGE") {
      uint64_t bmax = 0;
      if (!(iss >> bmax)) {
        std::cout << "0\n";
        continue;
      }
      std::vector<int64_t> vals;
      int64_t v = 0;
      while (iss >> v) vals.push_back(v);
      if (iss.fail() && !iss.eof()) {
        std::cout << "ERR\n";
        continue;
      }
      uint32_t site_dim = 0, max_abs_v = 0, max_abs_wire = 0;
      if (!factor_sltc_bmax(bmax, site_dim, max_abs_v, max_abs_wire)) {
        std::cout << "ERR\n";
        continue;
      }
      // Build real binary SLTC buffer (1 active slot, T >= 2) and invoke production `mi_tap_coords_parse`.
      uint32_t T = 2u;
      uint32_t rows = std::max<uint32_t>(1u, static_cast<uint32_t>((vals.size() + 1u) / 2u));
      if (rows > mi::MI_TAP_MAX_ROWS) {
        rows = mi::MI_TAP_MAX_ROWS;
        T = static_cast<uint32_t>((vals.size() + rows - 1u) / rows);
        if (T < 2u) T = 2u;
      }
      if (T > mi::MI_TAP_MAX_T) {
        std::cout << "ERR\n";
        continue;
      }
      const size_t n_elems = static_cast<size_t>(T) * static_cast<size_t>(rows);
      std::vector<blk::u8> sltc(12u + 76u + 8u * n_elems, 0);
      sltc[0] = 'S'; sltc[1] = 'L'; sltc[2] = 'T'; sltc[3] = 'C';
      put32_le(sltc, 4, 1u);
      put32_le(sltc, 8, 1u);
      const size_t s0 = 12u;
      put32_le(sltc, s0 + 0, 1u);
      put32_le(sltc, s0 + 4, 0u);
      put32_le(sltc, s0 + 8, mi::MI_SITE_RESID_ATTN_IN);
      put32_le(sltc, s0 + 12, mi::MI_TAP_REPR_DENSE);
      put32_le(sltc, s0 + 16, site_dim);
      put32_le(sltc, s0 + 20, rows);
      put32_le(sltc, s0 + 24, T);
      put32_le(sltc, s0 + 28, 0u);
      put32_le(sltc, s0 + 32, T);
      put32_le(sltc, s0 + 36, max_abs_v);
      put32_le(sltc, s0 + 40, max_abs_wire);
      // basis_digest[32] at s0 + 44..75 left as zeros
      const size_t payload_off = s0 + 76u;
      for (size_t k = 0; k < n_elems; k++) {
        const int64_t val = (k < vals.size()) ? vals[k] : 0;
        put64_le(sltc, payload_off + 8u * k, static_cast<uint64_t>(val));
      }
      std::vector<mi::MITapCoordsSlot> coords_out;
      std::string coords_err;
      const bool ok = mi::mi_tap_coords_parse(sltc.data(), sltc.size(), 1u, 1u, T, coords_out, coords_err);
      std::cout << (ok ? "1\n" : "0\n");
    } else if (cmd == "TAP_FOLD_DENSE") {
      uint32_t rows, site_dim;
      blk::E gamma;
      if (!(iss >> rows >> site_dim) || !read_e(iss, gamma)) {
        std::cout << "ERR\n";
        continue;
      }
      mi::MITapBasis b{};
      b.site_dim = site_dim;
      b.rows = rows;
      b.repr_kind = mi::MI_TAP_REPR_DENSE;
      b.V_tilde.resize((size_t)rows * (size_t)site_dim, 0);
      for (size_t i = 0; i < b.V_tilde.size(); i++) {
        int32_t v = 0;
        if (!(iss >> v)) {
          std::cout << "ERR\n";
          goto next_line;
        }
        b.V_tilde[i] = v;
      }
      {
        auto w = mi::mi_tap_fold_weights(b, gamma);
        for (size_t j = 0; j < w.size(); j++) {
          if (j) std::cout << ' ';
          print_e(w[j]);
        }
        std::cout << '\n';
      }
    } else if (cmd == "TAP_FOLD_SPARSE") {
      uint32_t rows, site_dim;
      blk::E gamma;
      if (!(iss >> rows >> site_dim) || !read_e(iss, gamma)) {
        std::cout << "ERR\n";
        continue;
      }
      mi::MITapBasis b{};
      b.site_dim = site_dim;
      b.rows = rows;
      b.repr_kind = mi::MI_TAP_REPR_SPARSE;
      b.indices.resize(rows, 0);
      for (uint32_t m = 0; m < rows; m++) {
        if (!(iss >> b.indices[m])) {
          std::cout << "ERR\n";
          goto next_line;
        }
      }
      {
        auto w = mi::mi_tap_fold_weights(b, gamma);
        for (size_t j = 0; j < w.size(); j++) {
          if (j) std::cout << ' ';
          print_e(w[j]);
        }
        std::cout << '\n';
      }
    } else if (cmd == "TAP_EVAL_RHS") {
      uint32_t lt, rows;
      blk::E gamma;
      if (!(iss >> lt >> rows) || !read_e(iss, gamma)) {
        std::cout << "ERR\n";
        continue;
      }
      std::vector<blk::E> zt(lt);
      for (uint32_t i = 0; i < lt; i++) {
        if (!read_e(iss, zt[i])) {
          std::cout << "ERR\n";
          goto next_line;
        }
      }
      const uint32_t T = 1u << lt;
      mi::MITapSlot slot{};
      slot.active = true;
      slot.T = T;
      slot.basis.rows = rows;
      slot.C.resize((size_t)T * (size_t)rows, 0);
      for (size_t i = 0; i < slot.C.size(); i++) {
        if (!(iss >> slot.C[i])) {
          std::cout << "ERR\n";
          goto next_line;
        }
      }
      print_e(mi::mi_tap_fold_rhs(slot, gamma, zt));
      std::cout << '\n';
    } else if (cmd == "STEER_EVAL_DELTA") {
      uint32_t repr_kind, dim, nnz, lt, lJ;
      if (!(iss >> repr_kind >> dim >> nnz >> lt >> lJ)) {
        std::cout << "ERR\n";
        continue;
      }
      std::vector<blk::E> zt(lt), zj(lJ);
      for (uint32_t i = 0; i < lt; i++) {
        if (!read_e(iss, zt[i])) {
          std::cout << "ERR\n";
          goto next_line;
        }
      }
      for (uint32_t i = 0; i < lJ; i++) {
        if (!read_e(iss, zj[i])) {
          std::cout << "ERR\n";
          goto next_line;
        }
      }
      const uint32_t T = 1u << lt;
      std::vector<int64_t> w(T, 0);
      for (uint32_t t = 0; t < T; t++) {
        if (!(iss >> w[t])) {
          std::cout << "ERR\n";
          goto next_line;
        }
      }
      auto ew_full = mi::mi_eq_table_msb(zj);
      std::vector<blk::E> ew(ew_full.begin(), ew_full.begin() + dim);

      mi::MISteerSpec sp{};
      sp.dim = dim;
      sp.repr_kind = repr_kind;
      sp.nnz = nnz;
      if (repr_kind == mi::MI_STEER_REPR_DENSE) {
        sp.u.resize(dim, 0);
        for (uint32_t j = 0; j < dim; j++) {
          if (!(iss >> sp.u[j])) {
            std::cout << "ERR\n";
            goto next_line;
          }
        }
      } else {
        sp.indices.resize(nnz, 0);
        sp.values.resize(nnz, 0);
        for (uint32_t i = 0; i < nnz; i++) {
          if (!(iss >> sp.indices[i])) {
            std::cout << "ERR\n";
            goto next_line;
          }
        }
        for (uint32_t i = 0; i < nnz; i++) {
          if (!(iss >> sp.values[i])) {
            std::cout << "ERR\n";
            goto next_line;
          }
        }
      }
      print_e(mi::mi_steer_eval_delta_E(sp, w, zt, ew));
      std::cout << '\n';
    } else if (cmd == "STEER_SITE_DELTA") {
      uint32_t target_layer, target_write_site, dim, lt, lJ, req_r, req_e;
      if (!(iss >> target_layer >> target_write_site >> dim >> lt >> lJ >> req_r >> req_e)) {
        std::cout << "ERR\n";
        continue;
      }
      if (lt < 1u || lt > mi::MI_TAP_MAX_LT || lJ > 20u || dim < 1u || dim > (1u << lJ)) {
        std::cout << "ERR\n";
        continue;
      }
      std::vector<blk::E> zt(lt), zj(lJ);
      for (uint32_t i = 0; i < lt; i++) {
        if (!read_e(iss, zt[i])) {
          std::cout << "ERR\n";
          goto next_line;
        }
      }
      for (uint32_t i = 0; i < lJ; i++) {
        if (!read_e(iss, zj[i])) {
          std::cout << "ERR\n";
          goto next_line;
        }
      }
      const uint32_t T = 1u << lt;
      uint32_t n_tap_slots = 0;
      if (!(iss >> n_tap_slots) || n_tap_slots > mi::MI_TAP_MAX_SLOTS) {
        std::cout << "ERR\n";
        continue;
      }
      mi::MIRequestConfig cfg{};
      cfg.tap_slots_policy = n_tap_slots;
      cfg.tap_slots.resize(n_tap_slots);
      for (uint32_t s = 0; s < n_tap_slots; s++) {
        uint32_t act = 0;
        if (!(iss >> act)) {
          std::cout << "ERR\n";
          goto next_line;
        }
        if (act == 0u) continue;
        uint32_t t_layer = 0, t_site = 0, t_rows = 0;
        if (!(iss >> t_layer >> t_site >> t_rows) || t_rows < 1u || t_rows > mi::MI_TAP_MAX_ROWS) {
          std::cout << "ERR\n";
          goto next_line;
        }
        mi::MITapSlot &ts = cfg.tap_slots[s];
        ts.active = true;
        ts.T = T;
        ts.t_start = 0u;
        ts.t_end = T;
        ts.C.resize(static_cast<size_t>(T) * static_cast<size_t>(t_rows), 0);
        uint64_t max_abs_c = 0;
        for (size_t k = 0; k < ts.C.size(); k++) {
          int64_t cv = 0;
          if (!(iss >> cv)) {
            std::cout << "ERR\n";
            goto next_line;
          }
          ts.C[k] = cv;
          const uint64_t mag = (cv >= 0) ? static_cast<uint64_t>(cv)
                                         : (static_cast<uint64_t>(-(cv + 1)) + 1ull);
          if (mag > max_abs_c) max_abs_c = mag;
        }
        // Pick smallest valid DENSE tap shape whose B_max covers max_abs_c.
        uint32_t tap_dim = 4096u, tap_mv = 32767u, tap_mw = 2047u;
        if (max_abs_c > mi::mi_tap_bmax(tap_dim, tap_mv, tap_mw)) {
          tap_dim = mi::MI_TAP_MAX_DIM;
          tap_mv = mi::MI_TAP_MAX_ABS_V;
          tap_mw = mi::MI_TAP_MAX_ABS_WIRE;
        }
        ts.basis.layer = t_layer;
        ts.basis.site_id = t_site;
        ts.basis.repr_kind = mi::MI_TAP_REPR_DENSE;
        ts.basis.site_dim = tap_dim;
        ts.basis.rows = t_rows;
        ts.basis.max_abs_v = tap_mv;
        ts.basis.max_abs_wire = tap_mw;
        ts.basis.row_kinds.assign(t_rows, mi::MI_TAP_ROW_PROBE);
        ts.basis.row_scales.assign(t_rows, 1.0f);
        ts.basis.V_tilde.assign(static_cast<size_t>(t_rows) * static_cast<size_t>(tap_dim), 0);
        ts.basis.digest = mi::mi_compute_tap_basis_digest(ts.basis);
        ts.C_digest = mi::mi_compute_tap_coords_digest(ts.C);
      }

      uint32_t n_steer_slots = 0;
      if (!(iss >> n_steer_slots) || n_steer_slots < 1u || n_steer_slots > mi::MI_STEER_MAX_SLOTS) {
        std::cout << "ERR\n";
        continue;
      }
      cfg.steer_slots_policy = n_steer_slots;
      cfg.steer_slots.resize(n_steer_slots);
      for (uint32_t s = 0; s < n_steer_slots; s++) {
        uint32_t act = 0;
        if (!(iss >> act)) {
          std::cout << "ERR\n";
          goto next_line;
        }
        if (act == 0u) continue;
        uint32_t s_layer, s_ws, s_rk, s_nnz, s_gm, s_fl, s_sts, s_sri, s_ts, s_te, s_sh, s_mw, s_mu;
        int64_t s_al_i64, s_thr;
        if (!(iss >> s_layer >> s_ws >> s_rk >> s_nnz >> s_gm >> s_fl >> s_sts >> s_sri
                  >> s_ts >> s_te >> s_al_i64 >> s_sh >> s_mw >> s_mu >> s_thr)) {
          std::cout << "ERR\n";
          goto next_line;
        }
        if (s_al_i64 < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
            s_al_i64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
          std::cout << "ERR\n";
          goto next_line;
        }
        mi::MISteerSlot &slot = cfg.steer_slots[s];
        slot.active = true;
        mi::MISteerSpec &sp = slot.spec;
        sp.layer = s_layer;
        sp.write_site_id = s_ws;
        sp.dim = dim;
        sp.repr_kind = s_rk;
        sp.nnz = s_nnz;
        sp.gate_mode = s_gm;
        sp.flags = s_fl;
        sp.src_tap_slot = s_sts;
        sp.src_row_idx = s_sri;
        sp.t_start = s_ts;
        sp.t_end = s_te;
        sp.alpha = static_cast<int32_t>(s_al_i64);
        sp.shift = s_sh;
        sp.max_abs_w = s_mw;
        sp.max_abs_u = s_mu;
        sp.threshold = s_thr;
        if (s_rk == mi::MI_STEER_REPR_DENSE) {
          sp.u.resize(dim, 0);
          for (uint32_t j = 0; j < dim; j++) {
            int32_t uv = 0;
            if (!(iss >> uv) || uv < std::numeric_limits<int16_t>::min() ||
                uv > std::numeric_limits<int16_t>::max()) {
              std::cout << "ERR\n";
              goto next_line;
            }
            sp.u[j] = static_cast<int16_t>(uv);
          }
        } else if (s_rk == mi::MI_STEER_REPR_SPARSE) {
          sp.indices.resize(s_nnz, 0);
          sp.values.resize(s_nnz, 0);
          for (uint32_t i = 0; i < s_nnz; i++) {
            if (!(iss >> sp.indices[i])) {
              std::cout << "ERR\n";
              goto next_line;
            }
          }
          for (uint32_t i = 0; i < s_nnz; i++) {
            int32_t uv = 0;
            if (!(iss >> uv) || uv < std::numeric_limits<int16_t>::min() ||
                uv > std::numeric_limits<int16_t>::max()) {
              std::cout << "ERR\n";
              goto next_line;
            }
            sp.values[i] = static_cast<int16_t>(uv);
          }
        } else {
          std::cout << "ERR\n";
          goto next_line;
        }
        sp.digest = mi::mi_compute_steer_digest(sp);
      }

      auto ew_full = mi::mi_eq_table_msb(zj);
      std::vector<blk::E> ew(ew_full.begin(), ew_full.begin() + dim);
      std::string reqH = "diff_check_site_delta";
      mi::BoundMIRequest bound = mi::bind_mi_request(std::move(cfg), reqH);
      print_e(mi::mi_steer_eval_site_delta_E(bound, target_layer, target_write_site, T, req_r, req_e, zt, ew));
      std::cout << '\n';
    } else if (cmd == "LOAD_TAP") {
      std::string path;
      uint32_t num_layers, expected_dim;
      iss >> path >> num_layers >> expected_dim;
      mi::MITapBasis b{};
      std::string err;
      bool ok = mi::mi_tap_basis_read(path, num_layers, expected_dim, b, err);
      if (!ok) {
        std::cout << "FAIL " << err << "\n";
      } else {
        std::cout << "OK " << b.layer << " " << b.site_id << " " << b.site_dim << " "
                  << b.rows << " " << b.max_abs_v << " " << b.max_abs_wire << " "
                  << b.repr_kind << "\n";
      }
    } else if (cmd == "LOAD_STEER") {
      std::string path;
      uint32_t num_layers, expected_dim, expected_T;
      iss >> path >> num_layers >> expected_dim >> expected_T;
      mi::MISteerSpec sp{};
      std::string err;
      bool ok = mi::mi_steer_spec_read(path, num_layers, expected_dim, expected_T, sp, err);
      if (!ok) {
        std::cout << "FAIL " << err << "\n";
      } else {
        std::cout << "OK " << sp.layer << " " << sp.write_site_id << " " << sp.dim << " "
                  << sp.repr_kind << " " << sp.nnz << " " << sp.gate_mode << " "
                  << sp.flags << " " << sp.src_tap_slot << " " << sp.src_row_idx << " "
                  << sp.t_start << " " << sp.t_end << " " << sp.alpha << " "
                  << sp.shift << " " << sp.max_abs_w << " " << sp.max_abs_u << " "
                  << sp.threshold << "\n";
      }
    } else {
      std::cout << "ERR\n";
    }
  next_line:;
  }
  return 0;
}
