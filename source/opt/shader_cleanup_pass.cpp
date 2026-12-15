// Copyright (c) 2026 The Khronos Group Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "source/opt/shader_cleanup_pass.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "source/latest_version_glsl_std_450_header.h"
#include "source/opt/block_merge_util.h"
#include "source/opt/constants.h"
#include "source/opt/dominator_analysis.h"
#include "source/opt/ir_builder.h"
#include "source/opt/struct_cfg_analysis.h"
#include "source/opt/type_manager.h"

namespace spvtools {
namespace opt {
namespace {

constexpr uint32_t kMaxSpeculativeAluInsts = 4;
constexpr int kMaxSubLoadForwardDistance = 20;
constexpr int kMaxWholeLoadHoistDistance = 24;
constexpr uint32_t kUndefShuffleIdx = 0xFFFFFFFFu;

bool IsIgnoredMetaUser(const Instruction* user) {
  if (!user) return true;
  if (user->IsDecoration()) return true;
  if (user->opcode() == spv::Op::OpName ||
      user->opcode() == spv::Op::OpMemberName) {
    return true;
  }
  return false;
}

bool HasVolatileMemoryAccess(const Instruction* load) {
  if (load->NumInOperands() >= 2) {
    uint32_t mask = load->GetSingleWordInOperand(1);
    if ((mask & static_cast<uint32_t>(spv::MemoryAccessMask::Volatile)) != 0) {
      return true;
    }
  }
  return false;
}

bool IsOpaqueHandleType(analysis::DefUseManager* def_use, uint32_t type_id) {
  Instruction* ty = def_use->GetDef(type_id);
  if (!ty) return false;
  switch (ty->opcode()) {
    case spv::Op::OpTypeImage:
    case spv::Op::OpTypeSampler:
    case spv::Op::OpTypeSampledImage:
      return true;
    default:
      return false;
  }
}

bool IsSelectSupportedType(analysis::DefUseManager* def_use, uint32_t type_id) {
  Instruction* ty = def_use->GetDef(type_id);
  if (!ty) return false;
  switch (ty->opcode()) {
    case spv::Op::OpTypeBool:
    case spv::Op::OpTypeInt:
    case spv::Op::OpTypeFloat:
      return true;
    case spv::Op::OpTypeVector: {
      Instruction* comp = def_use->GetDef(ty->GetSingleWordInOperand(0));
      if (!comp) return false;
      return comp->opcode() == spv::Op::OpTypeBool ||
             comp->opcode() == spv::Op::OpTypeInt ||
             comp->opcode() == spv::Op::OpTypeFloat;
    }
    default:
      return false;
  }
}

bool IsPureSpeculatableAlu(const Instruction* inst, uint32_t glsl_ext_id) {
  switch (inst->opcode()) {
    case spv::Op::OpFAdd:
    case spv::Op::OpFSub:
    case spv::Op::OpFMul:
    case spv::Op::OpFNegate:
    case spv::Op::OpVectorTimesScalar:
    case spv::Op::OpMatrixTimesScalar:
    case spv::Op::OpVectorTimesMatrix:
    case spv::Op::OpMatrixTimesVector:
    case spv::Op::OpDot:
    case spv::Op::OpIAdd:
    case spv::Op::OpISub:
    case spv::Op::OpIMul:
    case spv::Op::OpSNegate:
    case spv::Op::OpBitwiseAnd:
    case spv::Op::OpBitwiseOr:
    case spv::Op::OpBitwiseXor:
    case spv::Op::OpNot:
    case spv::Op::OpLogicalAnd:
    case spv::Op::OpLogicalOr:
    case spv::Op::OpLogicalNot:
    case spv::Op::OpLogicalEqual:
    case spv::Op::OpLogicalNotEqual:
    case spv::Op::OpFOrdEqual:
    case spv::Op::OpFUnordEqual:
    case spv::Op::OpFOrdNotEqual:
    case spv::Op::OpFUnordNotEqual:
    case spv::Op::OpFOrdLessThan:
    case spv::Op::OpFUnordLessThan:
    case spv::Op::OpFOrdGreaterThan:
    case spv::Op::OpFUnordGreaterThan:
    case spv::Op::OpFOrdLessThanEqual:
    case spv::Op::OpFUnordLessThanEqual:
    case spv::Op::OpFOrdGreaterThanEqual:
    case spv::Op::OpFUnordGreaterThanEqual:
    case spv::Op::OpIEqual:
    case spv::Op::OpINotEqual:
    case spv::Op::OpUGreaterThan:
    case spv::Op::OpSGreaterThan:
    case spv::Op::OpUGreaterThanEqual:
    case spv::Op::OpSGreaterThanEqual:
    case spv::Op::OpULessThan:
    case spv::Op::OpSLessThan:
    case spv::Op::OpULessThanEqual:
    case spv::Op::OpSLessThanEqual:
    case spv::Op::OpSelect:
    case spv::Op::OpCompositeConstruct:
    case spv::Op::OpCompositeExtract:
    case spv::Op::OpCompositeInsert:
    case spv::Op::OpVectorShuffle:
    case spv::Op::OpCopyObject:
      return true;
    case spv::Op::OpExtInst: {
      if (glsl_ext_id == 0 ||
          inst->GetSingleWordInOperand(0) != glsl_ext_id) {
        return false;
      }
      uint32_t ext_op = inst->GetSingleWordInOperand(1);
      switch (ext_op) {
        case GLSLstd450FAbs:
        case GLSLstd450SAbs:
        case GLSLstd450FSign:
        case GLSLstd450SSign:
        case GLSLstd450Floor:
        case GLSLstd450Ceil:
        case GLSLstd450Trunc:
        case GLSLstd450Fract:
        case GLSLstd450FMin:
        case GLSLstd450FMax:
        case GLSLstd450FClamp:
        case GLSLstd450NMin:
        case GLSLstd450NMax:
        case GLSLstd450NClamp:
        case GLSLstd450SMin:
        case GLSLstd450SMax:
        case GLSLstd450SClamp:
        case GLSLstd450UMin:
        case GLSLstd450UMax:
        case GLSLstd450UClamp:
        case GLSLstd450FMix:
        case GLSLstd450Fma:
          return true;
        default:
          return false;
      }
    }
    default:
      return false;
  }
}

bool IsEmptyTrampolineTo(const BasicBlock* blk, uint32_t sole_pred_id,
                         uint32_t target_id, const CFG* cfg) {
  if (!blk || blk->id() == target_id) return false;
  const auto& preds = cfg->preds(blk->id());
  if (preds.size() != 1 || preds[0] != sole_pred_id) return false;
  if (blk->GetMergeInst() != nullptr) return false;
  const Instruction* term = blk->terminator();
  if (!term || term->opcode() != spv::Op::OpBranch ||
      term->GetSingleWordInOperand(0) != target_id) {
    return false;
  }
  for (const Instruction& inst : *blk) {
    if (&inst == term) break;
    if (inst.opcode() == spv::Op::OpNop) continue;
    return false;
  }
  return true;
}

struct IndexStep {
  bool is_const;
  uint32_t val;  // constant integer value if is_const, else SSA id
  bool operator==(const IndexStep& o) const {
    return is_const == o.is_const && val == o.val;
  }
};

struct AccessPath {
  uint32_t base_var_id = 0;
  std::vector<IndexStep> steps;
  bool operator==(const AccessPath& o) const {
    return base_var_id == o.base_var_id && steps == o.steps;
  }
};

struct AccessPathHash {
  size_t operator()(const AccessPath& p) const {
    size_t h = 2166136261u;
    auto mix = [&h](uint32_t w) {
      h ^= w;
      h *= 16777619u;
    };
    mix(p.base_var_id);
    for (const auto& s : p.steps) {
      mix(s.is_const ? 1u : 0u);
      mix(s.val);
    }
    return h;
  }
};

bool ExtractConstIndex(IRContext* ctx, uint32_t id, uint32_t* out_val) {
  const analysis::Constant* c = ctx->get_constant_mgr()->FindDeclaredConstant(id);
  if (!c) return false;
  if (c->AsNullConstant()) {
    *out_val = 0;
    return true;
  }
  const analysis::IntConstant* ic = c->AsIntConstant();
  if (!ic) return false;
  const analysis::Integer* ity = ic->type()->AsInteger();
  if (!ity || ity->width() > 32) return false;
  if (ity->IsSigned()) {
    int32_t sv = ic->GetS32();
    if (sv < 0) return false;
    *out_val = static_cast<uint32_t>(sv);
    return true;
  }
  *out_val = ic->GetU32();
  return true;
}

bool BuildReadOnlyAccessPath(IRContext* ctx, Instruction* ptr_inst,
                             AccessPath* out_path,
                             std::vector<Instruction*>* chain_insts) {
  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
  analysis::DecorationManager* dec_mgr = ctx->get_decoration_mgr();

  std::vector<std::vector<IndexStep>> segments;
  Instruction* cur = ptr_inst;
  while (cur && (cur->opcode() == spv::Op::OpAccessChain ||
                 cur->opcode() == spv::Op::OpInBoundsAccessChain)) {
    if (chain_insts) chain_insts->push_back(cur);
    std::vector<IndexStep> seg;
    seg.reserve(cur->NumInOperands() - 1);
    for (uint32_t i = 1; i < cur->NumInOperands(); ++i) {
      uint32_t idx_id = cur->GetSingleWordInOperand(i);
      uint32_t cval = 0;
      if (ExtractConstIndex(ctx, idx_id, &cval)) {
        seg.push_back({true, cval});
      } else {
        seg.push_back({false, idx_id});
      }
    }
    segments.push_back(std::move(seg));
    cur = def_use->GetDef(cur->GetSingleWordInOperand(0));
  }

  if (!cur || cur->opcode() != spv::Op::OpVariable) return false;
  if (!cur->IsReadOnlyPointer()) return false;
  if (dec_mgr->HasDecoration(cur->result_id(), spv::Decoration::Volatile)) {
    return false;
  }

  out_path->base_var_id = cur->result_id();
  out_path->steps.clear();
  for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
    out_path->steps.insert(out_path->steps.end(), it->begin(), it->end());
  }

  // Verify no struct member along the path is decorated Volatile.
  Instruction* ptr_ty = def_use->GetDef(cur->type_id());
  if (!ptr_ty || ptr_ty->opcode() != spv::Op::OpTypePointer) return false;
  uint32_t cur_ty_id = ptr_ty->GetSingleWordInOperand(1);
  for (const auto& step : out_path->steps) {
    Instruction* ty = def_use->GetDef(cur_ty_id);
    if (!ty) return false;
    switch (ty->opcode()) {
      case spv::Op::OpTypeStruct:
        if (!step.is_const || step.val >= ty->NumInOperands()) return false;
        if (dec_mgr->HasDecoration(cur_ty_id, spv::Decoration::Volatile)) {
          return false;
        }
        // Check member decorations for Volatile.
        for (Instruction* d : dec_mgr->GetDecorationsFor(cur_ty_id, false)) {
          if (d->opcode() == spv::Op::OpMemberDecorate &&
              d->GetSingleWordInOperand(1) == step.val &&
              static_cast<spv::Decoration>(d->GetSingleWordInOperand(2)) ==
                  spv::Decoration::Volatile) {
            return false;
          }
        }
        cur_ty_id = ty->GetSingleWordInOperand(step.val);
        break;
      case spv::Op::OpTypeArray:
      case spv::Op::OpTypeRuntimeArray:
      case spv::Op::OpTypeMatrix:
      case spv::Op::OpTypeVector:
        cur_ty_id = ty->GetSingleWordInOperand(0);
        break;
      default:
        return false;
    }
  }
  return true;
}

uint32_t WalkCompositeType(analysis::DefUseManager* def_use, uint32_t type_id,
                           const std::vector<uint32_t>& indices) {
  uint32_t cur = type_id;
  for (uint32_t idx : indices) {
    Instruction* ty = def_use->GetDef(cur);
    if (!ty) return 0;
    switch (ty->opcode()) {
      case spv::Op::OpTypeStruct:
        if (idx >= ty->NumInOperands()) return 0;
        cur = ty->GetSingleWordInOperand(idx);
        break;
      case spv::Op::OpTypeArray:
      case spv::Op::OpTypeMatrix:
      case spv::Op::OpTypeVector:
        cur = ty->GetSingleWordInOperand(0);
        break;
      default:
        return 0;
    }
  }
  return cur;
}

bool IsBarrierOrControlSyncForHoist(const Instruction* inst) {
  switch (inst->opcode()) {
    case spv::Op::OpControlBarrier:
    case spv::Op::OpMemoryBarrier:
    case spv::Op::OpFunctionCall:
    case spv::Op::OpDemoteToHelperInvocation:
    case spv::Op::OpKill:
    case spv::Op::OpTerminateInvocation:
      return true;
    default:
      return false;
  }
}

bool IsReadOnlyImageSampleOrFetch(IRContext* ctx, const Instruction* inst) {
  switch (inst->opcode()) {
    case spv::Op::OpImageSampleImplicitLod:
    case spv::Op::OpImageSampleExplicitLod:
    case spv::Op::OpImageSampleDrefImplicitLod:
    case spv::Op::OpImageSampleDrefExplicitLod:
    case spv::Op::OpImageSampleProjImplicitLod:
    case spv::Op::OpImageSampleProjExplicitLod:
    case spv::Op::OpImageSampleProjDrefImplicitLod:
    case spv::Op::OpImageSampleProjDrefExplicitLod:
    case spv::Op::OpImageFetch:
    case spv::Op::OpImageGather:
    case spv::Op::OpImageDrefGather:
      break;
    default:
      return false;
  }
  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
  // Non-sparse check (sparse ops have different opcodes, also verify non-struct).
  Instruction* res_ty = def_use->GetDef(inst->type_id());
  if (!res_ty || res_ty->opcode() == spv::Op::OpTypeStruct) return false;

  Instruction* img_op = def_use->GetDef(inst->GetSingleWordInOperand(0));
  if (!img_op) return false;
  Instruction* img_ty = def_use->GetDef(img_op->type_id());
  if (!img_ty) return false;
  if (img_ty->opcode() == spv::Op::OpTypeSampledImage) {
    img_ty = def_use->GetDef(img_ty->GetSingleWordInOperand(0));
    if (!img_ty) return false;
  }
  if (img_ty->opcode() != spv::Op::OpTypeImage) return false;
  // Operand 5 of OpTypeImage is Sampled: 1 means compatible with sampling
  // (read-only sampled texture, never a writable storage image).
  if (img_ty->NumInOperands() <= 5 || img_ty->GetSingleWordInOperand(5) != 1) {
    return false;
  }
  return true;
}

bool ClearsImageSampleCache(const Instruction* inst) {
  switch (inst->opcode()) {
    case spv::Op::OpImageWrite:
    case spv::Op::OpFunctionCall:
    case spv::Op::OpMemoryBarrier:
    case spv::Op::OpControlBarrier:
    case spv::Op::OpDemoteToHelperInvocation:
    case spv::Op::OpKill:
    case spv::Op::OpTerminateInvocation:
      return true;
    default:
      return inst->IsAtomicOp();
  }
}

struct WordKey {
  static constexpr uint32_t kInlineCap = 12;
  uint32_t inline_words[kInlineCap];
  uint32_t len = 0;
  std::vector<uint32_t> extra;
  size_t hash_val = 0;

  inline void push(uint32_t w) {
    if (len < kInlineCap) {
      inline_words[len++] = w;
    } else {
      extra.push_back(w);
      ++len;
    }
  }

  inline void finish() {
    size_t h = 2166136261u;
    const uint32_t n_in = (len < kInlineCap) ? len : kInlineCap;
    for (uint32_t i = 0; i < n_in; ++i) {
      h ^= inline_words[i];
      h *= 16777619u;
    }
    for (uint32_t w : extra) {
      h ^= w;
      h *= 16777619u;
    }
    hash_val = h;
  }

  inline bool operator==(const WordKey& o) const {
    if (hash_val != o.hash_val || len != o.len) return false;
    const uint32_t n_in = (len < kInlineCap) ? len : kInlineCap;
    for (uint32_t i = 0; i < n_in; ++i) {
      if (inline_words[i] != o.inline_words[i]) return false;
    }
    return extra == o.extra;
  }
};

struct WordKeyHash {
  size_t operator()(const WordKey& k) const { return k.hash_val; }
};

bool GetFloatConstantValue(IRContext* ctx, uint32_t id, double* out_val,
                           uint32_t* out_f32_bits, bool* out_is_f32) {
  const analysis::Constant* c = ctx->get_constant_mgr()->FindDeclaredConstant(id);
  if (!c) return false;
  if (c->AsNullConstant()) {
    const analysis::Float* fty = c->type()->AsFloat();
    if (!fty) return false;
    *out_val = 0.0;
    if (out_f32_bits) *out_f32_bits = 0u;
    if (out_is_f32) *out_is_f32 = (fty->width() == 32);
    return true;
  }
  const analysis::FloatConstant* fc = c->AsFloatConstant();
  if (!fc) return false;
  const analysis::Float* fty = fc->type()->AsFloat();
  if (!fty) return false;
  if (fty->width() == 32) {
    float fv = fc->GetFloat();
    if (std::isnan(fv)) return false;
    *out_val = static_cast<double>(fv);
    if (out_f32_bits) *out_f32_bits = fc->words()[0];
    if (out_is_f32) *out_is_f32 = true;
    return true;
  }
  if (fty->width() == 64) {
    double dv = fc->GetDouble();
    if (std::isnan(dv)) return false;
    *out_val = dv;
    if (out_f32_bits) *out_f32_bits = 0u;
    if (out_is_f32) *out_is_f32 = false;
    return true;
  }
  return false;
}

bool GetFloatSplatConstantValue(IRContext* ctx, uint32_t id, double* out_val) {
  if (GetFloatConstantValue(ctx, id, out_val, nullptr, nullptr)) {
    return true;
  }
  const analysis::Constant* c =
      ctx->get_constant_mgr()->FindDeclaredConstant(id);
  if (!c) return false;
  const analysis::Vector* vty = c->type()->AsVector();
  if (!vty) return false;
  const analysis::Float* fty = vty->element_type()->AsFloat();
  if (!fty || (fty->width() != 32 && fty->width() != 64)) return false;
  if (c->AsNullConstant()) {
    *out_val = 0.0;
    return true;
  }
  const analysis::VectorConstant* vc = c->AsVectorConstant();
  if (!vc || vc->GetComponents().empty()) return false;
  bool first = true;
  double ref_val = 0.0;
  for (const analysis::Constant* elem : vc->GetComponents()) {
    double ev = 0.0;
    if (elem->AsNullConstant()) {
      ev = 0.0;
    } else if (const analysis::FloatConstant* fc = elem->AsFloatConstant()) {
      if (fty->width() == 32) {
        float fv = fc->GetFloat();
        if (std::isnan(fv)) return false;
        ev = static_cast<double>(fv);
      } else {
        double dv = fc->GetDouble();
        if (std::isnan(dv)) return false;
        ev = dv;
      }
    } else {
      return false;
    }
    if (first) {
      ref_val = ev;
      first = false;
    } else if (ev != ref_val) {
      return false;
    }
  }
  *out_val = ref_val;
  return !first;
}

uint32_t GetVectorLength(analysis::DefUseManager* def_use, uint32_t type_id) {
  Instruction* ty = def_use->GetDef(type_id);
  if (!ty || ty->opcode() != spv::Op::OpTypeVector) return 0;
  return ty->GetSingleWordInOperand(1);
}

uint32_t GetVectorElemType(analysis::DefUseManager* def_use, uint32_t type_id) {
  Instruction* ty = def_use->GetDef(type_id);
  if (!ty || ty->opcode() != spv::Op::OpTypeVector) return 0;
  return ty->GetSingleWordInOperand(0);
}

struct ResolvedLane {
  uint32_t src_id = 0;
  int32_t lane = -1;  // >= 0: vector lane; -1: scalar src_id; -2: undef
};

ResolvedLane ResolveVectorLane(IRContext* ctx, uint32_t vec_id, uint32_t lane,
                               int depth) {
  if (depth > 4) return {vec_id, static_cast<int32_t>(lane)};
  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
  Instruction* def = def_use->GetDef(vec_id);
  if (!def) return {vec_id, static_cast<int32_t>(lane)};

  if (def->opcode() == spv::Op::OpUndef) {
    return {0, -2};
  }
  if (def->opcode() == spv::Op::OpCopyObject) {
    return ResolveVectorLane(ctx, def->GetSingleWordInOperand(0), lane,
                             depth + 1);
  }
  if (def->opcode() == spv::Op::OpCompositeConstruct) {
    uint32_t offset = 0;
    for (uint32_t i = 0; i < def->NumInOperands(); ++i) {
      uint32_t cid = def->GetSingleWordInOperand(i);
      Instruction* cdef = def_use->GetDef(cid);
      if (!cdef) return {vec_id, static_cast<int32_t>(lane)};
      uint32_t w = GetVectorLength(def_use, cdef->type_id());
      if (w > 0) {
        if (lane < offset + w) {
          return ResolveVectorLane(ctx, cid, lane - offset, depth + 1);
        }
        offset += w;
      } else {
        if (lane == offset) {
          if (cdef->opcode() == spv::Op::OpCompositeExtract &&
              cdef->NumInOperands() == 2) {
            uint32_t sub_id = cdef->GetSingleWordInOperand(0);
            Instruction* sub_def = def_use->GetDef(sub_id);
            if (sub_def && GetVectorLength(def_use, sub_def->type_id()) > 0 &&
                GetVectorElemType(def_use, sub_def->type_id()) ==
                    cdef->type_id()) {
              return ResolveVectorLane(ctx, sub_id,
                                       cdef->GetSingleWordInOperand(1),
                                       depth + 1);
            }
          }
          if (cdef->opcode() == spv::Op::OpUndef) {
            return {0, -2};
          }
          return {cid, -1};
        }
        offset += 1;
      }
    }
    return {vec_id, static_cast<int32_t>(lane)};
  }
  if (def->opcode() == spv::Op::OpCompositeInsert &&
      def->NumInOperands() == 3) {
    uint32_t ins_idx = def->GetSingleWordInOperand(2);
    if (lane == ins_idx) {
      uint32_t obj_id = def->GetSingleWordInOperand(0);
      Instruction* odef = def_use->GetDef(obj_id);
      if (odef && odef->opcode() == spv::Op::OpCompositeExtract &&
          odef->NumInOperands() == 2) {
        uint32_t sub_id = odef->GetSingleWordInOperand(0);
        Instruction* sub_def = def_use->GetDef(sub_id);
        if (sub_def && GetVectorLength(def_use, sub_def->type_id()) > 0 &&
            GetVectorElemType(def_use, sub_def->type_id()) ==
                odef->type_id()) {
          return ResolveVectorLane(ctx, sub_id,
                                   odef->GetSingleWordInOperand(1), depth + 1);
        }
      }
      if (odef && odef->opcode() == spv::Op::OpUndef) return {0, -2};
      return {obj_id, -1};
    }
    return ResolveVectorLane(ctx, def->GetSingleWordInOperand(1), lane,
                             depth + 1);
  }
  if (def->opcode() == spv::Op::OpVectorShuffle) {
    uint32_t s_idx = def->GetSingleWordInOperand(2 + lane);
    if (s_idx == kUndefShuffleIdx) return {0, -2};
    uint32_t v0_id = def->GetSingleWordInOperand(0);
    Instruction* v0_def = def_use->GetDef(v0_id);
    if (!v0_def) return {vec_id, static_cast<int32_t>(lane)};
    uint32_t v0_len = GetVectorLength(def_use, v0_def->type_id());
    if (s_idx < v0_len) {
      return ResolveVectorLane(ctx, v0_id, s_idx, depth + 1);
    }
    return ResolveVectorLane(ctx, def->GetSingleWordInOperand(1),
                             s_idx - v0_len, depth + 1);
  }
  return {vec_id, static_cast<int32_t>(lane)};
}

bool TryGetExistingLaneScalar(IRContext* ctx, uint32_t vec_id, uint32_t lane,
                              uint32_t scalar_ty_id, uint32_t* out_id) {
  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
  ResolvedLane rl = ResolveVectorLane(ctx, vec_id, lane, 0);
  if (rl.lane == -1 && rl.src_id != 0) {
    Instruction* sdef = def_use->GetDef(rl.src_id);
    if (sdef && sdef->type_id() == scalar_ty_id) {
      *out_id = rl.src_id;
      return true;
    }
  }
  if (rl.lane >= 0 && rl.src_id != 0) {
    Instruction* vdef = def_use->GetDef(rl.src_id);
    if (vdef && vdef->opcode() == spv::Op::OpConstantComposite) {
      if (static_cast<uint32_t>(rl.lane) < vdef->NumInOperands()) {
        uint32_t cid = vdef->GetSingleWordInOperand(rl.lane);
        Instruction* cdef = def_use->GetDef(cid);
        if (cdef && cdef->type_id() == scalar_ty_id) {
          *out_id = cid;
          return true;
        }
      }
    }
  }
  return false;
}

bool IsSafePureForLocalDCE(IRContext* ctx, const Instruction* inst) {
  if (inst->result_id() == 0) return false;
  if (inst->IsCommonDebugInstr()) return false;
  switch (inst->opcode()) {
    case spv::Op::OpCopyObject:
    case spv::Op::OpCompositeExtract:
    case spv::Op::OpCompositeConstruct:
    case spv::Op::OpCompositeInsert:
    case spv::Op::OpVectorShuffle:
    case spv::Op::OpAccessChain:
    case spv::Op::OpInBoundsAccessChain:
    case spv::Op::OpSampledImage:
    case spv::Op::OpImage:
    case spv::Op::OpFAdd:
    case spv::Op::OpFSub:
    case spv::Op::OpFMul:
    case spv::Op::OpFDiv:
    case spv::Op::OpFNegate:
    case spv::Op::OpVectorTimesScalar:
    case spv::Op::OpMatrixTimesScalar:
    case spv::Op::OpVectorTimesMatrix:
    case spv::Op::OpMatrixTimesVector:
    case spv::Op::OpDot:
    case spv::Op::OpIAdd:
    case spv::Op::OpISub:
    case spv::Op::OpIMul:
    case spv::Op::OpSNegate:
    case spv::Op::OpBitwiseAnd:
    case spv::Op::OpBitwiseOr:
    case spv::Op::OpBitwiseXor:
    case spv::Op::OpNot:
    case spv::Op::OpLogicalAnd:
    case spv::Op::OpLogicalOr:
    case spv::Op::OpLogicalNot:
    case spv::Op::OpLogicalEqual:
    case spv::Op::OpLogicalNotEqual:
    case spv::Op::OpSelect:
      return true;
    case spv::Op::OpLoad: {
      if (HasVolatileMemoryAccess(inst)) return false;
      Instruction* base = inst->GetBaseAddress();
      return base && base->opcode() == spv::Op::OpVariable &&
             base->IsReadOnlyPointer();
    }
    default:
      return ctx->IsCombinatorInstruction(inst) && !inst->IsLoad() &&
             inst->opcode() != spv::Op::OpVariable &&
             inst->opcode() != spv::Op::OpPhi;
  }
}

bool HasNoValueUsers(analysis::DefUseManager* def_use, Instruction* inst) {
  bool has_value_user = false;
  def_use->WhileEachUser(inst, [&has_value_user](Instruction* user) {
    if (!IsIgnoredMetaUser(user)) {
      has_value_user = true;
      return false;
    }
    return true;
  });
  return !has_value_user;
}

}  // namespace

Pass::Status ShaderCleanupPass::Process() {
  bool modified = false;
  const bool is_shader =
      context()->get_feature_mgr()->HasCapability(spv::Capability::Shader);

  for (Function& func : *get_module()) {
    if (func.IsDeclaration() || func.begin() == func.end()) {
      continue;
    }

    auto has_multiple_blocks = [](Function* f) {
      auto it = f->begin();
      if (it == f->end()) return false;
      ++it;
      return it != f->end();
    };

    if (is_shader && has_multiple_blocks(&func)) {
      bool cfg_changed = false;
      if (SimplifyDegenerateSwitches(&func)) {
        cfg_changed = true;
        modified = true;
      }
      if (cfg_changed) {
        context()->InvalidateAnalysesExceptFor(
            IRContext::kAnalysisDefUse | IRContext::kAnalysisInstrToBlockMapping |
            IRContext::kAnalysisDecorations | IRContext::kAnalysisConstants |
            IRContext::kAnalysisTypes | IRContext::kAnalysisDebugInfo);
        if (MergeTrivialBlocks(&func)) {
          modified = true;
        }
        context()->InvalidateAnalysesExceptFor(
            IRContext::kAnalysisDefUse | IRContext::kAnalysisInstrToBlockMapping |
            IRContext::kAnalysisDecorations | IRContext::kAnalysisConstants |
            IRContext::kAnalysisTypes | IRContext::kAnalysisDebugInfo);
      }

      if (has_multiple_blocks(&func) && SpeculativeIfConvert(&func)) {
        modified = true;
        context()->InvalidateAnalysesExceptFor(
            IRContext::kAnalysisDefUse | IRContext::kAnalysisInstrToBlockMapping |
            IRContext::kAnalysisDecorations | IRContext::kAnalysisConstants |
            IRContext::kAnalysisTypes | IRContext::kAnalysisDebugInfo);
        if (MergeTrivialBlocks(&func)) {
          modified = true;
        }
        context()->InvalidateAnalysesExceptFor(
            IRContext::kAnalysisDefUse | IRContext::kAnalysisInstrToBlockMapping |
            IRContext::kAnalysisDecorations | IRContext::kAnalysisConstants |
            IRContext::kAnalysisTypes | IRContext::kAnalysisDebugInfo);
      }
    }

    if (ForwardReadOnlySubLoads(&func)) {
      modified = true;
    }

    bool img_cse_mod = EliminateSameBlockImageAndHandleCSE(&func);
    if (img_cse_mod) {
      modified = true;
    }

    for (int iter = 0; iter < 3; ++iter) {
      bool iter_mod = RunAlgebraicCleanups(&func);
      if (iter == 0) {
        iter_mod |= RunNegatedMulCSE(&func);
      }
      if (iter_mod) {
        modified = true;
        LocalPureDCE(&func);
      } else {
        break;
      }
    }

    if (LocalPureDCE(&func)) {
      modified = true;
    }

    if (context()->id_overflow()) {
      return Status::Failure;
    }
  }

  // Clean up any dead OpUndef left behind by composite/shuffle simplifications.
  if (modified) {
    analysis::DefUseManager* def_use = context()->get_def_use_mgr();
    std::vector<Instruction*> dead_undefs;
    for (Instruction& inst : context()->types_values()) {
      if (inst.opcode() == spv::Op::OpUndef && HasNoValueUsers(def_use, &inst)) {
        dead_undefs.push_back(&inst);
      }
    }
    for (Instruction* u : dead_undefs) {
      context()->KillInst(u);
    }
  }

  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

bool ShaderCleanupPass::MergeTrivialBlocks(Function* func) {
  bool modified = false;
  for (auto bi = func->begin(); bi != func->end();) {
    if (context()->IsReachable(*bi) &&
        blockmergeutil::CanMergeWithSuccessor(context(), &*bi)) {
      blockmergeutil::MergeWithSuccessor(context(), func, bi);
      modified = true;
    } else {
      ++bi;
    }
  }
  return modified;
}

bool ShaderCleanupPass::SimplifyDegenerateSwitches(Function* func) {
  bool modified = false;
  bool changed = true;

  while (changed) {
    changed = false;
    CFG* c = cfg();
    DominatorAnalysis* dom = context()->GetDominatorAnalysis(func);
    StructuredCFGAnalysis* scfg = context()->GetStructuredCFGAnalysis();
    analysis::DefUseManager* def_use = context()->get_def_use_mgr();

    BasicBlock* erase_trampoline = nullptr;

    for (BasicBlock& H : *func) {
      if (!context()->IsReachable(H)) continue;
      Instruction* h_merge = H.GetMergeInst();
      Instruction* h_term = H.terminator();
      if (!h_merge || h_merge->opcode() != spv::Op::OpSelectionMerge) continue;
      if (!h_term || h_term->opcode() != spv::Op::OpSwitch) continue;
      // Zero-case OpSwitch has strictly 2 in-operands: selector + default.
      if (h_term->NumInOperands() != 2) continue;

      uint32_t M_id = h_merge->GetSingleWordInOperand(0);
      uint32_t B_id = h_term->GetSingleWordInOperand(1);
      if (B_id == M_id || B_id == H.id()) continue;

      BasicBlock* B = context()->get_instr_block(B_id);
      BasicBlock* M = context()->get_instr_block(M_id);
      if (!B || !M) continue;

      const auto& b_preds = c->preds(B_id);
      if (b_preds.size() != 1 || b_preds[0] != H.id()) continue;
      if (B->begin() != B->end() && B->begin()->opcode() == spv::Op::OpPhi) {
        continue;
      }

      Instruction* b_merge = B->GetMergeInst();
      Instruction* b_term = B->terminator();
      if (!b_merge || b_merge->opcode() != spv::Op::OpSelectionMerge) continue;
      if (!b_term || b_term->opcode() != spv::Op::OpBranchConditional) continue;

      uint32_t K_id = b_merge->GetSingleWordInOperand(0);
      uint32_t T_id = b_term->GetSingleWordInOperand(1);
      uint32_t F_id = b_term->GetSingleWordInOperand(2);
      if (T_id == F_id || K_id == M_id) continue;
      if (T_id != K_id && F_id != K_id) continue;

      uint32_t A_id = (T_id == K_id) ? F_id : T_id;
      BasicBlock* K = context()->get_instr_block(K_id);
      BasicBlock* A = context()->get_instr_block(A_id);
      if (!K || !A) continue;

      // Verify B is not already an incoming block of M's phis.
      bool b_in_m_preds = false;
      for (uint32_t p : c->preds(M_id)) {
        if (p == B_id || p == H.id()) {
          b_in_m_preds = true;
          break;
        }
      }
      if (b_in_m_preds) continue;

      BasicBlock* trampoline = nullptr;
      BasicBlock* region_entry = nullptr;
      uint32_t expected_construct = 0;

      // Subcase 1: A is an empty trampoline to M, K is the continuation body.
      if (IsEmptyTrampolineTo(A, B_id, M_id, c) &&
          c->preds(K_id).size() == 1 && c->preds(K_id)[0] == B_id &&
          (K->begin() == K->end() || K->begin()->opcode() != spv::Op::OpPhi)) {
        trampoline = A;
        region_entry = K;
        expected_construct = H.id();
      }
      // Subcase 2: K is an empty trampoline to M, A is the conditional body.
      else if (IsEmptyTrampolineTo(K, B_id, M_id, c) &&
               c->preds(A_id).size() == 1 && c->preds(A_id)[0] == B_id &&
               (A->begin() == A->end() ||
                A->begin()->opcode() != spv::Op::OpPhi)) {
        trampoline = K;
        region_entry = A;
        expected_construct = B_id;
      } else {
        continue;
      }

      // Every predecessor of M other than trampoline must be dominated by
      // region_entry and must belong directly to expected_construct (not inside
      // any nested selection/loop construct that would become invalid when B
      // owns OpSelectionMerge %M).
      bool safe = true;
      bool has_other_pred = false;
      for (uint32_t p : c->preds(M_id)) {
        if (p == trampoline->id()) continue;
        has_other_pred = true;
        BasicBlock* p_bb = context()->get_instr_block(p);
        if (!p_bb || !dom->Dominates(region_entry, p_bb)) {
          safe = false;
          break;
        }
        if (scfg->ContainingConstruct(p) != expected_construct) {
          safe = false;
          break;
        }
      }
      if (!safe || !has_other_pred) continue;

      // Perform transformation:
      // 1. Replace H's OpSelectionMerge %M + OpSwitch %sel %B with OpBranch %B.
      std::unique_ptr<Instruction> new_branch(new Instruction(
          context(), spv::Op::OpBranch, 0, 0,
          {{SPV_OPERAND_TYPE_ID, {B_id}}}));
      Instruction* added_br = h_term->InsertBefore(std::move(new_branch));
      def_use->AnalyzeInstDefUse(added_br);
      context()->set_instr_block(added_br, &H);
      context()->KillInst(h_term);
      context()->KillInst(h_merge);

      // 2. Retarget B's OpSelectionMerge to %M and bypass trampoline -> %M.
      b_merge->SetInOperand(0, {M_id});
      context()->UpdateDefUse(b_merge);
      if (b_term->GetSingleWordInOperand(1) == trampoline->id()) {
        b_term->SetInOperand(1, {M_id});
      } else {
        b_term->SetInOperand(2, {M_id});
      }
      context()->UpdateDefUse(b_term);

      // 3. Update M's OpPhi incoming label from trampoline -> B.
      M->ForEachPhiInst([this, trampoline, B_id](Instruction* phi) {
        bool phi_mod = false;
        for (uint32_t i = 1; i < phi->NumInOperands(); i += 2) {
          if (phi->GetSingleWordInOperand(i) == trampoline->id()) {
            phi->SetInOperand(i, {B_id});
            phi_mod = true;
          }
        }
        if (phi_mod) {
          context()->UpdateDefUse(phi);
        }
      });

      erase_trampoline = trampoline;
      changed = true;
      modified = true;
      break;
    }

    if (erase_trampoline) {
      for (auto bi = func->begin(); bi != func->end(); ++bi) {
        if (&*bi == erase_trampoline) {
          bi->ForEachInst([this](Instruction* inst) { context()->KillInst(inst); });
          bi.Erase();
          break;
        }
      }
      context()->InvalidateAnalysesExceptFor(
          IRContext::kAnalysisDefUse | IRContext::kAnalysisInstrToBlockMapping |
          IRContext::kAnalysisDecorations | IRContext::kAnalysisConstants |
          IRContext::kAnalysisTypes | IRContext::kAnalysisDebugInfo);
    }
  }

  return modified;
}

bool ShaderCleanupPass::SpeculativeIfConvert(Function* func) {
  bool modified = false;
  uint32_t glsl_ext_id =
      context()->get_feature_mgr()->GetExtInstImportId_GLSLstd450();

  bool changed = true;
  while (changed) {
    changed = false;
    CFG* c = cfg();
    analysis::DefUseManager* def_use = context()->get_def_use_mgr();

    std::vector<BasicBlock*> blocks_to_erase;

    for (BasicBlock& H : *func) {
      if (!context()->IsReachable(H)) continue;
      Instruction* h_merge = H.GetMergeInst();
      Instruction* h_term = H.terminator();
      if (!h_merge || h_merge->opcode() != spv::Op::OpSelectionMerge) continue;
      if (static_cast<spv::SelectionControlMask>(
              h_merge->GetSingleWordInOperand(1)) ==
          spv::SelectionControlMask::DontFlatten) {
        continue;
      }
      if (!h_term || h_term->opcode() != spv::Op::OpBranchConditional) continue;

      uint32_t M_id = h_merge->GetSingleWordInOperand(0);
      uint32_t cond_id = h_term->GetSingleWordInOperand(0);
      uint32_t T_id = h_term->GetSingleWordInOperand(1);
      uint32_t F_id = h_term->GetSingleWordInOperand(2);
      if (T_id == F_id) continue;

      BasicBlock* M = context()->get_instr_block(M_id);
      BasicBlock* T = context()->get_instr_block(T_id);
      BasicBlock* F = context()->get_instr_block(F_id);
      if (!M || !T || !F) continue;

      // Require M to have strictly 2 predecessors matching the two arms.
      const auto& m_preds = c->preds(M_id);
      if (m_preds.size() != 2) continue;

      const bool has_t_block = (T_id != M_id);
      const bool has_f_block = (F_id != M_id);
      if (!has_t_block && !has_f_block) continue;

      uint32_t expected_pred_t = has_t_block ? T_id : H.id();
      uint32_t expected_pred_f = has_f_block ? F_id : H.id();
      if (!((m_preds[0] == expected_pred_t && m_preds[1] == expected_pred_f) ||
            (m_preds[0] == expected_pred_f && m_preds[1] == expected_pred_t))) {
        continue;
      }

      // Check side block(s): sole pred H, sole succ M, no merge, no phis,
      // <= kMaxSpeculativeAluInsts real instructions, all pure & non-trapping.
      uint32_t total_alu = 0;
      auto check_side = [&](BasicBlock* blk) -> bool {
        const auto& ps = c->preds(blk->id());
        if (ps.size() != 1 || ps[0] != H.id()) return false;
        if (blk->GetMergeInst() != nullptr) return false;
        Instruction* term = blk->terminator();
        if (!term || term->opcode() != spv::Op::OpBranch ||
            term->GetSingleWordInOperand(0) != M_id) {
          return false;
        }
        for (const Instruction& inst : *blk) {
          if (&inst == term) break;
          if (inst.opcode() == spv::Op::OpNop) continue;
          if (inst.IsCommonDebugInstr()) return false;
          if (inst.opcode() == spv::Op::OpPhi ||
              inst.opcode() == spv::Op::OpVariable) {
            return false;
          }
          if (!IsPureSpeculatableAlu(&inst, glsl_ext_id)) return false;
          // Ignore trivial OpCopyObject in the cost budget.
          if (inst.opcode() != spv::Op::OpCopyObject) {
            ++total_alu;
          }
        }
        return true;
      };

      if (has_t_block && !check_side(T)) continue;
      if (has_f_block && !check_side(F)) continue;
      if (total_alu == 0 || total_alu > kMaxSpeculativeAluInsts) continue;

      // Check all OpPhis in M are convertible to OpSelect and do not feed
      // another OpPhi in M.
      bool phis_ok = true;
      std::vector<Instruction*> phis;
      M->ForEachPhiInst([&](Instruction* phi) {
        if (phi->NumInOperands() != 4 ||
            !IsSelectSupportedType(def_use, phi->type_id())) {
          phis_ok = false;
          return;
        }
        bool feeds_same_block_phi = !def_use->WhileEachUser(
            phi, [this, M](Instruction* user) {
              return !(user->opcode() == spv::Op::OpPhi &&
                       context()->get_instr_block(user) == M);
            });
        if (feeds_same_block_phi) {
          phis_ok = false;
          return;
        }
        phis.push_back(phi);
      });
      if (!phis_ok) continue;

      // Hoist instructions from side block(s) into H before h_merge.
      auto hoist_side = [&](BasicBlock* blk) {
        Instruction* term = blk->terminator();
        std::vector<Instruction*> to_move;
        for (Instruction& inst : *blk) {
          if (&inst == term) break;
          if (inst.opcode() == spv::Op::OpNop) continue;
          to_move.push_back(&inst);
        }
        for (Instruction* inst : to_move) {
          inst->RemoveFromList();
          h_merge->InsertBefore(std::unique_ptr<Instruction>(inst));
          context()->set_instr_block(inst, &H);
        }
      };
      if (has_t_block) hoist_side(T);
      if (has_f_block) hoist_side(F);

      // Convert each OpPhi in M into OpSelect inserted in H before h_merge.
      InstructionBuilder builder(
          context(), h_merge,
          IRContext::kAnalysisDefUse | IRContext::kAnalysisInstrToBlockMapping);
      std::unordered_map<uint32_t, uint32_t> splatted_cond_by_width;
      bool select_failed = false;

      for (Instruction* phi : phis) {
        uint32_t inc0_val = phi->GetSingleWordInOperand(0);
        uint32_t inc0_blk = phi->GetSingleWordInOperand(1);
        uint32_t inc1_val = phi->GetSingleWordInOperand(2);

        uint32_t true_val =
            (inc0_blk == expected_pred_t) ? inc0_val : inc1_val;
        uint32_t false_val =
            (inc0_blk == expected_pred_t) ? inc1_val : inc0_val;

        uint32_t sel_cond = cond_id;
        // SPIR-V 1.4+ allows a scalar bool condition for vector OpSelect,
        // avoiding redundant bool-vector splat instructions.
        const bool allow_scalar_vec_select =
            context()->module()->version() >= 0x00010400u;
        analysis::Type* data_ty =
            context()->get_type_mgr()->GetType(phi->type_id());
        if (!allow_scalar_vec_select) {
          if (analysis::Vector* vec_ty = data_ty->AsVector()) {
            uint32_t w = vec_ty->element_count();
            auto it = splatted_cond_by_width.find(w);
            if (it != splatted_cond_by_width.end()) {
              sel_cond = it->second;
            } else {
              analysis::Bool bool_ty;
              analysis::Vector bool_vec_ty(&bool_ty, w);
              uint32_t bool_vec_id =
                  context()->get_type_mgr()->GetTypeInstruction(&bool_vec_ty);
              if (bool_vec_id == 0) {
                select_failed = true;
                break;
              }
              std::vector<uint32_t> ids(w, cond_id);
              Instruction* splat =
                  builder.AddCompositeConstruct(bool_vec_id, ids);
              if (!splat) {
                select_failed = true;
                break;
              }
              sel_cond = splat->result_id();
              splatted_cond_by_width[w] = sel_cond;
            }
          }
        }

        if (true_val == false_val) {
          context()->ReplaceAllUsesWith(phi->result_id(), true_val);
        } else {
          Instruction* sel =
              builder.AddSelect(phi->type_id(), sel_cond, true_val, false_val);
          if (!sel) {
            select_failed = true;
            break;
          }
          sel->UpdateDebugInfoFrom(phi);
          context()->get_decoration_mgr()->CloneDecorations(phi->result_id(),
                                                            sel->result_id());
          context()->ReplaceAllUsesWith(phi->result_id(), sel->result_id());
        }
      }
      if (select_failed) return modified;

      for (Instruction* phi : phis) {
        context()->KillInst(phi);
      }

      // Replace H's OpSelectionMerge + OpBranchConditional with OpBranch %M.
      std::unique_ptr<Instruction> new_branch(new Instruction(
          context(), spv::Op::OpBranch, 0, 0,
          {{SPV_OPERAND_TYPE_ID, {M_id}}}));
      Instruction* added_br = h_term->InsertBefore(std::move(new_branch));
      def_use->AnalyzeInstDefUse(added_br);
      context()->set_instr_block(added_br, &H);
      context()->KillInst(h_term);
      context()->KillInst(h_merge);

      if (has_t_block) blocks_to_erase.push_back(T);
      if (has_f_block) blocks_to_erase.push_back(F);

      changed = true;
      modified = true;
      break;
    }

    if (!blocks_to_erase.empty()) {
      for (BasicBlock* blk : blocks_to_erase) {
        for (auto bi = func->begin(); bi != func->end(); ++bi) {
          if (&*bi == blk) {
            bi->ForEachInst(
                [this](Instruction* inst) { context()->KillInst(inst); });
            bi.Erase();
            break;
          }
        }
      }
      context()->InvalidateAnalysesExceptFor(
          IRContext::kAnalysisDefUse | IRContext::kAnalysisInstrToBlockMapping |
          IRContext::kAnalysisDecorations | IRContext::kAnalysisConstants |
          IRContext::kAnalysisTypes | IRContext::kAnalysisDebugInfo);
    }
  }

  return modified;
}

bool ShaderCleanupPass::ForwardReadOnlySubLoads(Function* func) {
  bool modified = false;
  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  analysis::DecorationManager* dec_mgr = context()->get_decoration_mgr();

  // Pass 1 (intra-block short-range whole-load hoisting):
  // If a sub-load precedes a whole-composite load of the same read-only base
  // within kMaxWholeLoadHoistDistance instructions in the same block (with no
  // barrier/call/demote between them and all access-chain indices available),
  // hoist the whole-composite load right before the sub-load so Pass 2 forwards
  // the sub-load cleanly.
  for (BasicBlock& bb : *func) {
    struct LoadInfo {
      Instruction* load = nullptr;
      AccessPath path;
      std::vector<Instruction*> chain_insts;
      int pos = 0;
      int barrier_epoch = 0;
    };
    std::vector<LoadInfo> loads;
    std::unordered_map<uint32_t, int> def_pos;

    int pos = 0;
    int epoch = 0;
    for (Instruction& inst : bb) {
      if (inst.result_id() != 0) def_pos[inst.result_id()] = pos;
      if (IsBarrierOrControlSyncForHoist(&inst)) ++epoch;
      if (inst.opcode() == spv::Op::OpLoad && !HasVolatileMemoryAccess(&inst) &&
          !IsOpaqueHandleType(def_use, inst.type_id())) {
        Instruction* ptr = def_use->GetDef(inst.GetSingleWordInOperand(0));
        LoadInfo info;
        info.load = &inst;
        info.pos = pos;
        info.barrier_epoch = epoch;
        if (BuildReadOnlyAccessPath(context(), ptr, &info.path,
                                    &info.chain_insts)) {
          loads.push_back(std::move(info));
        }
      }
      ++pos;
    }

    // Track first sub-load position per candidate parent path.
    std::unordered_map<AccessPath, size_t, AccessPathHash> first_sub_idx;
    for (size_t i = 0; i < loads.size(); ++i) {
      const auto& li = loads[i];
      if (li.path.steps.empty()) continue;
      // Record every proper prefix with all-constant suffix.
      AccessPath prefix;
      prefix.base_var_id = li.path.base_var_id;
      for (size_t k = li.path.steps.size(); k > 0; --k) {
        if (!li.path.steps[k - 1].is_const) break;
        prefix.steps.assign(li.path.steps.begin(),
                            li.path.steps.begin() + (k - 1));
        if (first_sub_idx.find(prefix) == first_sub_idx.end()) {
          first_sub_idx[prefix] = i;
        }
      }
    }

    std::unordered_set<Instruction*> hoisted;
    for (size_t j = 0; j < loads.size(); ++j) {
      const auto& whole = loads[j];
      auto it = first_sub_idx.find(whole.path);
      if (it == first_sub_idx.end()) continue;
      size_t sub_idx = it->second;
      if (sub_idx >= j) continue;
      const auto& sub = loads[sub_idx];
      if (whole.barrier_epoch != sub.barrier_epoch) continue;
      if (whole.pos - sub.pos > kMaxWholeLoadHoistDistance) continue;
      if (hoisted.count(whole.load)) continue;

      // Verify all non-chain operands of whole's access chains (if defined in
      // this block) precede sub.pos.
      std::vector<Instruction*> same_blk_chains;
      bool can_hoist = true;
      for (auto cit = whole.chain_insts.rbegin();
           cit != whole.chain_insts.rend(); ++cit) {
        Instruction* ch = *cit;
        if (context()->get_instr_block(ch) != &bb) continue;
        auto pit = def_pos.find(ch->result_id());
        if (pit != def_pos.end() && pit->second > sub.pos) {
          for (uint32_t op_i = 1; op_i < ch->NumInOperands(); ++op_i) {
            uint32_t idx_id = ch->GetSingleWordInOperand(op_i);
            auto dit = def_pos.find(idx_id);
            if (dit != def_pos.end() && dit->second >= sub.pos) {
              can_hoist = false;
              break;
            }
          }
          if (!can_hoist) break;
          same_blk_chains.push_back(ch);
        }
      }
      if (!can_hoist) continue;

      // Move same-block access chains (in outer-to-inner order) and whole load
      // right before sub.load.
      for (Instruction* ch : same_blk_chains) {
        ch->RemoveFromList();
        sub.load->InsertBefore(std::unique_ptr<Instruction>(ch));
        def_pos[ch->result_id()] = sub.pos - 1;
      }
      whole.load->RemoveFromList();
      sub.load->InsertBefore(std::unique_ptr<Instruction>(whole.load));
      def_pos[whole.load->result_id()] = sub.pos - 1;
      hoisted.insert(whole.load);
      modified = true;
    }
  }

  // Pass 2 (dominator-tree scoped sub-element load forwarding):
  DominatorTree& dom_tree =
      context()->GetDominatorAnalysis(func)->GetDomTree();

  struct DomLoad {
    Instruction* load;
    BasicBlock* bb;
    int pos_in_bb;
    int last_use_pos_in_bb;  // INT_MAX if used outside bb
  };
  std::unordered_map<AccessPath, DomLoad, AccessPathHash> active_loads;
  std::vector<std::pair<AccessPath, bool>> undo_log;

  struct Frame {
    DominatorTreeNode* node;
    size_t child_idx;
    size_t undo_mark;
    bool visited;
  };
  std::vector<Frame> stack;
  stack.push_back({dom_tree.GetRoot(), 0, 0, false});

  while (!stack.empty()) {
    Frame& f = stack.back();
    if (!f.visited) {
      f.visited = true;
      f.undo_mark = undo_log.size();
      BasicBlock* bb = f.node->bb_;
      if (bb && bb->id() != 0) {
        // Compute local instruction positions & last-use positions in bb.
        std::unordered_map<uint32_t, int> inst_pos;
        int cur_pos = 0;
        for (Instruction& inst : *bb) {
          if (inst.result_id() != 0) inst_pos[inst.result_id()] = cur_pos;
          ++cur_pos;
        }
        auto get_last_use_pos = [&](Instruction* def_inst) -> int {
          int last_p = -1;
          def_use->WhileEachUser(def_inst, [&](Instruction* user) {
            if (IsIgnoredMetaUser(user)) return true;
            BasicBlock* ubb = context()->get_instr_block(user);
            if (ubb != bb) {
              last_p = std::numeric_limits<int>::max();
              return false;
            }
            if (user->result_id() != 0) {
              auto it = inst_pos.find(user->result_id());
              if (it != inst_pos.end() && it->second > last_p) {
                last_p = it->second;
              }
            } else {
              // Terminator or OpStore in this block — scan position lazily:
              // conservative upper bound = cur_pos.
              last_p = cur_pos;
            }
            return true;
          });
          return last_p;
        };

        std::vector<Instruction*> block_insts;
        for (Instruction& inst : *bb) block_insts.push_back(&inst);

        int idx_in_bb = 0;
        for (Instruction* inst : block_insts) {
          int my_pos = idx_in_bb++;
          if (inst->opcode() != spv::Op::OpLoad ||
              HasVolatileMemoryAccess(inst) ||
              IsOpaqueHandleType(def_use, inst->type_id())) {
            continue;
          }
          Instruction* ptr = def_use->GetDef(inst->GetSingleWordInOperand(0));
          AccessPath path;
          if (!BuildReadOnlyAccessPath(context(), ptr, &path, nullptr)) {
            continue;
          }

          // Search for a dominating parent load whose path is a strict prefix
          // of `path` with all-constant suffix indices.
          bool forwarded = false;
          if (!path.steps.empty()) {
            std::vector<uint32_t> suffix_rev;
            AccessPath prefix;
            prefix.base_var_id = path.base_var_id;
            for (size_t k = path.steps.size(); k > 0; --k) {
              if (!path.steps[k - 1].is_const) break;
              suffix_rev.push_back(path.steps[k - 1].val);
              prefix.steps.assign(path.steps.begin(),
                                  path.steps.begin() + (k - 1));
              auto pit = active_loads.find(prefix);
              if (pit == active_loads.end()) continue;

              const DomLoad& parent = pit->second;
              std::vector<uint32_t> suffix(suffix_rev.rbegin(),
                                           suffix_rev.rend());
              if (WalkCompositeType(def_use, parent.load->type_id(), suffix) !=
                  inst->type_id()) {
                continue;
              }
              // Never substitute a RelaxedPrecision parent load into a
              // full-precision child load.
              if (dec_mgr->HasDecoration(parent.load->result_id(),
                                         spv::Decoration::RelaxedPrecision) &&
                  !dec_mgr->HasDecoration(inst->result_id(),
                                          spv::Decoration::RelaxedPrecision)) {
                continue;
              }

              // Register-pressure guard:
              // - Always forward if parent is already live at `inst` (same
              //   block with last_use >= my_pos, or cross-block with parent
              //   used at/after `inst` in this block).
              // - Also forward within same block if short distance, placing
              //   OpCompositeExtract right after parent so the whole composite
              //   dies early and only the extracted sub-element stays live.
              bool parent_already_live = false;
              bool place_after_parent = false;
              if (parent.bb == bb) {
                if (parent.last_use_pos_in_bb >= my_pos) {
                  parent_already_live = true;
                } else if (my_pos - parent.pos_in_bb <=
                           kMaxSubLoadForwardDistance) {
                  place_after_parent = true;
                }
              } else {
                // Cross-block: check if parent is already used in `bb` at/after
                // my_pos or in a block strictly dominated by `bb`.
                def_use->WhileEachUser(parent.load, [&](Instruction* u) {
                  if (IsIgnoredMetaUser(u)) return true;
                  BasicBlock* ubb = context()->get_instr_block(u);
                  if (!ubb) return true;
                  if (ubb == bb) {
                    auto uit = inst_pos.find(u->result_id());
                    if (uit == inst_pos.end() || uit->second >= my_pos) {
                      parent_already_live = true;
                      return false;
                    }
                  } else if (dom_tree.Dominates(bb, ubb)) {
                    parent_already_live = true;
                    return false;
                  }
                  return true;
                });
              }

              if (!parent_already_live && !place_after_parent) {
                continue;
              }

              // Mutate `inst` in-place to OpCompositeExtract %T parent suffix...
              Instruction::OperandList ops;
              ops.reserve(1 + suffix.size());
              ops.push_back(
                  {SPV_OPERAND_TYPE_ID, {parent.load->result_id()}});
              for (uint32_t s : suffix) {
                ops.push_back({SPV_OPERAND_TYPE_LITERAL_INTEGER, {s}});
              }
              inst->SetOpcode(spv::Op::OpCompositeExtract);
              inst->SetInOperands(std::move(ops));
              context()->UpdateDefUse(inst);

              if (place_after_parent && parent.load->NextNode() != inst &&
                  parent.load->NextNode() != nullptr) {
                inst->RemoveFromList();
                parent.load->NextNode()->InsertBefore(
                    std::unique_ptr<Instruction>(inst));
                context()->set_instr_block(inst, parent.bb);
              }

              forwarded = true;
              modified = true;
              break;
            }
          }

          if (!forwarded) {
            // Register this load as an active dominating load if it is a
            // composite type (vector/matrix/struct/array).
            Instruction* res_ty = def_use->GetDef(inst->type_id());
            if (res_ty &&
                (res_ty->opcode() == spv::Op::OpTypeVector ||
                 res_ty->opcode() == spv::Op::OpTypeMatrix ||
                 res_ty->opcode() == spv::Op::OpTypeStruct ||
                 res_ty->opcode() == spv::Op::OpTypeArray)) {
              auto existing = active_loads.find(path);
              if (existing == active_loads.end()) {
                DomLoad dl{inst, bb, my_pos, get_last_use_pos(inst)};
                active_loads.emplace(path, dl);
                undo_log.emplace_back(std::move(path), false);
              }
            }
          }
        }
      }
    }

    const auto& children = f.node->children_;
    if (f.child_idx < children.size()) {
      stack.push_back({children[f.child_idx++], 0, 0, false});
    } else {
      while (undo_log.size() > f.undo_mark) {
        active_loads.erase(undo_log.back().first);
        undo_log.pop_back();
      }
      stack.pop_back();
    }
  }

  return modified;
}

bool ShaderCleanupPass::EliminateSameBlockImageAndHandleCSE(Function* func) {
  bool modified = false;
  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  analysis::DecorationManager* dec_mgr = context()->get_decoration_mgr();

  std::unordered_map<WordKey, uint32_t, WordKeyHash> uc_load_map;
  std::unordered_map<WordKey, uint32_t, WordKeyHash> sampled_img_map;
  std::unordered_map<WordKey, uint32_t, WordKeyHash> image_op_map;
  std::unordered_map<WordKey, uint32_t, WordKeyHash> image_sample_map;

  for (BasicBlock& bb : *func) {
    uc_load_map.clear();
    sampled_img_map.clear();
    image_op_map.clear();
    image_sample_map.clear();

    std::vector<Instruction*> to_kill;

    for (Instruction& inst : bb) {
      if (ClearsImageSampleCache(&inst)) {
        image_sample_map.clear();
        continue;
      }
      if (inst.result_id() == 0) continue;

      if (inst.opcode() == spv::Op::OpLoad &&
          !HasVolatileMemoryAccess(&inst) &&
          IsOpaqueHandleType(def_use, inst.type_id())) {
        Instruction* base = inst.GetBaseAddress();
        if (!base || base->opcode() != spv::Op::OpVariable ||
            static_cast<spv::StorageClass>(base->GetSingleWordInOperand(0)) !=
                spv::StorageClass::UniformConstant) {
          continue;
        }
        WordKey key;
        key.push(inst.type_id());
        for (uint32_t i = 0; i < inst.NumInOperands(); ++i) {
          for (uint32_t w : inst.GetInOperand(i).words) key.push(w);
        }
        key.finish();
        auto it = uc_load_map.find(key);
        if (it != uc_load_map.end() &&
            dec_mgr->HaveTheSameDecorations(inst.result_id(), it->second)) {
          context()->ReplaceAllUsesWith(inst.result_id(), it->second);
          to_kill.push_back(&inst);
          modified = true;
        } else if (it == uc_load_map.end()) {
          uc_load_map.emplace(std::move(key), inst.result_id());
        }
        continue;
      }

      if (inst.opcode() == spv::Op::OpSampledImage) {
        WordKey key;
        key.push(inst.type_id());
        key.push(inst.GetSingleWordInOperand(0));
        key.push(inst.GetSingleWordInOperand(1));
        key.finish();
        auto it = sampled_img_map.find(key);
        if (it != sampled_img_map.end() &&
            dec_mgr->HaveTheSameDecorations(inst.result_id(), it->second)) {
          context()->ReplaceAllUsesWith(inst.result_id(), it->second);
          to_kill.push_back(&inst);
          modified = true;
        } else if (it == sampled_img_map.end()) {
          sampled_img_map.emplace(std::move(key), inst.result_id());
        }
        continue;
      }

      if (inst.opcode() == spv::Op::OpImage) {
        WordKey key;
        key.push(inst.type_id());
        key.push(inst.GetSingleWordInOperand(0));
        key.finish();
        auto it = image_op_map.find(key);
        if (it != image_op_map.end() &&
            dec_mgr->HaveTheSameDecorations(inst.result_id(), it->second)) {
          context()->ReplaceAllUsesWith(inst.result_id(), it->second);
          to_kill.push_back(&inst);
          modified = true;
        } else if (it == image_op_map.end()) {
          image_op_map.emplace(std::move(key), inst.result_id());
        }
        continue;
      }

      if (IsReadOnlyImageSampleOrFetch(context(), &inst)) {
        WordKey key;
        key.push(static_cast<uint32_t>(inst.opcode()));
        key.push(inst.type_id());
        for (uint32_t i = 0; i < inst.NumInOperands(); ++i) {
          const Operand& op = inst.GetInOperand(i);
          key.push(static_cast<uint32_t>(op.type));
          key.push(static_cast<uint32_t>(op.words.size()));
          for (uint32_t w : op.words) key.push(w);
        }
        key.finish();
        auto it = image_sample_map.find(key);
        if (it != image_sample_map.end() &&
            dec_mgr->HaveTheSameDecorations(inst.result_id(), it->second)) {
          context()->ReplaceAllUsesWith(inst.result_id(), it->second);
          to_kill.push_back(&inst);
          modified = true;
        } else if (it == image_sample_map.end()) {
          image_sample_map.emplace(std::move(key), inst.result_id());
        }
        continue;
      }

      // Also CSE pure scalar/vector combinator ops (extracts, arithmetic)
      // within the same basic block that become identical after image sample
      // or sub-load deduplication.
      if (inst.opcode() == spv::Op::OpCompositeExtract ||
          inst.opcode() == spv::Op::OpFMul ||
          inst.opcode() == spv::Op::OpFAdd ||
          inst.opcode() == spv::Op::OpFSub ||
          inst.opcode() == spv::Op::OpVectorShuffle) {
        WordKey key;
        key.push(static_cast<uint32_t>(inst.opcode()));
        key.push(inst.type_id());
        if (spvOpcodeIsCommutativeBinaryOperator(inst.opcode()) &&
            inst.NumInOperands() == 2) {
          uint32_t a = inst.GetSingleWordInOperand(0);
          uint32_t b = inst.GetSingleWordInOperand(1);
          if (a > b) std::swap(a, b);
          key.push(a);
          key.push(b);
        } else {
          for (uint32_t i = 0; i < inst.NumInOperands(); ++i) {
            const Operand& op = inst.GetInOperand(i);
            key.push(static_cast<uint32_t>(op.type));
            for (uint32_t w : op.words) key.push(w);
          }
        }
        key.finish();
        auto it = image_sample_map.find(key);
        if (it != image_sample_map.end() &&
            dec_mgr->HaveTheSameDecorations(inst.result_id(), it->second)) {
          context()->ReplaceAllUsesWith(inst.result_id(), it->second);
          to_kill.push_back(&inst);
          modified = true;
        } else if (it == image_sample_map.end()) {
          image_sample_map.emplace(std::move(key), inst.result_id());
        }
      }
    }

    for (Instruction* dead : to_kill) {
      context()->KillInst(dead);
    }
  }

  return modified;
}

bool ShaderCleanupPass::RunAlgebraicCleanups(Function* func) {
  bool modified = false;
  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  analysis::DecorationManager* dec_mgr = context()->get_decoration_mgr();
  uint32_t glsl_ext_id =
      context()->get_feature_mgr()->GetExtInstImportId_GLSLstd450();

  for (BasicBlock& bb : *func) {
    std::vector<Instruction*> insts;
    for (Instruction& inst : bb) insts.push_back(&inst);

    std::vector<Instruction*> to_kill;

    for (Instruction* inst : insts) {
      if (inst->opcode() == spv::Op::OpNop) continue;

      // E1: Trivial decoration-preserving OpCopyObject propagation.
      if (inst->opcode() == spv::Op::OpCopyObject) {
        uint32_t src_id = inst->GetSingleWordInOperand(0);
        Instruction* src = def_use->GetDef(src_id);
        if (src &&
            src->opcode() != spv::Op::OpSampledImage &&
            src->opcode() != spv::Op::OpImage &&
            dec_mgr->HaveTheSameDecorations(inst->result_id(), src_id)) {
          context()->ReplaceAllUsesWith(inst->result_id(), src_id);
          to_kill.push_back(inst);
          modified = true;
        }
        continue;
      }

      // E1b: On SPIR-V 1.4+, collapse splatted bool-vector condition on
      // OpSelect to the underlying scalar bool.
      if (inst->opcode() == spv::Op::OpSelect &&
          context()->module()->version() >= 0x00010400u) {
        uint32_t cid = inst->GetSingleWordInOperand(0);
        Instruction* cdef = def_use->GetDef(cid);
        if (cdef && cdef->opcode() == spv::Op::OpCompositeConstruct &&
            cdef->NumInOperands() >= 2) {
          uint32_t first = cdef->GetSingleWordInOperand(0);
          Instruction* fdef = def_use->GetDef(first);
          Instruction* fty = fdef ? def_use->GetDef(fdef->type_id()) : nullptr;
          if (fty && fty->opcode() == spv::Op::OpTypeBool) {
            bool all_same = true;
            for (uint32_t i = 1; i < cdef->NumInOperands(); ++i) {
              if (cdef->GetSingleWordInOperand(i) != first) {
                all_same = false;
                break;
              }
            }
            if (all_same) {
              inst->SetInOperand(0, {first});
              context()->UpdateDefUse(inst);
              modified = true;
              continue;
            }
          }
        }
      }

      // E2: OpVectorTimesScalar by exact +1.0 or -1.0.
      if (inst->opcode() == spv::Op::OpVectorTimesScalar &&
          inst->IsFloatingPointFoldingAllowed()) {
        double val = 0.0;
        if (GetFloatConstantValue(context(), inst->GetSingleWordInOperand(1),
                                  &val, nullptr, nullptr)) {
          uint32_t vec_id = inst->GetSingleWordInOperand(0);
          if (val == 1.0) {
            if (dec_mgr->HaveTheSameDecorations(inst->result_id(), vec_id)) {
              context()->ReplaceAllUsesWith(inst->result_id(), vec_id);
              to_kill.push_back(inst);
              modified = true;
              continue;
            }
          } else if (val == -1.0) {
            inst->SetOpcode(spv::Op::OpFNegate);
            inst->SetInOperands({{SPV_OPERAND_TYPE_ID, {vec_id}}});
            context()->UpdateDefUse(inst);
            modified = true;
            continue;
          }
        }
      }

      // E3: OpCompositeConstruct vector packing (core SPIR-V 1.0).
      // Replace contiguous scalar extracts (0, 1, ..., K-1) covering all lanes
      // of a K-wide vector %src with %src directly.
      if (inst->opcode() == spv::Op::OpCompositeConstruct) {
        uint32_t res_len = GetVectorLength(def_use, inst->type_id());
        if (res_len >= 3) {
          uint32_t elem_ty = GetVectorElemType(def_use, inst->type_id());
          Instruction::OperandList new_ops;
          bool packed = false;
          uint32_t num_ops = inst->NumInOperands();
          uint32_t i = 0;
          while (i < num_ops) {
            uint32_t op_id = inst->GetSingleWordInOperand(i);
            Instruction* op_def = def_use->GetDef(op_id);
            bool matched_run = false;
            if (op_def && op_def->opcode() == spv::Op::OpCompositeExtract &&
                op_def->NumInOperands() == 2 &&
                op_def->GetSingleWordInOperand(1) == 0) {
              uint32_t src_id = op_def->GetSingleWordInOperand(0);
              Instruction* src_def = def_use->GetDef(src_id);
              uint32_t src_len =
                  src_def ? GetVectorLength(def_use, src_def->type_id()) : 0;
              if (src_len >= 2 && src_len <= res_len &&
                  i + src_len <= num_ops &&
                  GetVectorElemType(def_use, src_def->type_id()) == elem_ty &&
                  dec_mgr->HaveTheSameDecorations(op_id, src_id)) {
                bool all_match = true;
                for (uint32_t k = 1; k < src_len; ++k) {
                  uint32_t kid = inst->GetSingleWordInOperand(i + k);
                  Instruction* kdef = def_use->GetDef(kid);
                  if (!kdef ||
                      kdef->opcode() != spv::Op::OpCompositeExtract ||
                      kdef->NumInOperands() != 2 ||
                      kdef->GetSingleWordInOperand(0) != src_id ||
                      kdef->GetSingleWordInOperand(1) != k ||
                      !dec_mgr->HaveTheSameDecorations(kid, src_id)) {
                    all_match = false;
                    break;
                  }
                }
                if (all_match) {
                  new_ops.push_back({SPV_OPERAND_TYPE_ID, {src_id}});
                  i += src_len;
                  matched_run = true;
                  packed = true;
                }
              }
            }
            if (!matched_run) {
              new_ops.push_back(inst->GetInOperand(i));
              ++i;
            }
          }
          if (packed) {
            if (new_ops.size() == 1 &&
                def_use->GetDef(new_ops[0].words[0])->type_id() ==
                    inst->type_id() &&
                dec_mgr->HaveTheSameDecorations(inst->result_id(),
                                                new_ops[0].words[0])) {
              context()->ReplaceAllUsesWith(inst->result_id(),
                                            new_ops[0].words[0]);
              to_kill.push_back(inst);
            } else {
              inst->SetInOperands(std::move(new_ops));
              context()->UpdateDefUse(inst);
            }
            modified = true;
            continue;
          }
        }
      }

      // E4: OpVectorShuffle identity & forwarding through composite ops.
      if (inst->opcode() == spv::Op::OpVectorShuffle) {
        uint32_t out_len = GetVectorLength(def_use, inst->type_id());
        uint32_t elem_ty = GetVectorElemType(def_use, inst->type_id());
        uint32_t orig_v0 = inst->GetSingleWordInOperand(0);
        uint32_t orig_v1 = inst->GetSingleWordInOperand(1);
        Instruction* v0_def = def_use->GetDef(orig_v0);
        uint32_t orig_v0_len =
            v0_def ? GetVectorLength(def_use, v0_def->type_id()) : 0;

        if (out_len > 0 && orig_v0_len > 0) {
          ResolvedLane lanes[4];
          bool all_vector_or_undef = true;
          for (uint32_t j = 0; j < out_len; ++j) {
            uint32_t idx = inst->GetSingleWordInOperand(2 + j);
            if (idx == kUndefShuffleIdx) {
              lanes[j] = {0, -2};
            } else if (idx < orig_v0_len) {
              lanes[j] = ResolveVectorLane(context(), orig_v0, idx, 0);
            } else {
              lanes[j] =
                  ResolveVectorLane(context(), orig_v1, idx - orig_v0_len, 0);
            }
            if (lanes[j].lane == -1) {
              all_vector_or_undef = false;
            }
          }

          if (all_vector_or_undef) {
            // Check Case 1: Identity to a single source vector S.
            uint32_t single_s = 0;
            bool is_identity = true;
            for (uint32_t j = 0; j < out_len; ++j) {
              if (lanes[j].lane != static_cast<int32_t>(j)) {
                is_identity = false;
                break;
              }
              if (single_s == 0) {
                single_s = lanes[j].src_id;
              } else if (single_s != lanes[j].src_id) {
                is_identity = false;
                break;
              }
            }
            if (is_identity && single_s != 0) {
              Instruction* sdef = def_use->GetDef(single_s);
              if (sdef && sdef->type_id() == inst->type_id() &&
                  dec_mgr->HaveTheSameDecorations(inst->result_id(),
                                                  single_s)) {
                context()->ReplaceAllUsesWith(inst->result_id(), single_s);
                to_kill.push_back(inst);
                modified = true;
                continue;
              }
            }

            // Check Case 2: Rewrite shuffle directly over <= 2 underlying
            // source vectors if that bypasses intermediate composite ops.
            uint32_t s0 = 0;
            uint32_t s1 = 0;
            bool fits_two = true;
            for (uint32_t j = 0; j < out_len; ++j) {
              if (lanes[j].lane == -2) continue;
              uint32_t sid = lanes[j].src_id;
              Instruction* sdef = def_use->GetDef(sid);
              if (!sdef ||
                  GetVectorElemType(def_use, sdef->type_id()) != elem_ty) {
                fits_two = false;
                break;
              }
              if (s0 == 0 || s0 == sid) {
                s0 = sid;
              } else if (s1 == 0 || s1 == sid) {
                s1 = sid;
              } else {
                fits_two = false;
                break;
              }
            }
            if (fits_two && s0 != 0) {
              if (s1 == 0) s1 = s0;
              if (s0 != orig_v0 || s1 != orig_v1) {
                uint32_t s0_len =
                    GetVectorLength(def_use, def_use->GetDef(s0)->type_id());
                Instruction::OperandList new_ops;
                new_ops.reserve(2 + out_len);
                new_ops.push_back({SPV_OPERAND_TYPE_ID, {s0}});
                new_ops.push_back({SPV_OPERAND_TYPE_ID, {s1}});
                for (uint32_t j = 0; j < out_len; ++j) {
                  uint32_t nl = kUndefShuffleIdx;
                  if (lanes[j].lane >= 0) {
                    nl = static_cast<uint32_t>(lanes[j].lane);
                    if (lanes[j].src_id != s0) nl += s0_len;
                  }
                  new_ops.push_back({SPV_OPERAND_TYPE_LITERAL_INTEGER, {nl}});
                }
                inst->SetInOperands(std::move(new_ops));
                context()->UpdateDefUse(inst);
                modified = true;
                continue;
              }
            }
          }
        }
      }

      // E5: Single-lane scalarization of elementwise vector ops.
      if ((inst->opcode() == spv::Op::OpFDiv ||
           inst->opcode() == spv::Op::OpFMul ||
           inst->opcode() == spv::Op::OpFAdd ||
           inst->opcode() == spv::Op::OpFSub ||
           inst->opcode() == spv::Op::OpFNegate ||
           inst->opcode() == spv::Op::OpVectorTimesScalar) &&
          GetVectorLength(def_use, inst->type_id()) >= 2) {
        std::vector<Instruction*> extracts;
        int32_t common_lane = -1;
        bool all_same_single_lane = true;
        def_use->WhileEachUser(inst, [&](Instruction* user) {
          if (IsIgnoredMetaUser(user)) return true;
          if (user->opcode() != spv::Op::OpCompositeExtract ||
              user->NumInOperands() != 2 ||
              user->GetSingleWordInOperand(0) != inst->result_id()) {
            all_same_single_lane = false;
            return false;
          }
          int32_t lane = static_cast<int32_t>(user->GetSingleWordInOperand(1));
          if (common_lane == -1) {
            common_lane = lane;
          } else if (common_lane != lane) {
            all_same_single_lane = false;
            return false;
          }
          extracts.push_back(user);
          return true;
        });

        if (all_same_single_lane && !extracts.empty() && common_lane >= 0) {
          uint32_t scalar_ty = GetVectorElemType(def_use, inst->type_id());
          uint32_t lane = static_cast<uint32_t>(common_lane);
          uint32_t op0_scalar = 0;
          uint32_t op1_scalar = 0;
          bool op0_reused = TryGetExistingLaneScalar(
              context(), inst->GetSingleWordInOperand(0), lane, scalar_ty,
              &op0_scalar);
          bool op1_reused = false;
          if (inst->opcode() == spv::Op::OpVectorTimesScalar) {
            op1_scalar = inst->GetSingleWordInOperand(1);
            op1_reused = true;
          } else if (inst->opcode() != spv::Op::OpFNegate) {
            op1_reused = TryGetExistingLaneScalar(
                context(), inst->GetSingleWordInOperand(1), lane, scalar_ty,
                &op1_scalar);
          }

          bool profitable = (inst->opcode() == spv::Op::OpFDiv) ||
                            (inst->opcode() == spv::Op::OpFNegate) ||
                            (inst->opcode() == spv::Op::OpVectorTimesScalar) ||
                            op0_reused || op1_reused;
          if (profitable) {
            auto make_extract = [&](uint32_t vec_id) -> uint32_t {
              uint32_t target_vec = vec_id;
              uint32_t target_lane = lane;
              ResolvedLane rl = ResolveVectorLane(context(), vec_id, lane, 0);
              if (rl.lane >= 0 && rl.src_id != 0) {
                Instruction* rdef = def_use->GetDef(rl.src_id);
                if (rdef &&
                    GetVectorElemType(def_use, rdef->type_id()) == scalar_ty) {
                  target_vec = rl.src_id;
                  target_lane = static_cast<uint32_t>(rl.lane);
                }
              }
              uint32_t eid = context()->TakeNextId();
              if (eid == 0) return 0;
              std::unique_ptr<Instruction> ex(new Instruction(
                  context(), spv::Op::OpCompositeExtract, scalar_ty, eid,
                  {{SPV_OPERAND_TYPE_ID, {target_vec}},
                   {SPV_OPERAND_TYPE_LITERAL_INTEGER, {target_lane}}}));
              Instruction* added = inst->InsertBefore(std::move(ex));
              def_use->AnalyzeInstDefUse(added);
              context()->set_instr_block(added, &bb);
              return eid;
            };

            uint32_t a_id =
                op0_reused ? op0_scalar
                           : make_extract(inst->GetSingleWordInOperand(0));
            if (a_id == 0) return modified;

            spv::Op scalar_op =
                (inst->opcode() == spv::Op::OpVectorTimesScalar)
                    ? spv::Op::OpFMul
                    : inst->opcode();
            Instruction::OperandList s_ops;
            s_ops.push_back({SPV_OPERAND_TYPE_ID, {a_id}});
            if (scalar_op != spv::Op::OpFNegate) {
              uint32_t b_id =
                  op1_reused ? op1_scalar
                             : make_extract(inst->GetSingleWordInOperand(1));
              if (b_id == 0) return modified;
              s_ops.push_back({SPV_OPERAND_TYPE_ID, {b_id}});
            }

            uint32_t res_id = context()->TakeNextId();
            if (res_id == 0) return modified;
            std::unique_ptr<Instruction> sinst(new Instruction(
                context(), scalar_op, scalar_ty, res_id, std::move(s_ops)));
            Instruction* added_s = inst->InsertBefore(std::move(sinst));
            added_s->UpdateDebugInfoFrom(inst);
            def_use->AnalyzeInstDefUse(added_s);
            context()->set_instr_block(added_s, &bb);
            dec_mgr->CloneDecorations(inst->result_id(), res_id);

            for (Instruction* ex : extracts) {
              context()->ReplaceAllUsesWith(ex->result_id(), res_id);
              to_kill.push_back(ex);
            }
            to_kill.push_back(inst);
            modified = true;
            continue;
          }
        }
      }

      // E6: Distribute column OpCompositeExtract over OpMatrixTimesScalar.
      if (inst->opcode() == spv::Op::OpMatrixTimesScalar) {
        std::vector<Instruction*> col_extracts;
        bool all_col_extracts = true;
        def_use->WhileEachUser(inst, [&](Instruction* user) {
          if (IsIgnoredMetaUser(user)) return true;
          if (user->opcode() != spv::Op::OpCompositeExtract ||
              user->NumInOperands() != 2 ||
              user->GetSingleWordInOperand(0) != inst->result_id()) {
            all_col_extracts = false;
            return false;
          }
          col_extracts.push_back(user);
          return true;
        });

        if (all_col_extracts && !col_extracts.empty()) {
          uint32_t mat_id = inst->GetSingleWordInOperand(0);
          uint32_t scalar_id = inst->GetSingleWordInOperand(1);
          std::unordered_map<uint32_t, uint32_t> col_scaled_id;
          bool ok = true;

          for (Instruction* ex : col_extracts) {
            uint32_t col = ex->GetSingleWordInOperand(1);
            auto it = col_scaled_id.find(col);
            if (it != col_scaled_id.end()) {
              context()->ReplaceAllUsesWith(ex->result_id(), it->second);
              to_kill.push_back(ex);
              continue;
            }
            uint32_t col_id = context()->TakeNextId();
            if (col_id == 0) {
              ok = false;
              break;
            }
            BasicBlock* ex_bb = context()->get_instr_block(ex);
            std::unique_ptr<Instruction> col_ex(new Instruction(
                context(), spv::Op::OpCompositeExtract, ex->type_id(), col_id,
                {{SPV_OPERAND_TYPE_ID, {mat_id}},
                 {SPV_OPERAND_TYPE_LITERAL_INTEGER, {col}}}));
            Instruction* added_col = ex->InsertBefore(std::move(col_ex));
            def_use->AnalyzeInstDefUse(added_col);
            context()->set_instr_block(added_col, ex_bb);

            // Mutate ex in-place into OpVectorTimesScalar %col_ty %col_id %s.
            ex->SetOpcode(spv::Op::OpVectorTimesScalar);
            ex->SetInOperands({{SPV_OPERAND_TYPE_ID, {col_id}},
                               {SPV_OPERAND_TYPE_ID, {scalar_id}}});
            context()->UpdateDefUse(ex);
            dec_mgr->CloneDecorations(inst->result_id(), ex->result_id());
            col_scaled_id[col] = ex->result_id();
          }
          if (!ok) return modified;
          to_kill.push_back(inst);
          modified = true;
          continue;
        }
      }

      // E7: Redundant GLSL.std.450 FMax/FMin/FClamp and Pow(x, 2.0) -> x * x.
      if (glsl_ext_id != 0 && inst->opcode() == spv::Op::OpExtInst &&
          inst->GetSingleWordInOperand(0) == glsl_ext_id &&
          inst->IsFloatingPointFoldingAllowed()) {
        uint32_t ext_op = inst->GetSingleWordInOperand(1);
        if (ext_op == GLSLstd450FMax || ext_op == GLSLstd450FMin) {
          uint32_t op0 = inst->GetSingleWordInOperand(2);
          uint32_t op1 = inst->GetSingleWordInOperand(3);
          double cval = 0.0;
          uint32_t arg_id = 0;
          if (GetFloatSplatConstantValue(context(), op1, &cval)) {
            arg_id = op0;
          } else if (GetFloatSplatConstantValue(context(), op0, &cval)) {
            arg_id = op1;
          }
          if (arg_id != 0 && std::isfinite(cval) &&
              dec_mgr->HaveTheSameDecorations(inst->result_id(), arg_id)) {
            Instruction* arg = def_use->GetDef(arg_id);
            if (arg && arg->opcode() == spv::Op::OpExtInst &&
                arg->GetSingleWordInOperand(0) == glsl_ext_id) {
              uint32_t inner_op = arg->GetSingleWordInOperand(1);
              bool redundant = false;
              if (inner_op == GLSLstd450FClamp) {
                double lo = 0.0, hi = 0.0;
                if (GetFloatSplatConstantValue(
                        context(), arg->GetSingleWordInOperand(3), &lo) &&
                    GetFloatSplatConstantValue(
                        context(), arg->GetSingleWordInOperand(4), &hi) &&
                    std::isfinite(lo) && std::isfinite(hi) && lo <= hi) {
                  if (ext_op == GLSLstd450FMax && cval <= lo) redundant = true;
                  if (ext_op == GLSLstd450FMin && cval >= hi) redundant = true;
                }
              } else if (inner_op == ext_op) {
                double c1 = 0.0;
                if ((GetFloatSplatConstantValue(
                         context(), arg->GetSingleWordInOperand(3), &c1) ||
                     GetFloatSplatConstantValue(
                         context(), arg->GetSingleWordInOperand(2), &c1)) &&
                    std::isfinite(c1)) {
                  if (ext_op == GLSLstd450FMax && cval <= c1) redundant = true;
                  if (ext_op == GLSLstd450FMin && cval >= c1) redundant = true;
                }
              }
              if (redundant) {
                context()->ReplaceAllUsesWith(inst->result_id(), arg_id);
                to_kill.push_back(inst);
                modified = true;
                continue;
              }
            }
          }
        } else if (ext_op == GLSLstd450FClamp) {
          // E7b: Redundant outer FClamp over FSub(C, FClamp(u, lo, hi)).
          // If u' in [lo, hi], then C - u' in [C - hi, C - lo]; when that
          // interval is already contained in [out_lo, out_hi], outer FClamp is
          // a no-op.
          uint32_t x_id = inst->GetSingleWordInOperand(2);
          double out_lo = 0.0, out_hi = 0.0;
          if (GetFloatSplatConstantValue(context(),
                                         inst->GetSingleWordInOperand(3),
                                         &out_lo) &&
              GetFloatSplatConstantValue(context(),
                                         inst->GetSingleWordInOperand(4),
                                         &out_hi) &&
              std::isfinite(out_lo) && std::isfinite(out_hi) &&
              out_lo <= out_hi &&
              dec_mgr->HaveTheSameDecorations(inst->result_id(), x_id)) {
            Instruction* x_def = def_use->GetDef(x_id);
            if (x_def && x_def->opcode() == spv::Op::OpFSub) {
              double c_val = 0.0;
              uint32_t inner_id = x_def->GetSingleWordInOperand(1);
              Instruction* inner = def_use->GetDef(inner_id);
              if (GetFloatSplatConstantValue(
                      context(), x_def->GetSingleWordInOperand(0), &c_val) &&
                  std::isfinite(c_val) && inner &&
                  inner->opcode() == spv::Op::OpExtInst &&
                  inner->GetSingleWordInOperand(0) == glsl_ext_id &&
                  inner->GetSingleWordInOperand(1) == GLSLstd450FClamp) {
                double in_lo = 0.0, in_hi = 0.0;
                if (GetFloatSplatConstantValue(
                        context(), inner->GetSingleWordInOperand(3), &in_lo) &&
                    GetFloatSplatConstantValue(
                        context(), inner->GetSingleWordInOperand(4), &in_hi) &&
                    std::isfinite(in_lo) && std::isfinite(in_hi) &&
                    in_lo <= in_hi && (c_val - in_hi) >= out_lo &&
                    (c_val - in_lo) <= out_hi) {
                  context()->ReplaceAllUsesWith(inst->result_id(), x_id);
                  to_kill.push_back(inst);
                  modified = true;
                  continue;
                }
              }
            }
          }
        } else if (ext_op == GLSLstd450Pow) {
          // E9: Pow(x, 2.0) -> FMul(x, x). Per GLSL.std.450 spec, Pow(x, y) is
          // undefined for x < 0, and exact x * x for x >= 0.
          double exp_val = 0.0;
          uint32_t base_id = inst->GetSingleWordInOperand(2);
          uint32_t exp_id = inst->GetSingleWordInOperand(3);
          if (GetFloatSplatConstantValue(context(), exp_id, &exp_val) &&
              exp_val == 2.0) {
            inst->SetOpcode(spv::Op::OpFMul);
            inst->SetInOperands({{SPV_OPERAND_TYPE_ID, {base_id}},
                                 {SPV_OPERAND_TYPE_ID, {base_id}}});
            context()->UpdateDefUse(inst);
            modified = true;
            continue;
          }
        }
      }

      // E10a: Associative scalar multiply cancel: (v * c1) * c2 -> v if
      // c1 * c2 == 1.0f (exact IEEE-754 float32, FP folding allowed).
      if (inst->opcode() == spv::Op::OpVectorTimesScalar &&
          inst->IsFloatingPointFoldingAllowed()) {
        double c2 = 0.0;
        bool is_f32_2 = false;
        uint32_t v_id = inst->GetSingleWordInOperand(0);
        if (GetFloatConstantValue(context(), inst->GetSingleWordInOperand(1),
                                  &c2, nullptr, &is_f32_2) &&
            is_f32_2 && std::isfinite(c2)) {
          Instruction* v_def = def_use->GetDef(v_id);
          if (v_def && v_def->opcode() == spv::Op::OpVectorTimesScalar &&
              v_def->IsFloatingPointFoldingAllowed() &&
              dec_mgr->HaveTheSameDecorations(inst->result_id(),
                                              v_def->result_id())) {
            double c1 = 0.0;
            bool is_f32_1 = false;
            uint32_t inner_v = v_def->GetSingleWordInOperand(0);
            if (GetFloatConstantValue(context(),
                                      v_def->GetSingleWordInOperand(1), &c1,
                                      nullptr, &is_f32_1) &&
                is_f32_1 && std::isfinite(c1) &&
                static_cast<float>(c1) * static_cast<float>(c2) == 1.0f &&
                dec_mgr->HaveTheSameDecorations(inst->result_id(), inner_v)) {
              context()->ReplaceAllUsesWith(inst->result_id(), inner_v);
              to_kill.push_back(inst);
              modified = true;
              continue;
            }
          }
        }
      }

      // E10b: Midpoint / half-extent identity:
      //   (a + b) + (a - b) -> 2.0 * a
      //   (a + b) - (a - b) -> 2.0 * b
      // Eliminates redundant AABB center/extents reconstructions.
      if ((inst->opcode() == spv::Op::OpFAdd ||
           inst->opcode() == spv::Op::OpFSub) &&
          inst->IsFloatingPointFoldingAllowed()) {
        Instruction* lhs = def_use->GetDef(inst->GetSingleWordInOperand(0));
        Instruction* rhs = def_use->GetDef(inst->GetSingleWordInOperand(1));
        if (lhs && rhs && lhs->IsFloatingPointFoldingAllowed() &&
            rhs->IsFloatingPointFoldingAllowed() &&
            dec_mgr->HaveTheSameDecorations(inst->result_id(),
                                            lhs->result_id()) &&
            dec_mgr->HaveTheSameDecorations(inst->result_id(),
                                            rhs->result_id())) {
          Instruction* add_side = nullptr;
          Instruction* sub_side = nullptr;
          if (inst->opcode() == spv::Op::OpFAdd) {
            if (lhs->opcode() == spv::Op::OpFAdd &&
                rhs->opcode() == spv::Op::OpFSub) {
              add_side = lhs;
              sub_side = rhs;
            } else if (lhs->opcode() == spv::Op::OpFSub &&
                       rhs->opcode() == spv::Op::OpFAdd) {
              add_side = rhs;
              sub_side = lhs;
            }
          } else if (lhs->opcode() == spv::Op::OpFAdd &&
                     rhs->opcode() == spv::Op::OpFSub) {
            add_side = lhs;
            sub_side = rhs;
          }
          if (add_side && sub_side) {
            uint32_t sa = sub_side->GetSingleWordInOperand(0);
            uint32_t sb = sub_side->GetSingleWordInOperand(1);
            uint32_t a0 = add_side->GetSingleWordInOperand(0);
            uint32_t a1 = add_side->GetSingleWordInOperand(1);
            if ((a0 == sa && a1 == sb) || (a0 == sb && a1 == sa)) {
              const analysis::Type* rty =
                  context()->get_type_mgr()->GetType(inst->type_id());
              const analysis::Float* fty =
                  rty ? (rty->AsVector() ? rty->AsVector()->element_type()->AsFloat()
                                         : rty->AsFloat())
                      : nullptr;
              if (fty && fty->width() == 32) {
                uint32_t two_id =
                    context()->get_constant_mgr()->GetFloatConstId(2.0f);
                if (two_id != 0) {
                  uint32_t target_id =
                      (inst->opcode() == spv::Op::OpFAdd) ? sa : sb;
                  if (rty->AsVector()) {
                    inst->SetOpcode(spv::Op::OpVectorTimesScalar);
                    inst->SetInOperands({{SPV_OPERAND_TYPE_ID, {target_id}},
                                         {SPV_OPERAND_TYPE_ID, {two_id}}});
                  } else {
                    inst->SetOpcode(spv::Op::OpFMul);
                    inst->SetInOperands({{SPV_OPERAND_TYPE_ID, {target_id}},
                                         {SPV_OPERAND_TYPE_ID, {two_id}}});
                  }
                  context()->UpdateDefUse(inst);
                  modified = true;
                  continue;
                }
              }
            }
          }
        }
      }

      // E11: Exact linear interpolation fusion:
      //   x + (y - x) * a  ->  GLSL.std.450 FMix(x, y, a)
      // Reduces 2-3 ALU ops to 1 FMix and kills the intermediate (y - x)
      // register (often live across lighting loops).
      if (glsl_ext_id != 0 && inst->opcode() == spv::Op::OpFAdd &&
          inst->IsFloatingPointFoldingAllowed()) {
        bool fused_mix = false;
        for (uint32_t side = 0; side < 2 && !fused_mix; ++side) {
          uint32_t x_id = inst->GetSingleWordInOperand(side);
          uint32_t mul_id = inst->GetSingleWordInOperand(1 - side);
          Instruction* mul_inst = def_use->GetDef(mul_id);
          if (!mul_inst || !mul_inst->IsFloatingPointFoldingAllowed()) continue;
          if (!dec_mgr->HaveTheSameDecorations(inst->result_id(),
                                               mul_inst->result_id())) {
            continue;
          }

          if (mul_inst->opcode() == spv::Op::OpFMul) {
            for (uint32_t mside = 0; mside < 2; ++mside) {
              uint32_t sub_id = mul_inst->GetSingleWordInOperand(mside);
              uint32_t a_id = mul_inst->GetSingleWordInOperand(1 - mside);
              Instruction* sub_inst = def_use->GetDef(sub_id);
              if (!sub_inst || sub_inst->opcode() != spv::Op::OpFSub ||
                  !sub_inst->IsFloatingPointFoldingAllowed()) {
                continue;
              }
              if (sub_inst->GetSingleWordInOperand(1) != x_id) continue;
              if (!dec_mgr->HaveTheSameDecorations(inst->result_id(),
                                                   sub_inst->result_id())) {
                continue;
              }
              uint32_t y_id = sub_inst->GetSingleWordInOperand(0);
              inst->SetOpcode(spv::Op::OpExtInst);
              inst->SetInOperands(
                  {{SPV_OPERAND_TYPE_ID, {glsl_ext_id}},
                   {SPV_OPERAND_TYPE_EXTENSION_INSTRUCTION_NUMBER,
                    {static_cast<uint32_t>(GLSLstd450FMix)}},
                   {SPV_OPERAND_TYPE_ID, {x_id}},
                   {SPV_OPERAND_TYPE_ID, {y_id}},
                   {SPV_OPERAND_TYPE_ID, {a_id}}});
              context()->UpdateDefUse(inst);
              modified = true;
              fused_mix = true;
              break;
            }
          } else if (mul_inst->opcode() == spv::Op::OpVectorTimesScalar) {
            uint32_t sub_id = mul_inst->GetSingleWordInOperand(0);
            uint32_t a_scalar_id = mul_inst->GetSingleWordInOperand(1);
            Instruction* sub_inst = def_use->GetDef(sub_id);
            if (!sub_inst || sub_inst->opcode() != spv::Op::OpFSub ||
                !sub_inst->IsFloatingPointFoldingAllowed()) {
              continue;
            }
            if (sub_inst->GetSingleWordInOperand(1) != x_id) continue;
            if (!dec_mgr->HaveTheSameDecorations(inst->result_id(),
                                                 sub_inst->result_id())) {
              continue;
            }
            // Only splat scalar `a` into FMix when EVERY non-meta live user of
            // `sub_inst` is an `OpVectorTimesScalar` whose live users are all
            // `OpFAdd(..., x)` (ignoring already-dead `OpVectorTimesScalar`
            // instructions left by earlier conversions in this same pass) so
            // that `sub_inst` is guaranteed to die completely.
            bool all_users_fusable = true;
            def_use->WhileEachUser(sub_inst, [&](Instruction* u) {
              if (IsIgnoredMetaUser(u)) return true;
              if (u->opcode() != spv::Op::OpVectorTimesScalar ||
                  u->GetSingleWordInOperand(0) != sub_id ||
                  !u->IsFloatingPointFoldingAllowed()) {
                all_users_fusable = false;
                return false;
              }
              bool all_mul_users_add = true;
              def_use->WhileEachUser(u, [&](Instruction* mu) {
                if (IsIgnoredMetaUser(mu)) return true;
                if (mu->opcode() == spv::Op::OpFAdd &&
                    mu->IsFloatingPointFoldingAllowed() &&
                    (mu->GetSingleWordInOperand(0) == x_id ||
                     mu->GetSingleWordInOperand(1) == x_id)) {
                  return true;
                }
                all_mul_users_add = false;
                return false;
              });
              if (!all_mul_users_add) {
                all_users_fusable = false;
                return false;
              }
              return true;
            });
            if (!all_users_fusable) continue;

            uint32_t vec_len = GetVectorLength(def_use, inst->type_id());
            if (vec_len < 2 || vec_len > 4) continue;
            uint32_t splat_id = context()->TakeNextId();
            if (splat_id == 0) return modified;
            Instruction::OperandList sops;
            sops.reserve(vec_len);
            for (uint32_t c = 0; c < vec_len; ++c) {
              sops.push_back({SPV_OPERAND_TYPE_ID, {a_scalar_id}});
            }
            std::unique_ptr<Instruction> splat_inst(new Instruction(
                context(), spv::Op::OpCompositeConstruct, inst->type_id(),
                splat_id, std::move(sops)));
            Instruction* added_splat = inst->InsertBefore(std::move(splat_inst));
            added_splat->UpdateDebugInfoFrom(inst);
            def_use->AnalyzeInstDefUse(added_splat);
            context()->set_instr_block(added_splat, &bb);

            uint32_t y_id = sub_inst->GetSingleWordInOperand(0);
            inst->SetOpcode(spv::Op::OpExtInst);
            inst->SetInOperands(
                {{SPV_OPERAND_TYPE_ID, {glsl_ext_id}},
                 {SPV_OPERAND_TYPE_EXTENSION_INSTRUCTION_NUMBER,
                  {static_cast<uint32_t>(GLSLstd450FMix)}},
                 {SPV_OPERAND_TYPE_ID, {x_id}},
                 {SPV_OPERAND_TYPE_ID, {y_id}},
                 {SPV_OPERAND_TYPE_ID, {splat_id}}});
            context()->UpdateDefUse(inst);
            modified = true;
            fused_mix = true;
          }
        }
        if (fused_mix) continue;
      }
    }

    for (Instruction* dead : to_kill) {
      if (dead->opcode() != spv::Op::OpNop) {
        context()->KillInst(dead);
      }
    }
  }

  return modified;
}

bool ShaderCleanupPass::RunNegatedMulCSE(Function* func) {
  // E8: Exact IEEE-754 negated-constant multiply CSE across dominator tree.
  // If M_pos = c * x dominates M_neg = (-c) * x, and every value user of M_neg
  // is FAdd(M_neg, y) / FAdd(y, M_neg) / FSub(y, M_neg), rewrite those users to
  // FSub(y, M_pos) / FAdd(y, M_pos) and eliminate M_neg.
  bool modified = false;
  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  analysis::DecorationManager* dec_mgr = context()->get_decoration_mgr();
  DominatorTree& dom_tree =
      context()->GetDominatorAnalysis(func)->GetDomTree();

  struct MulKey {
    uint32_t opcode;
    uint32_t type_id;
    uint32_t x_id;
    uint32_t abs_f32_bits;
    bool operator==(const MulKey& o) const {
      return opcode == o.opcode && type_id == o.type_id && x_id == o.x_id &&
             abs_f32_bits == o.abs_f32_bits;
    }
  };
  struct MulKeyHash {
    size_t operator()(const MulKey& k) const {
      size_t h = 2166136261u;
      auto mix = [&h](uint32_t w) {
        h ^= w;
        h *= 16777619u;
      };
      mix(k.opcode);
      mix(k.type_id);
      mix(k.x_id);
      mix(k.abs_f32_bits);
      return h;
    }
  };
  struct MulEntry {
    uint32_t inst_id;
    uint32_t orig_f32_bits;
  };

  std::unordered_map<MulKey, MulEntry, MulKeyHash> seen;
  std::vector<MulKey> undo_log;

  struct Frame {
    DominatorTreeNode* node;
    size_t child_idx;
    size_t undo_mark;
    bool visited;
  };
  std::vector<Frame> stack;
  stack.push_back({dom_tree.GetRoot(), 0, 0, false});

  while (!stack.empty()) {
    Frame& f = stack.back();
    if (!f.visited) {
      f.visited = true;
      f.undo_mark = undo_log.size();
      BasicBlock* bb = f.node->bb_;
      if (bb && bb->id() != 0) {
        std::vector<Instruction*> to_kill;
        for (Instruction& inst : *bb) {
          if ((inst.opcode() != spv::Op::OpFMul &&
               inst.opcode() != spv::Op::OpVectorTimesScalar) ||
              !inst.IsFloatingPointFoldingAllowed()) {
            continue;
          }
          uint32_t op0 = inst.GetSingleWordInOperand(0);
          uint32_t op1 = inst.GetSingleWordInOperand(1);
          double cval = 0.0;
          uint32_t fbits = 0;
          bool is_f32 = false;
          uint32_t x_id = 0;
          if (inst.opcode() == spv::Op::OpVectorTimesScalar) {
            if (!GetFloatConstantValue(context(), op1, &cval, &fbits,
                                       &is_f32) ||
                !is_f32) {
              continue;
            }
            x_id = op0;
          } else {
            if (GetFloatConstantValue(context(), op0, &cval, &fbits, &is_f32) &&
                is_f32) {
              x_id = op1;
            } else if (GetFloatConstantValue(context(), op1, &cval, &fbits,
                                             &is_f32) &&
                       is_f32) {
              x_id = op0;
            } else {
              continue;
            }
          }
          uint32_t abs_bits = fbits & 0x7FFFFFFFu;
          if (abs_bits == 0u || !std::isfinite(cval)) continue;

          MulKey key{static_cast<uint32_t>(inst.opcode()), inst.type_id(), x_id,
                     abs_bits};
          auto it = seen.find(key);
          if (it != seen.end()) {
            if (it->second.orig_f32_bits == (fbits ^ 0x80000000u) &&
                dec_mgr->HaveTheSameDecorations(inst.result_id(),
                                                it->second.inst_id)) {
              std::vector<Instruction*> users;
              bool all_rewritable = true;
              def_use->WhileEachUser(&inst, [&](Instruction* u) {
                if (IsIgnoredMetaUser(u)) return true;
                if (!u->IsFloatingPointFoldingAllowed()) {
                  all_rewritable = false;
                  return false;
                }
                if (u->opcode() == spv::Op::OpFAdd) {
                  // Make sure not FAdd(M, M).
                  if (u->GetSingleWordInOperand(0) == inst.result_id() &&
                      u->GetSingleWordInOperand(1) == inst.result_id()) {
                    all_rewritable = false;
                    return false;
                  }
                  users.push_back(u);
                  return true;
                }
                if (u->opcode() == spv::Op::OpFSub &&
                    u->GetSingleWordInOperand(1) == inst.result_id() &&
                    u->GetSingleWordInOperand(0) != inst.result_id()) {
                  users.push_back(u);
                  return true;
                }
                all_rewritable = false;
                return false;
              });

              if (all_rewritable && !users.empty()) {
                uint32_t pos_id = it->second.inst_id;
                for (Instruction* u : users) {
                  if (u->opcode() == spv::Op::OpFAdd) {
                    uint32_t other =
                        (u->GetSingleWordInOperand(0) == inst.result_id())
                            ? u->GetSingleWordInOperand(1)
                            : u->GetSingleWordInOperand(0);
                    u->SetOpcode(spv::Op::OpFSub);
                    u->SetInOperands({{SPV_OPERAND_TYPE_ID, {other}},
                                      {SPV_OPERAND_TYPE_ID, {pos_id}}});
                  } else {
                    // OpFSub(y, M) -> OpFAdd(y, pos_id)
                    uint32_t y_id = u->GetSingleWordInOperand(0);
                    u->SetOpcode(spv::Op::OpFAdd);
                    u->SetInOperands({{SPV_OPERAND_TYPE_ID, {y_id}},
                                      {SPV_OPERAND_TYPE_ID, {pos_id}}});
                  }
                  context()->UpdateDefUse(u);
                }
                to_kill.push_back(&inst);
                modified = true;
                continue;
              }
            }
          } else {
            seen.emplace(key, MulEntry{inst.result_id(), fbits});
            undo_log.push_back(key);
          }
        }
        for (Instruction* dead : to_kill) {
          context()->KillInst(dead);
        }
      }
    }

    const auto& children = f.node->children_;
    if (f.child_idx < children.size()) {
      stack.push_back({children[f.child_idx++], 0, 0, false});
    } else {
      while (undo_log.size() > f.undo_mark) {
        seen.erase(undo_log.back());
        undo_log.pop_back();
      }
      stack.pop_back();
    }
  }

  return modified;
}

bool ShaderCleanupPass::LocalPureDCE(Function* func) {
  bool modified = false;
  analysis::DefUseManager* def_use = context()->get_def_use_mgr();

  // Reverse post-order or simple reverse block/instruction walk.
  std::vector<BasicBlock*> blocks;
  for (BasicBlock& bb : *func) blocks.push_back(&bb);

  for (auto bit = blocks.rbegin(); bit != blocks.rend(); ++bit) {
    BasicBlock* bb = *bit;
    std::vector<Instruction*> insts;
    for (Instruction& inst : *bb) insts.push_back(&inst);
    for (auto iit = insts.rbegin(); iit != insts.rend(); ++iit) {
      Instruction* inst = *iit;
      if (inst->opcode() == spv::Op::OpNop) continue;
      if (IsSafePureForLocalDCE(context(), inst) &&
          HasNoValueUsers(def_use, inst)) {
        context()->KillInst(inst);
        modified = true;
      }
    }
  }
  return modified;
}

}  // namespace opt
}  // namespace spvtools
