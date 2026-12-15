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

#include "source/opt/loop_reroll_pass.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "source/opt/constants.h"
#include "source/opt/ir_builder.h"
#include "source/opt/type_manager.h"

namespace spvtools {
namespace opt {
namespace {

constexpr int kMinSliceLen = 12;
constexpr int kMaxSliceLen = 160;
constexpr int kMinNetInstSavings = 20;
constexpr int kMaxConstTableSlices = 4;
constexpr int kMaxRecurrences = 6;

bool IsIgnoredMetaUser(const Instruction* user) {
  if (!user) return true;
  if (user->IsDecoration()) return true;
  if (user->opcode() == spv::Op::OpName ||
      user->opcode() == spv::Op::OpMemberName) {
    return true;
  }
  return false;
}

bool IsDisallowedPhiType(analysis::DefUseManager* def_use, uint32_t type_id) {
  Instruction* ty = def_use->GetDef(type_id);
  if (!ty) return true;
  switch (ty->opcode()) {
    case spv::Op::OpTypeImage:
    case spv::Op::OpTypeSampler:
    case spv::Op::OpTypeSampledImage:
    case spv::Op::OpTypePointer:
    case spv::Op::OpTypeUntypedPointerKHR:
    case spv::Op::OpTypeVoid:
      return true;
    default:
      return false;
  }
}

bool IsOpaqueHandleInst(analysis::DefUseManager* def_use,
                        const Instruction* inst) {
  if (!inst) return false;
  if (inst->opcode() == spv::Op::OpSampledImage ||
      inst->opcode() == spv::Op::OpImage) {
    return true;
  }
  if (inst->opcode() == spv::Op::OpLoad) {
    Instruction* ty = def_use->GetDef(inst->type_id());
    if (ty && (ty->opcode() == spv::Op::OpTypeImage ||
               ty->opcode() == spv::Op::OpTypeSampler ||
               ty->opcode() == spv::Op::OpTypeSampledImage)) {
      return true;
    }
  }
  return false;
}

bool IsReadOnlyStorageClass(spv::StorageClass sc) {
  switch (sc) {
    case spv::StorageClass::Uniform:
    case spv::StorageClass::UniformConstant:
    case spv::StorageClass::Input:
    case spv::StorageClass::PushConstant:
      return true;
    default:
      return false;
  }
}

bool IsImageReadOrQueryOp(spv::Op op) {
  switch (op) {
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
    case spv::Op::OpImageRead:
    case spv::Op::OpImageQueryFormat:
    case spv::Op::OpImageQueryOrder:
    case spv::Op::OpImageQuerySizeLod:
    case spv::Op::OpImageQuerySize:
    case spv::Op::OpImageQueryLevels:
    case spv::Op::OpImageQuerySamples:
      return true;
    default:
      return false;
  }
}

bool IsSafeToSinkInBlock(IRContext* ctx, const Instruction* inst,
                         const std::vector<Instruction*>& body, int pos_cur,
                         int target_pos) {
  if (!ctx->IsCombinatorInstruction(inst)) return false;
  if (inst->opcode() == spv::Op::OpPhi) return false;

  bool needs_side_effect_free_intervening = false;
  if (inst->opcode() == spv::Op::OpLoad) {
    if (inst->NumInOperands() >= 2) {
      uint32_t mem_mask = inst->GetSingleWordInOperand(1);
      if (mem_mask & static_cast<uint32_t>(spv::MemoryAccessMask::Volatile)) {
        return false;
      }
    }
    analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
    Instruction* ptr = def_use->GetDef(inst->GetSingleWordInOperand(0));
    Instruction* ptr_ty = ptr ? def_use->GetDef(ptr->type_id()) : nullptr;
    bool read_only = false;
    if (ptr_ty && ptr_ty->opcode() == spv::Op::OpTypePointer) {
      auto sc =
          static_cast<spv::StorageClass>(ptr_ty->GetSingleWordInOperand(0));
      read_only = IsReadOnlyStorageClass(sc);
    }
    if (!read_only) {
      needs_side_effect_free_intervening = true;
    }
  } else if (IsImageReadOrQueryOp(inst->opcode())) {
    needs_side_effect_free_intervening = true;
  }

  if (needs_side_effect_free_intervening) {
    for (int i = pos_cur + 1; i < target_pos; ++i) {
      const Instruction* inter = body[i];
      if (!ctx->IsCombinatorInstruction(inter)) return false;
      if (inter->opcode() == spv::Op::OpLoad && inter->NumInOperands() >= 2 &&
          (inter->GetSingleWordInOperand(1) &
           static_cast<uint32_t>(spv::MemoryAccessMask::Volatile))) {
        return false;
      }
    }
  }
  return true;
}

bool IsAllowedInRerollSlice(const Instruction* inst) {
  if (!inst || inst->result_id() == 0) return false;
  if (inst->IsCommonDebugInstr()) return false;
  if (inst->IsAtomicOp()) return false;
  switch (inst->opcode()) {
    case spv::Op::OpPhi:
    case spv::Op::OpVariable:
    case spv::Op::OpLabel:
    case spv::Op::OpBranch:
    case spv::Op::OpBranchConditional:
    case spv::Op::OpSwitch:
    case spv::Op::OpReturn:
    case spv::Op::OpReturnValue:
    case spv::Op::OpUnreachable:
    case spv::Op::OpSelectionMerge:
    case spv::Op::OpLoopMerge:
    case spv::Op::OpFunctionCall:
    case spv::Op::OpControlBarrier:
    case spv::Op::OpMemoryBarrier:
    case spv::Op::OpKill:
    case spv::Op::OpDemoteToHelperInvocation:
    case spv::Op::OpTerminateInvocation:
    case spv::Op::OpEmitVertex:
    case spv::Op::OpEndPrimitive:
    case spv::Op::OpEmitStreamVertex:
    case spv::Op::OpEndStreamPrimitive:
    case spv::Op::OpNop:
      return false;
    default:
      return true;
  }
}

uint64_t ComputeInstSig(const Instruction* inst) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&h](uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
  };
  mix(static_cast<uint32_t>(inst->opcode()));
  mix(inst->type_id());
  mix(inst->NumInOperands());
  if (inst->opcode() == spv::Op::OpExtInst && inst->NumInOperands() >= 2) {
    mix(inst->GetSingleWordInOperand(0));
    mix(inst->GetSingleWordInOperand(1));
  }
  // Include literal non-ID operands directly in signature for fast filtering.
  for (uint32_t i = 0; i < inst->NumInOperands(); ++i) {
    const Operand& op = inst->GetInOperand(i);
    mix(static_cast<uint32_t>(op.type));
    if (!spvIsIdType(op.type)) {
      mix(op.words.size());
      for (uint32_t w : op.words) mix(w);
    }
  }
  return h;
}

bool ExtractInt32Constant(IRContext* ctx, uint32_t id, uint32_t* out_type_id,
                          bool* out_is_signed, int64_t* out_val) {
  const analysis::Constant* c = ctx->get_constant_mgr()->FindDeclaredConstant(id);
  if (!c) return false;
  Instruction* def = ctx->get_def_use_mgr()->GetDef(id);
  if (!def) return false;
  const analysis::Integer* ity = c->type()->AsInteger();
  if (!ity || ity->width() != 32) return false;
  *out_type_id = def->type_id();
  *out_is_signed = ity->IsSigned();
  if (c->AsNullConstant()) {
    *out_val = 0;
    return true;
  }
  const analysis::IntConstant* ic = c->AsIntConstant();
  if (!ic) return false;
  if (ity->IsSigned()) {
    *out_val = static_cast<int64_t>(ic->GetS32());
  } else {
    *out_val = static_cast<int64_t>(ic->GetU32());
  }
  return true;
}

bool IsSelectSupportedConstType(IRContext* ctx, uint32_t type_id) {
  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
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

// Verifies that replacing operand |op_idx| of an OpAccessChain /
// OpInBoundsAccessChain with a dynamic SSA index is valid SPIR-V (i.e. it
// indexes an Array, RuntimeArray, Matrix, or Vector — never a Struct).
bool IsDynamicAccessChainIndexLegal(IRContext* ctx, const Instruction* ac,
                                    uint32_t op_idx) {
  if (ac->opcode() != spv::Op::OpAccessChain &&
      ac->opcode() != spv::Op::OpInBoundsAccessChain) {
    return true;
  }
  if (op_idx == 0) return false;
  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
  Instruction* base = def_use->GetDef(ac->GetSingleWordInOperand(0));
  if (!base) return false;
  Instruction* ptr_ty = def_use->GetDef(base->type_id());
  if (!ptr_ty || ptr_ty->opcode() != spv::Op::OpTypePointer) return false;
  uint32_t cur_ty_id = ptr_ty->GetSingleWordInOperand(1);

  for (uint32_t i = 1; i <= op_idx; ++i) {
    Instruction* ty = def_use->GetDef(cur_ty_id);
    if (!ty) return false;
    if (i == op_idx) {
      return ty->opcode() == spv::Op::OpTypeArray ||
             ty->opcode() == spv::Op::OpTypeRuntimeArray ||
             ty->opcode() == spv::Op::OpTypeMatrix ||
             ty->opcode() == spv::Op::OpTypeVector;
    }
    switch (ty->opcode()) {
      case spv::Op::OpTypeStruct: {
        uint32_t dummy_ty = 0;
        bool is_signed = false;
        int64_t val = 0;
        if (!ExtractInt32Constant(ctx, ac->GetSingleWordInOperand(i), &dummy_ty,
                                  &is_signed, &val) ||
            val < 0 || static_cast<uint32_t>(val) >= ty->NumInOperands()) {
          return false;
        }
        cur_ty_id = ty->GetSingleWordInOperand(static_cast<uint32_t>(val));
        break;
      }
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
  return false;
}

uint32_t GetOrCreateZeroConstant(IRContext* ctx, uint32_t type_id) {
  analysis::TypeManager* type_mgr = ctx->get_type_mgr();
  analysis::ConstantManager* const_mgr = ctx->get_constant_mgr();
  const analysis::Type* ty = type_mgr->GetType(type_id);
  if (!ty) return 0;
  const analysis::Constant* null_c = const_mgr->GetConstant(ty, {});
  if (!null_c) return 0;
  Instruction* inst = const_mgr->GetDefiningInstruction(null_c, type_id);
  return inst ? inst->result_id() : 0;
}

uint32_t GetOrCreateInt32Constant(IRContext* ctx, uint32_t int_ty_id,
                                  uint32_t bits) {
  analysis::TypeManager* type_mgr = ctx->get_type_mgr();
  analysis::ConstantManager* const_mgr = ctx->get_constant_mgr();
  const analysis::Type* ty = type_mgr->GetType(int_ty_id);
  if (!ty) return 0;
  const analysis::Constant* c = const_mgr->GetConstant(ty, {bits});
  if (!c) return 0;
  Instruction* inst = const_mgr->GetDefiningInstruction(c, int_ty_id);
  return inst ? inst->result_id() : 0;
}

enum class OpRole : uint8_t {
  kLiteral,
  kInternalDef,
  kInvariant,
  kRecurrence,
  kInductionVar,
  kVecExtractDyn,
  kConstTable,
};

struct OpBinding {
  OpRole role = OpRole::kLiteral;
  int target_idx = -1;  // j_def for kInternalDef, rec_idx for kRecurrence, ve_idx for kVecExtractDyn
  uint32_t invariant_id = 0;
};

struct VecExtractInfo {
  uint32_t vec_id = 0;
  uint32_t elem_type_id = 0;
  uint32_t vec_len = 0;
  std::vector<Instruction*> orig_extracts;
};

struct RecurrenceInfo {
  int j_upd = -1;          // local offset in [0..L-1] producing updated value
  uint32_t type_id = 0;
  uint32_t init_val_id = 0;
  bool elided_in_s0 = false;
  int j_term_in_s0 = -1;   // internal offset of term if elided_in_s0
};

struct RerollCandidate {
  int L = 0;
  int N = 0;
  int start_pos = 0;     // index in body[] of very first instruction in S_0
  int end_pos = 0;       // exclusive index in body[] after S_{N-1}
  int net_savings = 0;
  // slices[k][j] is the Instruction* for slice k, offset j (nullptr if elided
  // in S_0).
  std::vector<std::vector<Instruction*>> slices;
  // bindings[j][op_idx] describes each in-operand of template S_1[j].
  std::vector<std::vector<OpBinding>> bindings;
  std::vector<RecurrenceInfo> recurrences;

  // Induction variable parameters (base + k * step for k = 0..N-1).
  bool has_iv_slot = false;
  uint32_t iv_type_id = 0;
  bool iv_is_signed = true;
  int64_t iv_base = 0;
  int64_t iv_step = 1;

  // Optional single constant-parameter table (N <= kMaxConstTableSlices).
  bool has_const_table = false;
  uint32_t const_table_type_id = 0;
  std::vector<uint32_t> const_table_ids;  // size N

  // Optional dynamic vector extracts indexed directly by the loop IV.
  std::vector<VecExtractInfo> vec_extracts;
};

bool ValidateCandidate(
    IRContext* ctx, const std::vector<Instruction*>& body,
    const std::unordered_map<uint32_t, int>& pos_of_id, int p, int L, int m,
    RerollCandidate* out_cand) {
  // Full slices S_1 .. S_m start at p, p + L, ..., p + (m-1)*L.
  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
  analysis::DecorationManager* dec_mgr = ctx->get_decoration_mgr();

  // Check opcodes and decorations across S_1 .. S_m.
  auto same_decs = [dec_mgr](uint32_t a, uint32_t b) {
    const auto& da = dec_mgr->GetDecorationsFor(a, false);
    const auto& db = dec_mgr->GetDecorationsFor(b, false);
    if (da.empty() && db.empty()) return true;
    return dec_mgr->HaveTheSameDecorations(a, b);
  };
  for (int j = 0; j < L; ++j) {
    Instruction* tmpl = body[p + j];
    if (!IsAllowedInRerollSlice(tmpl)) return false;
    for (int k = 1; k < m; ++k) {
      Instruction* cur = body[p + k * L + j];
      if (!IsAllowedInRerollSlice(cur)) return false;
      if (cur->opcode() != tmpl->opcode() ||
          cur->type_id() != tmpl->type_id() ||
          cur->NumInOperands() != tmpl->NumInOperands()) {
        return false;
      }
      if (!same_decs(tmpl->result_id(), cur->result_id())) {
        return false;
      }
    }
  }

  // Classify every (j, op_idx) across the m full slices S_1 .. S_m.
  std::vector<std::vector<OpBinding>> bindings(L);
  std::vector<RecurrenceInfo> recurrences;
  std::unordered_map<int, int> jupd_to_rec;

  bool has_iv = false;
  uint32_t iv_ty = 0;
  bool iv_signed = true;
  int64_t iv_base_s1 = 0;
  int64_t iv_step = 1;

  bool has_const_tbl = false;
  uint32_t const_tbl_ty = 0;
  std::vector<uint32_t> const_tbl_s1_to_sm;

  std::vector<VecExtractInfo> vec_extracts;
  std::unordered_map<uint32_t, int> vec_id_to_ve_idx;

  for (int j = 0; j < L; ++j) {
    Instruction* tmpl = body[p + j];
    uint32_t nops = tmpl->NumInOperands();
    bindings[j].resize(nops);

    for (uint32_t op_i = 0; op_i < nops; ++op_i) {
      const Operand& top = tmpl->GetInOperand(op_i);
      if (!spvIsIdType(top.type)) {
        for (int k = 1; k < m; ++k) {
          if (body[p + k * L + j]->GetInOperand(op_i) != top) return false;
        }
        bindings[j][op_i].role = OpRole::kLiteral;
        continue;
      }

      // Gather ID operand across k = 0..m-1 (corresponding to S_1..S_m).
      uint32_t id0 = top.words[0];
      bool all_same = true;
      for (int k = 1; k < m; ++k) {
        if (body[p + k * L + j]->GetSingleWordInOperand(op_i) != id0) {
          all_same = false;
          break;
        }
      }

      // Role 2: Loop-invariant external ID (must be defined outside [p, p+m*L)).
      if (all_same) {
        auto pit = pos_of_id.find(id0);
        if (pit != pos_of_id.end() && pit->second >= p &&
            pit->second < p + m * L) {
          return false;  // Cannot share an intra-slice def across slices.
        }
        bindings[j][op_i].role = OpRole::kInvariant;
        bindings[j][op_i].invariant_id = id0;
        continue;
      }

      // Role 1: Internal intra-slice def at the exact same offset j_def < j.
      auto pit0 = pos_of_id.find(id0);
      if (pit0 != pos_of_id.end() && pit0->second >= p &&
          pit0->second < p + j) {
        int j_def = pit0->second - p;
        bool ok = true;
        for (int k = 1; k < m; ++k) {
          uint32_t idk = body[p + k * L + j]->GetSingleWordInOperand(op_i);
          if (idk != body[p + k * L + j_def]->result_id()) {
            ok = false;
            break;
          }
        }
        if (!ok) return false;
        bindings[j][op_i].role = OpRole::kInternalDef;
        bindings[j][op_i].target_idx = j_def;
        continue;
      }

      // Role 3: Loop-carried recurrence:
      // For k >= 1, id_k == S_{k}[j_upd] (i.e. previous slice's j_upd),
      // and id_0 is defined before p.
      {
        uint32_t id1 = body[p + L + j]->GetSingleWordInOperand(op_i);
        auto pit1 = pos_of_id.find(id1);
        if (pit1 != pos_of_id.end() && pit1->second >= p &&
            pit1->second < p + L) {
          int j_upd = pit1->second - p;
          bool ok = true;
          // id0 must be defined outside [p, p + m*L) (specifically before p).
          if (pit0 != pos_of_id.end() && pit0->second >= p) {
            ok = false;
          }
          Instruction* id0_def = def_use->GetDef(id0);
          if (!id0_def || id0_def->type_id() != body[p + j_upd]->type_id()) {
            ok = false;
          }
          if (ok && IsDisallowedPhiType(def_use, body[p + j_upd]->type_id())) {
            ok = false;
          }
          for (int k = 1; ok && k < m; ++k) {
            uint32_t idk = body[p + k * L + j]->GetSingleWordInOperand(op_i);
            if (idk != body[p + (k - 1) * L + j_upd]->result_id()) {
              ok = false;
            }
          }
          if (ok) {
            int rec_idx = -1;
            auto rit = jupd_to_rec.find(j_upd);
            if (rit != jupd_to_rec.end()) {
              if (recurrences[rit->second].init_val_id != id0) return false;
              rec_idx = rit->second;
            } else {
              if (static_cast<int>(recurrences.size()) >= kMaxRecurrences) {
                return false;
              }
              rec_idx = static_cast<int>(recurrences.size());
              jupd_to_rec[j_upd] = rec_idx;
              RecurrenceInfo ri;
              ri.j_upd = j_upd;
              ri.type_id = body[p + j_upd]->type_id();
              ri.init_val_id = id0;
              recurrences.push_back(ri);
            }
            bindings[j][op_i].role = OpRole::kRecurrence;
            bindings[j][op_i].target_idx = rec_idx;
            continue;
          }
        }
      }

      // Role 4: Sequential 32-bit integer constant (induction variable).
      {
        uint32_t ty0 = 0;
        bool sig0 = false;
        int64_t v0 = 0;
        uint32_t ty1 = 0;
        bool sig1 = false;
        int64_t v1 = 0;
        if (ExtractInt32Constant(ctx, id0, &ty0, &sig0, &v0) &&
            ExtractInt32Constant(
                ctx, body[p + L + j]->GetSingleWordInOperand(op_i), &ty1, &sig1,
                &v1) &&
            ty0 == ty1 && v1 != v0 &&
            IsDynamicAccessChainIndexLegal(ctx, tmpl, op_i)) {
          int64_t step = v1 - v0;
          bool seq_ok = true;
          for (int k = 2; k < m; ++k) {
            uint32_t tyk = 0;
            bool sigk = false;
            int64_t vk = 0;
            if (!ExtractInt32Constant(
                    ctx, body[p + k * L + j]->GetSingleWordInOperand(op_i),
                    &tyk, &sigk, &vk) ||
                tyk != ty0 || vk != v0 + static_cast<int64_t>(k) * step) {
              seq_ok = false;
              break;
            }
          }
          if (seq_ok) {
            if (!has_iv) {
              has_iv = true;
              iv_ty = ty0;
              iv_signed = sig0;
              iv_base_s1 = v0;
              iv_step = step;
            } else if ((iv_ty != 0 && iv_ty != ty0) || iv_base_s1 != v0 ||
                       iv_step != step) {
              return false;
            } else if (iv_ty == 0) {
              iv_ty = ty0;
              iv_signed = sig0;
            }
            bindings[j][op_i].role = OpRole::kInductionVar;
            continue;
          }
        }
      }

      // Role 6: Sequential external OpCompositeExtract on the same vector,
      // convertible to OpVectorExtractDynamic %elem_ty %vec_id %iv.
      {
        Instruction* d0 = def_use->GetDef(id0);
        if (d0 && d0->opcode() == spv::Op::OpCompositeExtract &&
            d0->NumInOperands() == 2) {
          auto dp0 = pos_of_id.find(id0);
          bool ext0_outside =
              (dp0 == pos_of_id.end() || dp0->second < p ||
               dp0->second >= p + m * L);
          uint32_t vec_id = d0->GetSingleWordInOperand(0);
          Instruction* vec_def = def_use->GetDef(vec_id);
          auto vp = pos_of_id.find(vec_id);
          bool vec_outside =
              (vp == pos_of_id.end() || vp->second < p ||
               vp->second >= p + m * L);
          const analysis::Type* vty =
              vec_def ? ctx->get_type_mgr()->GetType(vec_def->type_id())
                      : nullptr;
          const analysis::Vector* vec_ty = vty ? vty->AsVector() : nullptr;
          if (ext0_outside && vec_outside && vec_ty) {
            int64_t idx0 = static_cast<int64_t>(d0->GetSingleWordInOperand(1));
            uint32_t id1 = body[p + L + j]->GetSingleWordInOperand(op_i);
            Instruction* d1 = def_use->GetDef(id1);
            if (d1 && d1->opcode() == spv::Op::OpCompositeExtract &&
                d1->NumInOperands() == 2 &&
                d1->GetSingleWordInOperand(0) == vec_id &&
                d1->type_id() == d0->type_id()) {
              int64_t idx1 =
                  static_cast<int64_t>(d1->GetSingleWordInOperand(1));
              int64_t step = idx1 - idx0;
              if (step != 0) {
                std::vector<Instruction*> exts(m, nullptr);
                exts[0] = d0;
                bool ve_ok = true;
                for (int k = 1; k < m; ++k) {
                  uint32_t idk =
                      body[p + k * L + j]->GetSingleWordInOperand(op_i);
                  auto dpk = pos_of_id.find(idk);
                  if (dpk != pos_of_id.end() && dpk->second >= p &&
                      dpk->second < p + m * L) {
                    ve_ok = false;
                    break;
                  }
                  Instruction* dk = def_use->GetDef(idk);
                  if (!dk || dk->opcode() != spv::Op::OpCompositeExtract ||
                      dk->NumInOperands() != 2 ||
                      dk->GetSingleWordInOperand(0) != vec_id ||
                      dk->type_id() != d0->type_id() ||
                      static_cast<int64_t>(dk->GetSingleWordInOperand(1)) !=
                          idx0 + static_cast<int64_t>(k) * step ||
                      !same_decs(id0, idk)) {
                    ve_ok = false;
                    break;
                  }
                  exts[k] = dk;
                }
                if (ve_ok) {
                  if (!has_iv) {
                    has_iv = true;
                    iv_ty = 0;  // resolved to uint32 on emission if needed
                    iv_signed = false;
                    iv_base_s1 = idx0;
                    iv_step = step;
                  } else if (iv_base_s1 != idx0 || iv_step != step) {
                    return false;
                  }
                  int ve_idx = -1;
                  auto vit = vec_id_to_ve_idx.find(vec_id);
                  if (vit != vec_id_to_ve_idx.end()) {
                    ve_idx = vit->second;
                  } else {
                    ve_idx = static_cast<int>(vec_extracts.size());
                    vec_id_to_ve_idx[vec_id] = ve_idx;
                    VecExtractInfo vei;
                    vei.vec_id = vec_id;
                    vei.elem_type_id = d0->type_id();
                    vei.vec_len = vec_ty->element_count();
                    vei.orig_extracts = std::move(exts);
                    vec_extracts.push_back(std::move(vei));
                  }
                  bindings[j][op_i].role = OpRole::kVecExtractDyn;
                  bindings[j][op_i].target_idx = ve_idx;
                  continue;
                }
              }
            }
          }
        }
      }

      // Role 5: Small pure-SSA constant parameter table (at most 1 distinct
      // constant sequence across slices, N <= kMaxConstTableSlices).
      if (m <= kMaxConstTableSlices &&
          tmpl->opcode() != spv::Op::OpAccessChain &&
          tmpl->opcode() != spv::Op::OpInBoundsAccessChain) {
        const analysis::Constant* c0 =
            ctx->get_constant_mgr()->FindDeclaredConstant(id0);
        Instruction* d0 = def_use->GetDef(id0);
        if (c0 && d0 && IsSelectSupportedConstType(ctx, d0->type_id())) {
          std::vector<uint32_t> cids(m);
          cids[0] = id0;
          bool all_const = true;
          for (int k = 1; k < m; ++k) {
            uint32_t idk = body[p + k * L + j]->GetSingleWordInOperand(op_i);
            const analysis::Constant* ck =
                ctx->get_constant_mgr()->FindDeclaredConstant(idk);
            Instruction* dk = def_use->GetDef(idk);
            if (!ck || !dk || dk->type_id() != d0->type_id()) {
              all_const = false;
              break;
            }
            cids[k] = idk;
          }
          if (all_const) {
            if (!has_const_tbl) {
              has_const_tbl = true;
              const_tbl_ty = d0->type_id();
              const_tbl_s1_to_sm = std::move(cids);
            } else if (const_tbl_ty != d0->type_id() ||
                       const_tbl_s1_to_sm != cids) {
              return false;
            }
            bindings[j][op_i].role = OpRole::kConstTable;
            continue;
          }
        }
      }

      return false;
    }
  }

  // Require at least one varying parameter or recurrence.
  if (!has_iv && !has_const_tbl && recurrences.empty()) return false;

  // Attempt to extend backward with an identity-elided S_0 before p
  // (where 0 + term was constant-folded to term in iteration 0), matching
  // either a contiguous prefix [p - L0 .. p - 1] or a pure/read-only backward
  // def-use subgraph in the same basic block before p.
  bool matched_s0 = false;
  std::vector<Instruction*> s0_insts;
  std::vector<RecurrenceInfo> s0_recurrences = recurrences;
  int s0_start = p;
  int s0_inst_count = 0;
  int64_t s0_iv_base = iv_base_s1;
  uint32_t s0_const_id = 0;
  std::vector<Instruction*> s0_ve_extracts(vec_extracts.size(), nullptr);

  if (!recurrences.empty() && p >= L - static_cast<int>(recurrences.size()) &&
      (!has_const_tbl || m + 1 <= kMaxConstTableSlices)) {
    // Identify which recurrences can be identity-elided (OpFAdd with FP folding
    // allowed, or OpIAdd, adding prev_acc + internal_term).
    std::vector<int> elidable_recs;
    std::vector<int> elidable_term_j;
    for (int r = 0; r < static_cast<int>(recurrences.size()); ++r) {
      int ju = recurrences[r].j_upd;
      Instruction* uinst = body[p + ju];
      if ((uinst->opcode() == spv::Op::OpFAdd &&
           uinst->IsFloatingPointFoldingAllowed()) ||
          uinst->opcode() == spv::Op::OpIAdd) {
        if (bindings[ju].size() == 2) {
          int term_j = -1;
          if (bindings[ju][0].role == OpRole::kRecurrence &&
              bindings[ju][0].target_idx == r &&
              bindings[ju][1].role == OpRole::kInternalDef) {
            term_j = bindings[ju][1].target_idx;
          } else if (bindings[ju][1].role == OpRole::kRecurrence &&
                     bindings[ju][1].target_idx == r &&
                     bindings[ju][0].role == OpRole::kInternalDef) {
            term_j = bindings[ju][0].target_idx;
          }
          if (term_j >= 0 && term_j < ju) {
            elidable_recs.push_back(r);
            elidable_term_j.push_back(term_j);
          }
        }
      }
    }

    int num_elid = static_cast<int>(elidable_recs.size());
    if (num_elid > 0 && num_elid <= kMaxRecurrences) {
      int max_mask = (1 << num_elid);
      for (int mask = max_mask - 1; mask >= 1 && !matched_s0; --mask) {
        int E = 0;
        std::vector<bool> is_elided_j(L, false);
        std::vector<int> elided_rec_at_j(L, -1);
        std::vector<int> elided_term_for_rec(recurrences.size(), -1);
        for (int b = 0; b < num_elid; ++b) {
          if (mask & (1 << b)) {
            int r = elidable_recs[b];
            is_elided_j[recurrences[r].j_upd] = true;
            elided_rec_at_j[recurrences[r].j_upd] = r;
            elided_term_for_rec[r] = elidable_term_j[b];
            ++E;
          }
        }
        int L0 = L - E;
        if (p < L0) continue;

        auto try_validate_s0 = [&](std::vector<Instruction*>& cand_s0,
                                   bool is_contiguous, int cand_start) -> bool {
          std::unordered_set<uint32_t> s0_id_set;
          s0_id_set.reserve(static_cast<size_t>(L0) * 2);
          for (int j = 0; j < L; ++j) {
            if (is_elided_j[j]) {
              if (cand_s0[j] != nullptr) return false;
              continue;
            }
            Instruction* cur = cand_s0[j];
            if (!cur) return false;
            if (!s0_id_set.insert(cur->result_id()).second) return false;
            Instruction* tmpl = body[p + j];
            if (!IsAllowedInRerollSlice(cur) ||
                cur->opcode() != tmpl->opcode() ||
                cur->type_id() != tmpl->type_id() ||
                cur->NumInOperands() != tmpl->NumInOperands() ||
                !same_decs(tmpl->result_id(), cur->result_id())) {
              return false;
            }
            if (!is_contiguous) {
              auto pit = pos_of_id.find(cur->result_id());
              if (pit == pos_of_id.end() || pit->second >= p) return false;
              if (!IsSafeToSinkInBlock(ctx, cur, body, pit->second, p)) {
                return false;
              }
            }
          }

          // Verify recurrence connections from S_0 into S_1.
          std::vector<uint32_t> logical_s0_id(L, 0);
          for (int j = 0; j < L; ++j) {
            if (cand_s0[j]) {
              logical_s0_id[j] = cand_s0[j]->result_id();
            } else {
              int r = elided_rec_at_j[j];
              logical_s0_id[j] = cand_s0[elided_term_for_rec[r]]->result_id();
            }
          }
          for (int r = 0; r < static_cast<int>(recurrences.size()); ++r) {
            if (logical_s0_id[recurrences[r].j_upd] !=
                recurrences[r].init_val_id) {
              return false;
            }
          }

          // Validate all operand bindings on cand_s0[j].
          std::vector<RecurrenceInfo> cand_recs = recurrences;
          std::vector<bool> rec_init_set(recurrences.size(), false);
          for (int r = 0; r < static_cast<int>(recurrences.size()); ++r) {
            if (elided_term_for_rec[r] >= 0) {
              cand_recs[r].elided_in_s0 = true;
              cand_recs[r].j_term_in_s0 = elided_term_for_rec[r];
              cand_recs[r].init_val_id = 0;  // filled with zero constant later
              rec_init_set[r] = true;
            }
          }

          uint32_t cand_c0 = 0;
          bool cand_c0_set = false;
          int64_t expected_iv0 = iv_base_s1 - iv_step;
          std::vector<Instruction*> cand_ve_exts(vec_extracts.size(), nullptr);

          for (int j = 0; j < L; ++j) {
            Instruction* cur = cand_s0[j];
            if (!cur) continue;
            Instruction* tmpl = body[p + j];
            for (uint32_t op_i = 0; op_i < cur->NumInOperands(); ++op_i) {
              const OpBinding& b = bindings[j][op_i];
              switch (b.role) {
                case OpRole::kLiteral:
                  if (cur->GetInOperand(op_i) != tmpl->GetInOperand(op_i)) {
                    return false;
                  }
                  break;
                case OpRole::kInvariant:
                  if (cur->GetSingleWordInOperand(op_i) != b.invariant_id ||
                      s0_id_set.count(b.invariant_id)) {
                    return false;
                  }
                  break;
                case OpRole::kInternalDef:
                  if (cur->GetSingleWordInOperand(op_i) !=
                      logical_s0_id[b.target_idx]) {
                    return false;
                  }
                  break;
                case OpRole::kRecurrence: {
                  int r = b.target_idx;
                  uint32_t id0 = cur->GetSingleWordInOperand(op_i);
                  auto pit = pos_of_id.find(id0);
                  if (pit != pos_of_id.end() &&
                      (pit->second >= p || s0_id_set.count(id0))) {
                    return false;
                  }
                  Instruction* id0_def = def_use->GetDef(id0);
                  if (!id0_def ||
                      id0_def->type_id() != cand_recs[r].type_id) {
                    return false;
                  }
                  if (!rec_init_set[r]) {
                    cand_recs[r].init_val_id = id0;
                    rec_init_set[r] = true;
                  } else if (cand_recs[r].init_val_id != id0) {
                    return false;
                  }
                  break;
                }
                case OpRole::kInductionVar: {
                  uint32_t ty0 = 0;
                  bool sig0 = false;
                  int64_t v0 = 0;
                  if (!ExtractInt32Constant(ctx,
                                            cur->GetSingleWordInOperand(op_i),
                                            &ty0, &sig0, &v0) ||
                      (iv_ty != 0 && ty0 != iv_ty) || v0 != expected_iv0) {
                    return false;
                  }
                  break;
                }
                case OpRole::kVecExtractDyn: {
                  const auto& vei = vec_extracts[b.target_idx];
                  if (s0_id_set.count(vei.vec_id)) return false;
                  uint32_t id0 = cur->GetSingleWordInOperand(op_i);
                  if (s0_id_set.count(id0)) return false;
                  Instruction* d0 = def_use->GetDef(id0);
                  if (!d0 || d0->opcode() != spv::Op::OpCompositeExtract ||
                      d0->NumInOperands() != 2 ||
                      d0->GetSingleWordInOperand(0) != vei.vec_id ||
                      d0->type_id() != vei.elem_type_id ||
                      expected_iv0 < 0 ||
                      expected_iv0 >= static_cast<int64_t>(vei.vec_len) ||
                      static_cast<int64_t>(d0->GetSingleWordInOperand(1)) !=
                          expected_iv0 ||
                      !same_decs(vei.orig_extracts[0]->result_id(), id0)) {
                    return false;
                  }
                  cand_ve_exts[b.target_idx] = d0;
                  break;
                }
                case OpRole::kConstTable: {
                  uint32_t id0 = cur->GetSingleWordInOperand(op_i);
                  const analysis::Constant* c0 =
                      ctx->get_constant_mgr()->FindDeclaredConstant(id0);
                  Instruction* d0 = def_use->GetDef(id0);
                  if (!c0 || !d0 || d0->type_id() != const_tbl_ty) {
                    return false;
                  }
                  if (!cand_c0_set) {
                    cand_c0 = id0;
                    cand_c0_set = true;
                  } else if (cand_c0 != id0) {
                    return false;
                  }
                  break;
                }
              }
            }
          }

          for (int r = 0; r < static_cast<int>(recurrences.size()); ++r) {
            if (!rec_init_set[r]) return false;
          }
          if (has_const_tbl && !cand_c0_set) return false;

          matched_s0 = true;
          s0_insts = std::move(cand_s0);
          s0_recurrences = std::move(cand_recs);
          s0_start = cand_start;
          s0_inst_count = L0;
          s0_iv_base = expected_iv0;
          s0_const_id = cand_c0;
          s0_ve_extracts = std::move(cand_ve_exts);
          return true;
        };

        // Strategy A: Contiguous S_0 at [p - L0 .. p - 1].
        {
          std::vector<Instruction*> cand_s0(L, nullptr);
          int q = p - L0;
          for (int j = 0; j < L; ++j) {
            if (is_elided_j[j]) continue;
            cand_s0[j] = body[q++];
          }
          if (q == p && try_validate_s0(cand_s0, /*is_contiguous=*/true,
                                        p - L0)) {
            break;
          }
        }

        // Strategy B: Backward def-use subgraph match in body[0 .. p - 1],
        // allowing S_0 to be reordered or interleaved with independent pure
        // preheader computations.
        {
          std::vector<Instruction*> cand_s0(L, nullptr);
          bool dag_ok = true;
          int min_pos = p;
          for (int r = 0; r < static_cast<int>(recurrences.size()); ++r) {
            int seed_j = (elided_term_for_rec[r] >= 0) ? elided_term_for_rec[r]
                                                       : recurrences[r].j_upd;
            auto pit = pos_of_id.find(recurrences[r].init_val_id);
            if (pit == pos_of_id.end() || pit->second >= p) {
              dag_ok = false;
              break;
            }
            Instruction* seed_inst = body[pit->second];
            if (cand_s0[seed_j] && cand_s0[seed_j] != seed_inst) {
              dag_ok = false;
              break;
            }
            cand_s0[seed_j] = seed_inst;
            min_pos = std::min(min_pos, pit->second);
          }

          for (int j = L - 1; j >= 0 && dag_ok; --j) {
            if (is_elided_j[j]) continue;
            Instruction* cur = cand_s0[j];
            if (!cur) {
              dag_ok = false;
              break;
            }
            Instruction* tmpl = body[p + j];
            if (cur->opcode() != tmpl->opcode() ||
                cur->NumInOperands() != tmpl->NumInOperands()) {
              dag_ok = false;
              break;
            }
            for (uint32_t op_i = 0; op_i < cur->NumInOperands(); ++op_i) {
              const OpBinding& b = bindings[j][op_i];
              if (b.role != OpRole::kInternalDef) continue;
              int j_target = b.target_idx;
              if (is_elided_j[j_target]) {
                j_target = elided_term_for_rec[elided_rec_at_j[j_target]];
              }
              uint32_t op_id = cur->GetSingleWordInOperand(op_i);
              auto pit = pos_of_id.find(op_id);
              if (pit == pos_of_id.end() || pit->second >= p) {
                dag_ok = false;
                break;
              }
              Instruction* op_inst = body[pit->second];
              if (cand_s0[j_target] && cand_s0[j_target] != op_inst) {
                dag_ok = false;
                break;
              }
              cand_s0[j_target] = op_inst;
              min_pos = std::min(min_pos, pit->second);
            }
          }

          if (dag_ok &&
              try_validate_s0(cand_s0, /*is_contiguous=*/false, min_pos)) {
            break;
          }
        }
      }
    }
  }

  if (matched_s0) {
    for (size_t ve_i = 0; ve_i < vec_extracts.size(); ++ve_i) {
      if (s0_ve_extracts[ve_i]) {
        vec_extracts[ve_i].orig_extracts.push_back(s0_ve_extracts[ve_i]);
      }
    }
  }

  int N = matched_s0 ? (m + 1) : m;
  if (N < 3) return false;

  int start_pos = matched_s0 ? s0_start : p;
  int end_pos = p + m * L;
  int old_insts = (matched_s0 ? s0_inst_count : 0) + m * L;

  // Assemble full slice table slices[0..N-1][0..L-1].
  std::vector<std::vector<Instruction*>> slices(N,
                                                std::vector<Instruction*>(L));
  int k_off = 0;
  if (matched_s0) {
    slices[0] = std::move(s0_insts);
    k_off = 1;
  }
  for (int k = 0; k < m; ++k) {
    for (int j = 0; j < L; ++j) {
      slices[k + k_off][j] = body[p + k * L + j];
    }
  }

  std::vector<RecurrenceInfo> final_recs =
      matched_s0 ? std::move(s0_recurrences) : std::move(recurrences);

  // Check induction variable end value does not overflow 32-bit integer range.
  int64_t final_iv_base = matched_s0 ? s0_iv_base : iv_base_s1;
  int64_t final_iv_step = has_iv ? iv_step : 1;
  int64_t final_iv_end =
      final_iv_base + static_cast<int64_t>(N) * final_iv_step;
  if (has_iv) {
    if (iv_signed) {
      if (final_iv_base < std::numeric_limits<int32_t>::min() ||
          final_iv_base > std::numeric_limits<int32_t>::max() ||
          final_iv_end < std::numeric_limits<int32_t>::min() ||
          final_iv_end > std::numeric_limits<int32_t>::max()) {
        return false;
      }
    } else {
      if (final_iv_base < 0 || final_iv_end < 0 ||
          final_iv_base > std::numeric_limits<uint32_t>::max() ||
          final_iv_end > std::numeric_limits<uint32_t>::max()) {
        return false;
      }
    }
  }

  // Strict live-out check:
  // No instruction inside slice k < N-1 may have any value user outside slice k
  // except at the exact recurrence slot(s) in slice k+1.
  // Any live-out from slice N-1 must not be an opaque handle.
  std::unordered_map<uint32_t, std::pair<int, int>> inst_to_kj;
  inst_to_kj.reserve(static_cast<size_t>(old_insts));
  for (int k = 0; k < N; ++k) {
    for (int j = 0; j < L; ++j) {
      if (slices[k][j]) {
        inst_to_kj[slices[k][j]->result_id()] = {k, j};
      }
    }
  }

  // Build map from (slice k, inst_id) -> set of allowed recurrence (j, op_i) in
  // slice k+1.
  std::unordered_set<uint32_t> rec_jupd_set;
  for (const auto& ri : final_recs) rec_jupd_set.insert(ri.j_upd);

  for (int k = 0; k < N; ++k) {
    for (int j = 0; j < L; ++j) {
      Instruction* inst = slices[k][j];
      if (!inst) continue;
      bool is_rec_out = (rec_jupd_set.count(j) != 0);
      // In S_0, if a recurrence r was elided, its output is actually at
      // j_term_in_s0.
      if (k == 0 && matched_s0) {
        for (const auto& ri : final_recs) {
          if (ri.elided_in_s0 && ri.j_term_in_s0 == j) {
            is_rec_out = true;
            break;
          }
        }
      }

      bool users_ok = def_use->WhileEachUser(inst, [&](Instruction* user) {
        if (IsIgnoredMetaUser(user)) return true;
        auto uit = inst_to_kj.find(user->result_id());
        if (uit != inst_to_kj.end()) {
          int uk = uit->second.first;
          int uj = uit->second.second;
          if (uk == k) return true;  // Intra-slice use.
          if (uk == k + 1 && is_rec_out) {
            // Verify every reference to inst inside user is a kRecurrence slot
            // for this exact recurrence.
            for (uint32_t op_i = 0; op_i < user->NumInOperands(); ++op_i) {
              const Operand& op = user->GetInOperand(op_i);
              if (spvIsIdType(op.type) && op.words[0] == inst->result_id()) {
                if (bindings[uj][op_i].role != OpRole::kRecurrence) {
                  return false;
                }
              }
            }
            return true;
          }
          return false;
        }
        // User is outside all slices: allowed ONLY from the final slice N-1,
        // and only if inst is not an opaque handle.
        if (k == N - 1 && !IsOpaqueHandleInst(def_use, inst)) {
          return true;
        }
        return false;
      });
      if (!users_ok) return false;
    }
  }

  // Estimate new instruction count and require net savings >= kMinNetInstSavings.
  int select_overhead = has_const_tbl ? (2 * (N - 1)) : 0;
  int new_insts = L + 6 + static_cast<int>(final_recs.size()) +
                  static_cast<int>(vec_extracts.size()) + select_overhead;
  int net_savings = old_insts - new_insts;
  if (net_savings < kMinNetInstSavings) return false;

  out_cand->L = L;
  out_cand->N = N;
  out_cand->start_pos = start_pos;
  out_cand->end_pos = end_pos;
  out_cand->net_savings = net_savings;
  out_cand->slices = std::move(slices);
  out_cand->bindings = std::move(bindings);
  out_cand->recurrences = std::move(final_recs);
  out_cand->has_iv_slot = has_iv;
  out_cand->iv_type_id = iv_ty;
  out_cand->iv_is_signed = iv_signed;
  out_cand->iv_base = final_iv_base;
  out_cand->iv_step = final_iv_step;
  out_cand->has_const_table = has_const_tbl;
  out_cand->const_table_type_id = const_tbl_ty;
  out_cand->const_table_ids.clear();
  if (has_const_tbl) {
    if (matched_s0) out_cand->const_table_ids.push_back(s0_const_id);
    out_cand->const_table_ids.insert(out_cand->const_table_ids.end(),
                                     const_tbl_s1_to_sm.begin(),
                                     const_tbl_s1_to_sm.end());
  }
  out_cand->vec_extracts = std::move(vec_extracts);
  return true;
}

uint32_t CloneOpaqueHandleIntoBlock(
    IRContext* ctx, uint32_t orig_id, BasicBlock* target_bb,
    Instruction* insert_before,
    std::unordered_map<uint32_t, uint32_t>* local_cache) {
  auto cit = local_cache->find(orig_id);
  if (cit != local_cache->end()) return cit->second;

  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
  Instruction* orig = def_use->GetDef(orig_id);
  if (!orig || !IsOpaqueHandleInst(def_use, orig)) return orig_id;
  if (ctx->get_instr_block(orig) == target_bb) return orig_id;

  // Clone operand opaque handles first (e.g. OpLoad of Image/Sampler before
  // OpSampledImage).
  Instruction::OperandList ops;
  ops.reserve(orig->NumInOperands());
  for (uint32_t i = 0; i < orig->NumInOperands(); ++i) {
    Operand op = orig->GetInOperand(i);
    if (spvIsIdType(op.type)) {
      uint32_t mapped = CloneOpaqueHandleIntoBlock(ctx, op.words[0], target_bb,
                                                   insert_before, local_cache);
      if (mapped == 0) return 0;
      op.words[0] = mapped;
    }
    ops.push_back(std::move(op));
  }

  uint32_t new_id = ctx->TakeNextId();
  if (new_id == 0) return 0;
  std::unique_ptr<Instruction> cloned(
      new Instruction(ctx, orig->opcode(), orig->type_id(), new_id,
                      std::move(ops)));
  Instruction* added = nullptr;
  if (insert_before) {
    added = insert_before->InsertBefore(std::move(cloned));
  } else {
    added = cloned.get();
    target_bb->AddInstruction(std::move(cloned));
  }
  def_use->AnalyzeInstDefUse(added);
  ctx->set_instr_block(added, target_bb);
  ctx->get_decoration_mgr()->CloneDecorations(orig_id, new_id);
  (*local_cache)[orig_id] = new_id;
  return new_id;
}

void DecomposeColumnExtractedMatrixLoads(IRContext* ctx, BasicBlock* bb) {
  analysis::DefUseManager* def_use = ctx->get_def_use_mgr();
  analysis::TypeManager* type_mgr = ctx->get_type_mgr();
  analysis::DecorationManager* dec_mgr = ctx->get_decoration_mgr();

  std::vector<Instruction*> loads;
  for (Instruction& inst : *bb) {
    if (inst.opcode() == spv::Op::OpLoad && inst.NumInOperands() == 1) {
      loads.push_back(&inst);
    }
  }
  if (loads.empty()) return;

  uint32_t uint_ty_id = 0;
  for (Instruction* load : loads) {
    if (load->opcode() == spv::Op::OpNop) continue;
    const analysis::Type* load_ty = type_mgr->GetType(load->type_id());
    const analysis::Matrix* mat_ty = load_ty ? load_ty->AsMatrix() : nullptr;
    if (!mat_ty) continue;
    const analysis::Vector* col_vec_ty =
        mat_ty->element_type() ? mat_ty->element_type()->AsVector() : nullptr;
    if (!col_vec_ty) continue;
    uint32_t num_cols = mat_ty->element_count();
    uint32_t total_scalars = num_cols * col_vec_ty->element_count();
    if (num_cols < 3 || total_scalars < 12) continue;

    Instruction* ptr = def_use->GetDef(load->GetSingleWordInOperand(0));
    if (!ptr) continue;
    Instruction* ptr_ty_inst = def_use->GetDef(ptr->type_id());
    if (!ptr_ty_inst || ptr_ty_inst->opcode() != spv::Op::OpTypePointer) {
      continue;
    }
    auto sc = static_cast<spv::StorageClass>(
        ptr_ty_inst->GetSingleWordInOperand(0));
    if (!IsReadOnlyStorageClass(sc)) continue;

    // Require ALL non-meta users of |load| to be distinct single-column
    // OpCompositeExtract instructions in the same basic block.
    std::vector<Instruction*> extracts;
    uint32_t seen_cols = 0;
    bool all_extracts = true;
    uint32_t col_ty_id = 0;
    def_use->WhileEachUser(load, [&](Instruction* u) {
      if (IsIgnoredMetaUser(u)) return true;
      if (u->opcode() != spv::Op::OpCompositeExtract ||
          u->NumInOperands() != 2 || ctx->get_instr_block(u) != bb) {
        all_extracts = false;
        return false;
      }
      uint32_t col = u->GetSingleWordInOperand(1);
      if (col >= num_cols || (seen_cols & (1u << col))) {
        all_extracts = false;
        return false;
      }
      seen_cols |= (1u << col);
      col_ty_id = u->type_id();
      extracts.push_back(u);
      return true;
    });
    if (!all_extracts || extracts.size() < 2 || col_ty_id == 0) continue;

    if (uint_ty_id == 0) {
      analysis::Integer uint32_ty(32, false);
      uint_ty_id = type_mgr->GetTypeInstruction(&uint32_ty);
      if (uint_ty_id == 0) return;
    }
    const analysis::Type* col_type = type_mgr->GetType(col_ty_id);
    if (!col_type) continue;
    analysis::Pointer ptr_col_type(col_type, sc);
    uint32_t ptr_col_ty_id = type_mgr->GetTypeInstruction(&ptr_col_type);
    if (ptr_col_ty_id == 0) continue;

    const bool can_extend_ac =
        (ptr->opcode() == spv::Op::OpAccessChain ||
         ptr->opcode() == spv::Op::OpInBoundsAccessChain);

    for (Instruction* ex : extracts) {
      uint32_t col = ex->GetSingleWordInOperand(1);
      uint32_t col_const_id = GetOrCreateInt32Constant(ctx, uint_ty_id, col);
      uint32_t ac_id = ctx->TakeNextId();
      uint32_t col_load_id = ctx->TakeNextId();
      if (col_const_id == 0 || ac_id == 0 || col_load_id == 0) return;

      // Sink column load right before its unique in-block user if it has one
      // (minimizing live range), otherwise emit right before |ex|.
      Instruction* insert_before = ex;
      Instruction* sole_user = nullptr;
      int user_cnt = 0;
      def_use->WhileEachUser(ex, [&](Instruction* u) {
        if (IsIgnoredMetaUser(u)) return true;
        ++user_cnt;
        sole_user = u;
        return user_cnt <= 1;
      });
      if (user_cnt == 1 && sole_user && ctx->get_instr_block(sole_user) == bb &&
          sole_user->opcode() != spv::Op::OpPhi) {
        insert_before = sole_user;
      }

      Instruction::OperandList ac_ops;
      if (can_extend_ac) {
        ac_ops.reserve(ptr->NumInOperands() + 1);
        for (uint32_t i = 0; i < ptr->NumInOperands(); ++i) {
          ac_ops.push_back(ptr->GetInOperand(i));
        }
      } else {
        ac_ops.reserve(2);
        ac_ops.push_back({SPV_OPERAND_TYPE_ID, {ptr->result_id()}});
      }
      ac_ops.push_back({SPV_OPERAND_TYPE_ID, {col_const_id}});

      std::unique_ptr<Instruction> ac_inst(new Instruction(
          ctx,
          can_extend_ac ? ptr->opcode() : spv::Op::OpAccessChain,
          ptr_col_ty_id, ac_id, std::move(ac_ops)));
      Instruction* added_ac = insert_before->InsertBefore(std::move(ac_inst));
      def_use->AnalyzeInstDefUse(added_ac);
      ctx->set_instr_block(added_ac, bb);

      std::unique_ptr<Instruction> ld_inst(new Instruction(
          ctx, spv::Op::OpLoad, col_ty_id, col_load_id,
          {{SPV_OPERAND_TYPE_ID, {ac_id}}}));
      Instruction* added_ld = insert_before->InsertBefore(std::move(ld_inst));
      added_ld->UpdateDebugInfoFrom(ex);
      def_use->AnalyzeInstDefUse(added_ld);
      ctx->set_instr_block(added_ld, bb);
      dec_mgr->CloneDecorations(ex->result_id(), col_load_id);

      ctx->ReplaceAllUsesWith(ex->result_id(), col_load_id);
      ctx->KillInst(ex);
    }

    ctx->KillInst(load);
    if (can_extend_ac && ctx->get_instr_block(ptr) == bb) {
      bool ptr_used = false;
      def_use->WhileEachUser(ptr, [&](Instruction* u) {
        if (!IsIgnoredMetaUser(u)) {
          ptr_used = true;
          return false;
        }
        return true;
      });
      if (!ptr_used) ctx->KillInst(ptr);
    }
  }
}

}  // namespace

Pass::Status LoopRerollPass::Process() {
  if (!context()->get_feature_mgr()->HasCapability(spv::Capability::Shader)) {
    return Status::SuccessWithoutChange;
  }

  bool modified = false;
  for (Function& func : *get_module()) {
    if (func.IsDeclaration() || func.begin() == func.end()) continue;
    if (RerollFunction(&func)) {
      modified = true;
    }
    if (context()->id_overflow()) {
      return Status::Failure;
    }
  }
  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

bool LoopRerollPass::RerollFunction(Function* func) {
  bool modified = false;
  // Collect initial blocks; when a block splits into bb -> header -> continue
  // -> merge, only merge (located at bb's iterator + 3) needs further scanning.
  std::vector<BasicBlock*> worklist;
  for (BasicBlock& bb : *func) worklist.push_back(&bb);
  std::reverse(worklist.begin(), worklist.end());

  while (!worklist.empty()) {
    BasicBlock* bb = worklist.back();
    worklist.pop_back();
    if (RerollOneInBlock(func, bb)) {
      modified = true;
      // After splitting bb, the newly created blocks immediately follow bb in
      // func: bb -> header -> continue -> merge. Queue merge for any remaining
      // unrolled loops in the tail of the original block.
      for (auto bi = func->begin(); bi != func->end(); ++bi) {
        if (&*bi == bb) {
          ++bi;  // header
          if (bi != func->end()) ++bi;  // continue
          if (bi != func->end()) ++bi;  // merge
          if (bi != func->end()) worklist.push_back(&*bi);
          break;
        }
      }
    }
    if (context()->id_overflow()) return modified;
  }
  if (modified) {
    context()->InvalidateAnalysesExceptFor(
        IRContext::kAnalysisDefUse | IRContext::kAnalysisInstrToBlockMapping |
        IRContext::kAnalysisDecorations | IRContext::kAnalysisConstants |
        IRContext::kAnalysisTypes | IRContext::kAnalysisDebugInfo);
  }
  return modified;
}

bool LoopRerollPass::RerollOneInBlock(Function* func, BasicBlock* bb) {
  // Collect body instructions (excluding leading OpPhi/OpVariable and trailing
  // merge/terminator).
  Instruction* term = bb->terminator();
  Instruction* merge = bb->GetMergeInst();
  if (!term) return false;
  // Never split a loop header block (whose OpLoopMerge must stay on the block
  // targeted by the loop backedge).
  if (merge && merge->opcode() == spv::Op::OpLoopMerge) return false;

  std::vector<Instruction*> body;
  for (Instruction& inst : *bb) {
    if (&inst == merge || &inst == term) break;
    if (inst.opcode() == spv::Op::OpPhi ||
        inst.opcode() == spv::Op::OpVariable) {
      continue;
    }
    body.push_back(&inst);
  }

  const int M = static_cast<int>(body.size());
  if (M < kMinSliceLen * 3) return false;

  std::vector<uint64_t> sig(M);
  std::unordered_map<uint32_t, int> pos_of_id;
  pos_of_id.reserve(static_cast<size_t>(M) * 2);
  for (int i = 0; i < M; ++i) {
    sig[i] = ComputeInstSig(body[i]);
    if (body[i]->result_id() != 0) {
      pos_of_id[body[i]->result_id()] = i;
    }
  }

  // Index positions by signature and remember each index's slot so inner loops
  // only visit q > p directly without scanning earlier occurrences.
  std::unordered_map<uint64_t, std::vector<int>> sig_positions;
  sig_positions.reserve(static_cast<size_t>(M));
  std::vector<size_t> pos_slot(M, 0);
  for (int i = 0; i < M; ++i) {
    auto& vec = sig_positions[sig[i]];
    pos_slot[i] = vec.size();
    vec.push_back(i);
  }

  RerollCandidate best;
  bool found = false;

  for (int p = 0; !found && p <= M - 2 * kMinSliceLen; ++p) {
    if (!IsAllowedInRerollSlice(body[p])) continue;
    const auto& positions = sig_positions[sig[p]];
    size_t start_slot = pos_slot[p] + 1;
    if (start_slot >= positions.size()) continue;

    for (size_t si = start_slot; si < positions.size(); ++si) {
      int q = positions[si];
      int L = q - p;
      if (L < kMinSliceLen) continue;
      if (L > kMaxSliceLen) break;
      if (p + 2 * L > M) break;

      // Quick 3-point signature filter before full comparison.
      if (sig[p + L - 1] != sig[p + 2 * L - 1] ||
          sig[p + L / 2] != sig[p + L + L / 2]) {
        continue;
      }

      bool match = true;
      for (int j = 1; j < L - 1; ++j) {
        if (sig[p + j] != sig[p + L + j]) {
          match = false;
          break;
        }
      }
      if (!match) continue;

      // Greedily count consecutive signature-matching slices S_1..S_m.
      int m = 2;
      while (p + (m + 1) * L <= M) {
        bool next_ok = true;
        for (int j = 0; j < L; ++j) {
          if (sig[p + j] != sig[p + m * L + j]) {
            next_ok = false;
            break;
          }
        }
        if (!next_ok) break;
        ++m;
      }

      // Validate from the largest m downward; stop at the first valid minimal
      // period L (which maximizes trip count and avoids redundant multiple-L
      // checks), then emit immediately and let the worklist scan merge_bb.
      for (int try_m = m; try_m >= 2; --try_m) {
        RerollCandidate cand;
        if (ValidateCandidate(context(), body, pos_of_id, p, L, try_m, &cand)) {
          best = std::move(cand);
          found = true;
          break;
        }
      }
      if (found) break;
    }
  }

  if (!found) return false;

  // Resolve required types & constants BEFORE mutating IR.
  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  analysis::TypeManager* type_mgr = context()->get_type_mgr();
  analysis::DecorationManager* dec_mgr = context()->get_decoration_mgr();

  uint32_t iv_ty_id = best.iv_type_id;
  bool iv_signed = best.iv_is_signed;
  if (!best.has_iv_slot) {
    analysis::Integer sint32(32, true);
    iv_ty_id = type_mgr->GetTypeInstruction(&sint32);
    iv_signed = true;
  } else if (iv_ty_id == 0) {
    analysis::Integer uint32_ty(32, false);
    iv_ty_id = type_mgr->GetTypeInstruction(&uint32_ty);
    iv_signed = false;
  }
  analysis::Bool bool_ty;
  uint32_t bool_ty_id = type_mgr->GetTypeInstruction(&bool_ty);
  if (iv_ty_id == 0 || bool_ty_id == 0) return false;

  int64_t iv_init_val = best.has_iv_slot ? best.iv_base : 0;
  int64_t iv_step_val = best.has_iv_slot ? best.iv_step : 1;
  int64_t iv_end_val =
      iv_init_val + static_cast<int64_t>(best.N) * iv_step_val;

  uint32_t iv_init_const = GetOrCreateInt32Constant(
      context(), iv_ty_id, static_cast<uint32_t>(iv_init_val));
  uint32_t iv_step_const = GetOrCreateInt32Constant(
      context(), iv_ty_id, static_cast<uint32_t>(iv_step_val));
  uint32_t iv_end_const = GetOrCreateInt32Constant(
      context(), iv_ty_id, static_cast<uint32_t>(iv_end_val));
  if (iv_init_const == 0 || iv_step_const == 0 || iv_end_const == 0) {
    return false;
  }

  // Ensure zero constants exist for any identity-elided recurrences.
  for (auto& ri : best.recurrences) {
    if (ri.elided_in_s0) {
      ri.init_val_id = GetOrCreateZeroConstant(context(), ri.type_id);
      if (ri.init_val_id == 0) return false;
    }
  }

  // Ensure comparison constants exist for optional constant table.
  std::vector<uint32_t> const_tbl_iv_consts;
  uint32_t const_tbl_bool_vec_ty = 0;
  const bool allow_scalar_vec_select =
      context()->module()->version() >= 0x00010400u;
  if (best.has_const_table) {
    const_tbl_iv_consts.resize(best.N, 0);
    for (int k = 1; k < best.N; ++k) {
      int64_t kv = iv_init_val + static_cast<int64_t>(k) * iv_step_val;
      const_tbl_iv_consts[k] = GetOrCreateInt32Constant(
          context(), iv_ty_id, static_cast<uint32_t>(kv));
      if (const_tbl_iv_consts[k] == 0) return false;
    }
    if (!allow_scalar_vec_select) {
      const analysis::Type* cty = type_mgr->GetType(best.const_table_type_id);
      if (const analysis::Vector* vty = cty ? cty->AsVector() : nullptr) {
        analysis::Vector bvty(&bool_ty, vty->element_count());
        const_tbl_bool_vec_ty = type_mgr->GetTypeInstruction(&bvty);
        if (const_tbl_bool_vec_ty == 0) return false;
      }
    }
  }

  // Allocate label IDs and core SSA IDs.
  uint32_t header_id = context()->TakeNextId();
  uint32_t continue_id = context()->TakeNextId();
  uint32_t merge_id = context()->TakeNextId();
  uint32_t iv_phi_id = context()->TakeNextId();
  uint32_t iv_next_id = context()->TakeNextId();
  uint32_t cmp_id = context()->TakeNextId();
  if (header_id == 0 || continue_id == 0 || merge_id == 0 || iv_phi_id == 0 ||
      iv_next_id == 0 || cmp_id == 0) {
    return false;
  }

  std::vector<uint32_t> rec_phi_ids(best.recurrences.size(), 0);
  for (size_t r = 0; r < best.recurrences.size(); ++r) {
    rec_phi_ids[r] = context()->TakeNextId();
    if (rec_phi_ids[r] == 0) return false;
  }

  std::vector<uint32_t> body_ids(best.L, 0);
  for (int j = 0; j < best.L; ++j) {
    body_ids[j] = context()->TakeNextId();
    if (body_ids[j] == 0) return false;
  }

  // Collect tail instructions in bb AFTER best.end_pos (including merge & term).
  Instruction* last_slice_inst = body[best.end_pos - 1];
  std::vector<Instruction*> tail_insts;
  for (Instruction* cur = last_slice_inst->NextNode(); cur != nullptr;
       cur = cur->NextNode()) {
    tail_insts.push_back(cur);
  }

  // Create header, continue, and merge basic blocks and insert after bb in RPO.
  auto make_block = [&](uint32_t label_id, BasicBlock* after_bb) -> BasicBlock* {
    std::unique_ptr<Instruction> lbl(
        new Instruction(context(), spv::Op::OpLabel, 0, label_id, {}));
    std::unique_ptr<BasicBlock> new_bb(new BasicBlock(std::move(lbl)));
    new_bb->SetParent(func);
    BasicBlock* raw = func->InsertBasicBlockAfter(std::move(new_bb), after_bb);
    raw->SetParent(func);
    def_use->AnalyzeInstDefUse(raw->GetLabelInst());
    context()->set_instr_block(raw->GetLabelInst(), raw);
    return raw;
  };

  BasicBlock* header_bb = make_block(header_id, bb);
  BasicBlock* continue_bb = make_block(continue_id, header_bb);
  BasicBlock* merge_bb = make_block(merge_id, continue_bb);

  // Move tail instructions from bb into merge_bb.
  for (Instruction* tinst : tail_insts) {
    tinst->RemoveFromList();
    merge_bb->AddInstruction(std::unique_ptr<Instruction>(tinst));
    context()->set_instr_block(tinst, merge_bb);
  }

  // Update OpPhi incoming blocks in every successor of merge_bb: bb->id() ->
  // merge_id.
  uint32_t old_bb_id = bb->id();
  std::unordered_set<uint32_t> updated_succs;
  merge_bb->ForEachSuccessorLabel([&](uint32_t* succ_label_id) {
    if (!updated_succs.insert(*succ_label_id).second) return;
    BasicBlock* succ_bb = context()->get_instr_block(*succ_label_id);
    if (!succ_bb) return;
    succ_bb->ForEachPhiInst([&](Instruction* phi) {
      bool changed_phi = false;
      for (uint32_t i = 1; i < phi->NumInOperands(); i += 2) {
        if (phi->GetSingleWordInOperand(i) == old_bb_id) {
          phi->SetInOperand(i, {merge_id});
          changed_phi = true;
        }
      }
      if (changed_phi) context()->UpdateDefUse(phi);
    });
  });

  // Helper to append and register a newly constructed instruction in a block.
  auto emit_inst = [&](BasicBlock* target_bb, spv::Op op, uint32_t ty_id,
                       uint32_t res_id,
                       Instruction::OperandList ops) -> Instruction* {
    std::unique_ptr<Instruction> ni(
        new Instruction(context(), op, ty_id, res_id, std::move(ops)));
    Instruction* raw = ni.get();
    target_bb->AddInstruction(std::move(ni));
    def_use->AnalyzeInstDefUse(raw);
    context()->set_instr_block(raw, target_bb);
    return raw;
  };

  // Emit header OpPhis: %iv and each recurrence %acc_r.
  emit_inst(header_bb, spv::Op::OpPhi, iv_ty_id, iv_phi_id,
            {{SPV_OPERAND_TYPE_ID, {iv_init_const}},
             {SPV_OPERAND_TYPE_ID, {old_bb_id}},
             {SPV_OPERAND_TYPE_ID, {iv_next_id}},
             {SPV_OPERAND_TYPE_ID, {continue_id}}});

  for (size_t r = 0; r < best.recurrences.size(); ++r) {
    const auto& ri = best.recurrences[r];
    emit_inst(header_bb, spv::Op::OpPhi, ri.type_id, rec_phi_ids[r],
              {{SPV_OPERAND_TYPE_ID, {ri.init_val_id}},
               {SPV_OPERAND_TYPE_ID, {old_bb_id}},
               {SPV_OPERAND_TYPE_ID, {body_ids[ri.j_upd]}},
               {SPV_OPERAND_TYPE_ID, {continue_id}}});
  }

  // Emit optional pure-SSA constant selection chain in header_bb.
  uint32_t const_sel_id = 0;
  if (best.has_const_table) {
    const_sel_id = best.const_table_ids[0];
    for (int k = 1; k < best.N; ++k) {
      uint32_t eq_id = context()->TakeNextId();
      uint32_t sel_id = context()->TakeNextId();
      if (eq_id == 0 || sel_id == 0) return false;
      emit_inst(header_bb, spv::Op::OpIEqual, bool_ty_id, eq_id,
                {{SPV_OPERAND_TYPE_ID, {iv_phi_id}},
                 {SPV_OPERAND_TYPE_ID, {const_tbl_iv_consts[k]}}});
      uint32_t cond_for_sel = eq_id;
      if (const_tbl_bool_vec_ty != 0) {
        uint32_t splat_id = context()->TakeNextId();
        if (splat_id == 0) return false;
        const analysis::Vector* vty =
            type_mgr->GetType(best.const_table_type_id)->AsVector();
        Instruction::OperandList sops;
        sops.reserve(vty->element_count());
        for (uint32_t c = 0; c < vty->element_count(); ++c) {
          sops.push_back({SPV_OPERAND_TYPE_ID, {eq_id}});
        }
        emit_inst(header_bb, spv::Op::OpCompositeConstruct,
                  const_tbl_bool_vec_ty, splat_id, std::move(sops));
        cond_for_sel = splat_id;
      }
      emit_inst(header_bb, spv::Op::OpSelect, best.const_table_type_id, sel_id,
                {{SPV_OPERAND_TYPE_ID, {cond_for_sel}},
                 {SPV_OPERAND_TYPE_ID, {best.const_table_ids[k]}},
                 {SPV_OPERAND_TYPE_ID, {const_sel_id}}});
      const_sel_id = sel_id;
    }
  }

  // Emit dynamic vector extracts indexed by %iv in header_bb.
  std::vector<uint32_t> vec_ext_ids(best.vec_extracts.size(), 0);
  for (size_t ve_i = 0; ve_i < best.vec_extracts.size(); ++ve_i) {
    const auto& vei = best.vec_extracts[ve_i];
    uint32_t ex_id = context()->TakeNextId();
    if (ex_id == 0) return false;
    Instruction* added_ex = emit_inst(
        header_bb, spv::Op::OpVectorExtractDynamic, vei.elem_type_id, ex_id,
        {{SPV_OPERAND_TYPE_ID, {vei.vec_id}},
         {SPV_OPERAND_TYPE_ID, {iv_phi_id}}});
    if (!vei.orig_extracts.empty() && vei.orig_extracts[0]) {
      added_ex->UpdateDebugInfoFrom(vei.orig_extracts[0]);
      dec_mgr->CloneDecorations(vei.orig_extracts[0]->result_id(), ex_id);
    }
    vec_ext_ids[ve_i] = ex_id;
  }

  // Clone loop body instructions from full template slice S_1 (which is
  // best.slices[best.N - 1], guaranteed complete with no elisions).
  std::unordered_map<uint32_t, uint32_t> header_opaque_cache;
  const auto& tmpl_slice = best.slices[best.N - 1];

  for (int j = 0; j < best.L; ++j) {
    Instruction* tmpl = tmpl_slice[j];
    Instruction::OperandList ops;
    ops.reserve(tmpl->NumInOperands());
    for (uint32_t op_i = 0; op_i < tmpl->NumInOperands(); ++op_i) {
      const OpBinding& b = best.bindings[j][op_i];
      switch (b.role) {
        case OpRole::kLiteral:
          ops.push_back(tmpl->GetInOperand(op_i));
          break;
        case OpRole::kInternalDef:
          ops.push_back({SPV_OPERAND_TYPE_ID, {body_ids[b.target_idx]}});
          break;
        case OpRole::kInvariant: {
          uint32_t id = b.invariant_id;
          Instruction* inv_def = def_use->GetDef(id);
          if (inv_def && IsOpaqueHandleInst(def_use, inv_def)) {
            id = CloneOpaqueHandleIntoBlock(context(), id, header_bb, nullptr,
                                            &header_opaque_cache);
            if (id == 0) return false;
          }
          ops.push_back({SPV_OPERAND_TYPE_ID, {id}});
          break;
        }
        case OpRole::kRecurrence:
          ops.push_back({SPV_OPERAND_TYPE_ID, {rec_phi_ids[b.target_idx]}});
          break;
        case OpRole::kInductionVar:
          ops.push_back({SPV_OPERAND_TYPE_ID, {iv_phi_id}});
          break;
        case OpRole::kVecExtractDyn:
          ops.push_back({SPV_OPERAND_TYPE_ID, {vec_ext_ids[b.target_idx]}});
          break;
        case OpRole::kConstTable:
          ops.push_back({SPV_OPERAND_TYPE_ID, {const_sel_id}});
          break;
      }
    }
    Instruction* added = emit_inst(header_bb, tmpl->opcode(), tmpl->type_id(),
                                   body_ids[j], std::move(ops));
    added->UpdateDebugInfoFrom(tmpl);
    dec_mgr->CloneDecorations(tmpl->result_id(), body_ids[j]);
  }

  // Terminate header_bb with OpLoopMerge %merge %continue None + OpBranch.
  emit_inst(header_bb, spv::Op::OpLoopMerge, 0, 0,
            {{SPV_OPERAND_TYPE_ID, {merge_id}},
             {SPV_OPERAND_TYPE_ID, {continue_id}},
             {SPV_OPERAND_TYPE_LOOP_CONTROL,
              {static_cast<uint32_t>(spv::LoopControlMask::MaskNone)}}});
  emit_inst(header_bb, spv::Op::OpBranch, 0, 0,
            {{SPV_OPERAND_TYPE_ID, {continue_id}}});

  // Emit continue_bb: %iv_next = %iv + step; %cmp = %iv_next < end; branch.
  emit_inst(continue_bb, spv::Op::OpIAdd, iv_ty_id, iv_next_id,
            {{SPV_OPERAND_TYPE_ID, {iv_phi_id}},
             {SPV_OPERAND_TYPE_ID, {iv_step_const}}});
  spv::Op cmp_op = spv::Op::OpINotEqual;
  if (iv_step_val > 0) {
    cmp_op = iv_signed ? spv::Op::OpSLessThan : spv::Op::OpULessThan;
  }
  emit_inst(continue_bb, cmp_op, bool_ty_id, cmp_id,
            {{SPV_OPERAND_TYPE_ID, {iv_next_id}},
             {SPV_OPERAND_TYPE_ID, {iv_end_const}}});
  emit_inst(continue_bb, spv::Op::OpBranchConditional, 0, 0,
            {{SPV_OPERAND_TYPE_ID, {cmp_id}},
             {SPV_OPERAND_TYPE_ID, {header_id}},
             {SPV_OPERAND_TYPE_ID, {merge_id}}});

  // Replace all external uses of the final slice's results with body_ids[j].
  for (int j = 0; j < best.L; ++j) {
    Instruction* final_inst = best.slices[best.N - 1][j];
    if (final_inst) {
      context()->ReplaceAllUsesWith(final_inst->result_id(), body_ids[j]);
    }
  }

  // Kill all original slice instructions in reverse block order (preserving any
  // interleaved preheader instructions when S_0 was matched non-contiguously).
  std::vector<int> kill_positions;
  kill_positions.reserve(static_cast<size_t>(best.N) * best.L);
  for (int k = 0; k < best.N; ++k) {
    for (int j = 0; j < best.L; ++j) {
      Instruction* si = best.slices[k][j];
      if (si) {
        auto pit = pos_of_id.find(si->result_id());
        if (pit != pos_of_id.end()) {
          kill_positions.push_back(pit->second);
        }
      }
    }
  }
  std::sort(kill_positions.begin(), kill_positions.end(), std::greater<int>());
  for (int idx : kill_positions) {
    context()->KillInst(body[idx]);
  }

  // Kill any now-dead external OpCompositeExtract instructions replaced by
  // OpVectorExtractDynamic.
  for (const auto& vei : best.vec_extracts) {
    for (Instruction* ex : vei.orig_extracts) {
      if (!ex || ex->opcode() == spv::Op::OpNop) continue;
      bool has_user = false;
      def_use->WhileEachUser(ex, [&](Instruction* u) {
        if (!IsIgnoredMetaUser(u)) {
          has_user = true;
          return false;
        }
        return true;
      });
      if (!has_user) {
        context()->KillInst(ex);
      }
    }
  }

  // Terminate preheader bb with OpBranch %header.
  emit_inst(bb, spv::Op::OpBranch, 0, 0, {{SPV_OPERAND_TYPE_ID, {header_id}}});

  // Repair any cross-block opaque handle uses (OpSampledImage, OpImage, or
  // UniformConstant image/sampler OpLoad) in merge_bb that were defined in bb
  // before the split.
  std::unordered_map<uint32_t, uint32_t> merge_opaque_cache;
  Instruction* first_non_phi_merge = &*merge_bb->begin();
  while (first_non_phi_merge &&
         first_non_phi_merge->opcode() == spv::Op::OpPhi) {
    first_non_phi_merge = first_non_phi_merge->NextNode();
  }
  std::vector<Instruction*> merge_insts;
  for (Instruction& inst : *merge_bb) merge_insts.push_back(&inst);
  for (Instruction* minst : merge_insts) {
    bool patched = false;
    for (uint32_t op_i = 0; op_i < minst->NumInOperands(); ++op_i) {
      const Operand& op = minst->GetInOperand(op_i);
      if (!spvIsIdType(op.type)) continue;
      Instruction* odef = def_use->GetDef(op.words[0]);
      if (odef && IsOpaqueHandleInst(def_use, odef) &&
          context()->get_instr_block(odef) != merge_bb) {
        uint32_t cloned_id = CloneOpaqueHandleIntoBlock(
            context(), op.words[0], merge_bb, first_non_phi_merge,
            &merge_opaque_cache);
        if (cloned_id == 0) return false;
        minst->SetInOperand(op_i, {cloned_id});
        patched = true;
      }
    }
    if (patched) context()->UpdateDefUse(minst);
  }

  // Kill any original opaque handles in preheader bb that became unused after
  // cloning into header_bb / merge_bb.
  auto kill_unused_opaque = [&](uint32_t orig_id) {
    Instruction* orig = def_use->GetDef(orig_id);
    if (!orig || orig->opcode() == spv::Op::OpNop) return;
    if (!IsOpaqueHandleInst(def_use, orig)) return;
    bool has_user = false;
    def_use->WhileEachUser(orig, [&](Instruction* u) {
      if (!IsIgnoredMetaUser(u)) {
        has_user = true;
        return false;
      }
      return true;
    });
    if (!has_user) {
      std::vector<uint32_t> op_ids;
      for (uint32_t i = 0; i < orig->NumInOperands(); ++i) {
        if (spvIsIdType(orig->GetInOperand(i).type)) {
          op_ids.push_back(orig->GetSingleWordInOperand(i));
        }
      }
      context()->KillInst(orig);
      for (uint32_t oid : op_ids) {
        Instruction* od = def_use->GetDef(oid);
        if (od && IsOpaqueHandleInst(def_use, od)) {
          bool od_used = false;
          def_use->WhileEachUser(od, [&](Instruction* u) {
            if (!IsIgnoredMetaUser(u)) {
              od_used = true;
              return false;
            }
            return true;
          });
          if (!od_used) context()->KillInst(od);
        }
      }
    }
  };
  for (const auto& kv : header_opaque_cache) kill_unused_opaque(kv.first);
  for (const auto& kv : merge_opaque_cache) kill_unused_opaque(kv.first);

  // Decompose wide read-only matrix loads inside the rerolled loop body when
  // all uses are distinct single-column extracts (eliminates holding an entire
  // 12-16 scalar matrix live across column FMA chains).
  DecomposeColumnExtractedMatrixLoads(context(), header_bb);

  return true;
}

}  // namespace opt
}  // namespace spvtools
