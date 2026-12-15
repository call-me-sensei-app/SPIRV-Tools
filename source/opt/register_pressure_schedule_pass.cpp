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

#include "source/opt/register_pressure_schedule_pass.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "source/opt/constants.h"
#include "source/opt/dominator_analysis.h"
#include "source/opt/loop_descriptor.h"

namespace spvtools {
namespace opt {
namespace {

bool IsIgnoredMetaUser(const Instruction* user) {
  if (!user) return true;
  if (user->IsDecoration()) return true;
  if (user->opcode() == spv::Op::OpName ||
      user->opcode() == spv::Op::OpMemberName) {
    return true;
  }
  return false;
}

bool HasVolatileMemoryAccess(const Instruction* inst) {
  uint32_t mask_idx = 0;
  if (inst->opcode() == spv::Op::OpLoad) {
    mask_idx = 1;
  } else if (inst->opcode() == spv::Op::OpStore) {
    mask_idx = 2;
  } else {
    return false;
  }
  if (inst->NumInOperands() > mask_idx) {
    uint32_t mask = inst->GetSingleWordInOperand(mask_idx);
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

bool IsReadOnlyNonVolatileLoad(IRContext* ctx, const Instruction* inst) {
  if (inst->opcode() != spv::Op::OpLoad) return false;
  if (HasVolatileMemoryAccess(inst)) return false;
  Instruction* base = inst->GetBaseAddress();
  if (!base || base->opcode() != spv::Op::OpVariable) return false;
  if (!base->IsReadOnlyPointer()) return false;
  if (ctx->get_decoration_mgr()->HasDecoration(base->result_id(),
                                               spv::Decoration::Volatile)) {
    return false;
  }
  return true;
}

bool IsDerivativeOrImplicitImageOp(spv::Op op) {
  switch (op) {
    case spv::Op::OpDPdx:
    case spv::Op::OpDPdy:
    case spv::Op::OpFwidth:
    case spv::Op::OpDPdxFine:
    case spv::Op::OpDPdyFine:
    case spv::Op::OpFwidthFine:
    case spv::Op::OpDPdxCoarse:
    case spv::Op::OpDPdyCoarse:
    case spv::Op::OpFwidthCoarse:
    case spv::Op::OpImageSampleImplicitLod:
    case spv::Op::OpImageSampleDrefImplicitLod:
    case spv::Op::OpImageSampleProjImplicitLod:
    case spv::Op::OpImageSampleProjDrefImplicitLod:
    case spv::Op::OpImageSparseSampleImplicitLod:
    case spv::Op::OpImageSparseSampleDrefImplicitLod:
    case spv::Op::OpImageSparseSampleProjImplicitLod:
    case spv::Op::OpImageSparseSampleProjDrefImplicitLod:
    case spv::Op::OpImageQueryLod:
      return true;
    default:
      return false;
  }
}

bool IsSafeCrossBlockSink(IRContext* ctx, const Instruction* inst) {
  if (!inst || inst->result_id() == 0) return false;
  if (inst->IsCommonDebugInstr()) return false;
  if (inst->IsAtomicOp()) return false;
  spv::Op op = inst->opcode();
  if (op == spv::Op::OpPhi || op == spv::Op::OpVariable ||
      op == spv::Op::OpSampledImage || op == spv::Op::OpImage ||
      op == spv::Op::OpFunctionCall || op == spv::Op::OpNop) {
    return false;
  }
  if (IsDerivativeOrImplicitImageOp(op)) return false;
  if (op == spv::Op::OpAccessChain || op == spv::Op::OpInBoundsAccessChain) {
    return true;
  }
  if (op == spv::Op::OpLoad) {
    if (IsOpaqueHandleType(ctx->get_def_use_mgr(), inst->type_id())) {
      return false;
    }
    return IsReadOnlyNonVolatileLoad(ctx, inst);
  }
  if (spvOpcodeIsImageSample(op) || op == spv::Op::OpImageFetch ||
      op == spv::Op::OpImageSparseFetch || op == spv::Op::OpImageRead ||
      op == spv::Op::OpImageGather || op == spv::Op::OpImageDrefGather ||
      op == spv::Op::OpImageQuerySize || op == spv::Op::OpImageQuerySizeLod ||
      op == spv::Op::OpImageQueryLevels || op == spv::Op::OpImageQuerySamples) {
    return false;
  }
  return ctx->IsCombinatorInstruction(inst);
}

bool IsHardScheduleBarrier(const Instruction* inst) {
  if (inst->IsCommonDebugInstr()) return true;
  if (inst->IsAtomicOp()) return true;
  if (HasVolatileMemoryAccess(inst)) return true;
  switch (inst->opcode()) {
    case spv::Op::OpControlBarrier:
    case spv::Op::OpMemoryBarrier:
    case spv::Op::OpFunctionCall:
    case spv::Op::OpDemoteToHelperInvocation:
    case spv::Op::OpKill:
    case spv::Op::OpTerminateInvocation:
    case spv::Op::OpImageWrite:
    case spv::Op::OpEmitVertex:
    case spv::Op::OpEndPrimitive:
    case spv::Op::OpEmitStreamVertex:
    case spv::Op::OpEndStreamPrimitive:
    case spv::Op::OpCopyMemory:
    case spv::Op::OpCopyMemorySized:
    case spv::Op::OpNop:
      return true;
    default:
      break;
  }
  if (inst->opcode() == spv::Op::OpLoad || inst->opcode() == spv::Op::OpStore ||
      inst->opcode() == spv::Op::OpAccessChain ||
      inst->opcode() == spv::Op::OpInBoundsAccessChain ||
      inst->opcode() == spv::Op::OpSampledImage ||
      inst->opcode() == spv::Op::OpImage) {
    return false;
  }
  if (spvOpcodeIsImageSample(inst->opcode()) ||
      inst->opcode() == spv::Op::OpImageFetch ||
      inst->opcode() == spv::Op::OpImageGather ||
      inst->opcode() == spv::Op::OpImageDrefGather) {
    return false;
  }
  if (inst->context() && inst->context()->IsCombinatorInstruction(inst)) {
    return false;
  }
  if (IsDerivativeOrImplicitImageOp(inst->opcode())) {
    return false;
  }
  return true;
}

bool FunctionHasLoop(const Function& func) {
  for (const BasicBlock& bb : func) {
    if (bb.GetLoopMergeInst() != nullptr) return true;
  }
  return false;
}

}  // namespace

int RegisterPressureSchedulePass::GetTypeScalarWidth(uint32_t type_id) {
  if (type_id == 0) return 0;
  if (type_id < type_width_cache_.size() && type_width_cache_[type_id] >= 0) {
    return type_width_cache_[type_id];
  }
  if (type_id >= type_width_cache_.size()) {
    type_width_cache_.resize(
        std::max<size_t>(type_width_cache_.size() * 2,
                         static_cast<size_t>(type_id) + 1),
        -1);
  }

  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  Instruction* ty = def_use->GetDef(type_id);
  int w = 1;
  if (!ty) {
    w = 1;
  } else {
    switch (ty->opcode()) {
      case spv::Op::OpTypeVoid:
      case spv::Op::OpTypePointer:
      case spv::Op::OpTypeForwardPointer:
        // Logical pointers (OpAccessChain) fold into addressing modes and do
        // not occupy scalar value registers on mobile GPUs.
        w = 0;
        break;
      case spv::Op::OpTypeBool:
        w = 1;
        break;
      case spv::Op::OpTypeInt:
      case spv::Op::OpTypeFloat:
        w = (ty->GetSingleWordInOperand(0) > 32) ? 2 : 1;
        break;
      case spv::Op::OpTypeVector:
        w = static_cast<int>(ty->GetSingleWordInOperand(1)) *
            GetTypeScalarWidth(ty->GetSingleWordInOperand(0));
        break;
      case spv::Op::OpTypeMatrix:
        w = static_cast<int>(ty->GetSingleWordInOperand(1)) *
            GetTypeScalarWidth(ty->GetSingleWordInOperand(0));
        break;
      case spv::Op::OpTypeArray: {
        const analysis::Constant* c =
            context()->get_constant_mgr()->FindDeclaredConstant(
                ty->GetSingleWordInOperand(1));
        int len = 1;
        if (c && c->AsIntConstant()) {
          len = static_cast<int>(
              std::min<uint64_t>(c->AsIntConstant()->GetZeroExtendedValue(),
                                 64u));
        }
        w = len * GetTypeScalarWidth(ty->GetSingleWordInOperand(0));
        break;
      }
      case spv::Op::OpTypeStruct: {
        w = 0;
        for (uint32_t i = 0; i < ty->NumInOperands(); ++i) {
          w += GetTypeScalarWidth(ty->GetSingleWordInOperand(i));
        }
        break;
      }
      default:
        w = 1;
        break;
    }
  }
  type_width_cache_[type_id] = w;
  return w;
}

Pass::Status RegisterPressureSchedulePass::Process() {
  if (!context()->get_feature_mgr()->HasCapability(spv::Capability::Shader)) {
    return Status::SuccessWithoutChange;
  }

  type_width_cache_.assign(
      std::max<uint32_t>(context()->module()->id_bound(), 64u), -1);

  bool modified = false;
  for (Function& func : *get_module()) {
    if (func.IsDeclaration() || func.begin() == func.end()) continue;

    auto it = func.begin();
    ++it;
    const bool multi_block = (it != func.end());

    if (multi_block && SinkAcrossBlocks(&func)) {
      modified = true;
    }

    if (multi_block && HoistNarrowCrossBlockExtracts(&func)) {
      modified = true;
    }

    // Compute exact per-block live_out SSA sets via fast backward dataflow.
    std::unordered_map<uint32_t, std::unordered_set<uint32_t>> live_out_map;
    if (multi_block) {
      analysis::DefUseManager* def_use = context()->get_def_use_mgr();
      std::vector<BasicBlock*> blocks;
      for (BasicBlock& bb : func) blocks.push_back(&bb);
      std::unordered_map<uint32_t, std::unordered_set<uint32_t>> block_use;
      std::unordered_map<uint32_t, std::unordered_set<uint32_t>> block_def;
      std::unordered_map<uint32_t, std::unordered_set<uint32_t>> phi_pred_use;
      std::unordered_map<uint32_t, std::unordered_set<uint32_t>> live_in_map;

      auto is_local_scalar_val = [&](uint32_t id) -> bool {
        Instruction* d = def_use->GetDef(id);
        if (!d || context()->get_instr_block(d) == nullptr) return false;
        return GetTypeScalarWidth(d->type_id()) > 0;
      };

      for (BasicBlock* bb : blocks) {
        auto& bdef = block_def[bb->id()];
        auto& buse = block_use[bb->id()];
        for (Instruction& inst : *bb) {
          if (inst.opcode() == spv::Op::OpPhi) {
            for (uint32_t i = 0; i + 1 < inst.NumInOperands(); i += 2) {
              uint32_t vid = inst.GetSingleWordInOperand(i);
              uint32_t pid = inst.GetSingleWordInOperand(i + 1);
              if (is_local_scalar_val(vid)) {
                phi_pred_use[pid].insert(vid);
              }
            }
            if (inst.result_id() != 0 &&
                GetTypeScalarWidth(inst.type_id()) > 0) {
              bdef.insert(inst.result_id());
            }
            continue;
          }
          for (uint32_t i = 0; i < inst.NumInOperands(); ++i) {
            const Operand& op = inst.GetInOperand(i);
            if (!spvIsIdType(op.type)) continue;
            uint32_t oid = op.words[0];
            if (is_local_scalar_val(oid) && !bdef.count(oid)) {
              buse.insert(oid);
            }
          }
          if (inst.result_id() != 0 && GetTypeScalarWidth(inst.type_id()) > 0) {
            bdef.insert(inst.result_id());
          }
        }
      }

      bool changed = true;
      int iters = 0;
      while (changed && iters++ < 64) {
        changed = false;
        for (auto bit = blocks.rbegin(); bit != blocks.rend(); ++bit) {
          BasicBlock* bb = *bit;
          uint32_t bid = bb->id();
          auto& lout = live_out_map[bid];
          auto& lin = live_in_map[bid];
          size_t old_out = lout.size();
          size_t old_in = lin.size();
          auto pit = phi_pred_use.find(bid);
          if (pit != phi_pred_use.end()) {
            lout.insert(pit->second.begin(), pit->second.end());
          }
          bb->ForEachSuccessorLabel([&](uint32_t* sid) {
            auto sit = live_in_map.find(*sid);
            if (sit != live_in_map.end()) {
              lout.insert(sit->second.begin(), sit->second.end());
            }
          });
          const auto& buse = block_use[bid];
          const auto& bdef = block_def[bid];
          lin.insert(buse.begin(), buse.end());
          for (uint32_t id : lout) {
            if (!bdef.count(id)) lin.insert(id);
          }
          if (lout.size() != old_out || lin.size() != old_in) {
            changed = true;
          }
        }
      }
    }

    const std::unordered_set<uint32_t> empty_set;
    for (BasicBlock& bb : func) {
      auto lit = live_out_map.find(bb.id());
      const auto& bb_lout = (lit != live_out_map.end()) ? lit->second : empty_set;
      if (ScheduleBasicBlock(&bb, bb_lout)) {
        modified = true;
      }
    }
  }

  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

bool RegisterPressureSchedulePass::SinkAcrossBlocks(Function* func) {
  bool modified = false;
  DominatorAnalysis* dom = context()->GetDominatorAnalysis(func);
  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  const bool has_loops = FunctionHasLoop(*func);
  LoopDescriptor* ld = has_loops ? context()->GetLoopDescriptor(func) : nullptr;

  auto get_loop = [ld](BasicBlock* bb) -> const Loop* {
    return ld ? (*ld)[bb->id()] : nullptr;
  };

  std::vector<BasicBlock*> post_order;
  {
    struct Frame {
      DominatorTreeNode* node;
      size_t child_idx;
    };
    std::vector<Frame> stack;
    DominatorTreeNode* root = dom->GetDomTree().GetRoot();
    if (root) stack.push_back({root, 0});
    while (!stack.empty()) {
      Frame& f = stack.back();
      if (f.child_idx < f.node->children_.size()) {
        stack.push_back({f.node->children_[f.child_idx++], 0});
      } else {
        if (f.node->bb_ && f.node->bb_->id() != 0) {
          post_order.push_back(f.node->bb_);
        }
        stack.pop_back();
      }
    }
  }

  for (BasicBlock* orig_bb : post_order) {
    if (!context()->IsReachable(*orig_bb)) continue;
    Instruction* merge = orig_bb->GetMergeInst();
    Instruction* term = orig_bb->terminator();
    if (!term) continue;

    std::vector<Instruction*> insts;
    for (Instruction& inst : *orig_bb) {
      if (&inst == merge || &inst == term) break;
      if (inst.opcode() == spv::Op::OpPhi ||
          inst.opcode() == spv::Op::OpVariable) {
        continue;
      }
      insts.push_back(&inst);
    }

    const Loop* orig_loop = get_loop(orig_bb);

    for (auto iit = insts.rbegin(); iit != insts.rend(); ++iit) {
      Instruction* inst = *iit;
      if (!IsSafeCrossBlockSink(context(), inst)) continue;

      BasicBlock* target_bb = nullptr;
      bool valid_uses = true;
      def_use->WhileEachUse(inst, [&](Instruction* user, uint32_t op_idx) {
        if (IsIgnoredMetaUser(user)) return true;
        BasicBlock* use_bb = nullptr;
        if (user->opcode() == spv::Op::OpPhi) {
          if (op_idx + 1 >= user->NumOperands()) {
            valid_uses = false;
            return false;
          }
          use_bb =
              context()->get_instr_block(user->GetSingleWordOperand(op_idx + 1));
        } else {
          use_bb = context()->get_instr_block(user);
        }
        if (!use_bb) {
          valid_uses = false;
          return false;
        }
        if (!target_bb) {
          target_bb = use_bb;
        } else if (target_bb != use_bb) {
          target_bb = dom->CommonDominator(target_bb, use_bb);
          if (!target_bb || target_bb->id() == 0) {
            valid_uses = false;
            return false;
          }
        }
        return true;
      });

      if (!valid_uses || !target_bb || target_bb == orig_bb) continue;
      if (!dom->Dominates(orig_bb, target_bb)) continue;

      // Stay in the exact same loop nest and never sink a loop body into a
      // loop continue block.
      while (target_bb != orig_bb &&
             (get_loop(target_bb) != orig_loop ||
              (orig_loop && orig_loop->GetContinueBlock() == target_bb))) {
        target_bb = dom->ImmediateDominator(target_bb);
        if (!target_bb || target_bb->id() == 0) {
          target_bb = orig_bb;
          break;
        }
      }

      if (target_bb == orig_bb || !context()->IsReachable(*target_bb)) continue;

      // Register-pressure monotonicity guard: never sink an instruction across
      // blocks if doing so forces strictly more live scalar operands into
      // target_bb than the scalar width of the instruction's own result.
      int def_w = GetTypeScalarWidth(inst->type_id());
      int marginal_op_w = 0;
      uint32_t seen_ops[16];
      uint32_t num_seen_ops = 0;
      for (uint32_t op_i = 0; op_i < inst->NumInOperands(); ++op_i) {
        const Operand& op = inst->GetInOperand(op_i);
        if (!spvIsIdType(op.type)) continue;
        uint32_t oid = op.words[0];
        bool dup = false;
        for (uint32_t si = 0; si < num_seen_ops; ++si) {
          if (seen_ops[si] == oid) {
            dup = true;
            break;
          }
        }
        if (dup) continue;
        if (num_seen_ops < 16) seen_ops[num_seen_ops++] = oid;
        Instruction* odef = def_use->GetDef(oid);
        if (!odef || context()->get_instr_block(odef) == nullptr) continue;
        int ow = GetTypeScalarWidth(odef->type_id());
        if (ow <= 0) continue;
        bool already_live_in_target = false;
        def_use->WhileEachUser(odef, [&](Instruction* u) {
          if (u == inst || IsIgnoredMetaUser(u)) return true;
          BasicBlock* ubb = context()->get_instr_block(u);
          if (ubb && dom->Dominates(target_bb, ubb)) {
            already_live_in_target = true;
            return false;
          }
          return true;
        });
        if (!already_live_in_target) {
          marginal_op_w += ow;
        }
      }
      if (marginal_op_w > def_w) continue;

      Instruction* insert_pos = &*target_bb->begin();
      while (insert_pos && (insert_pos->opcode() == spv::Op::OpPhi ||
                            insert_pos->opcode() == spv::Op::OpVariable)) {
        insert_pos = insert_pos->NextNode();
      }
      if (!insert_pos) continue;

      inst->RemoveFromList();
      insert_pos->InsertBefore(std::unique_ptr<Instruction>(inst));
      context()->set_instr_block(inst, target_bb);
      modified = true;
    }
  }

  return modified;
}

bool RegisterPressureSchedulePass::HoistNarrowCrossBlockExtracts(
    Function* func) {
  // If a composite value V (width W >= 2) defined in block B_def is only ever
  // accessed outside B_def via OpCompositeExtract instructions whose total
  // scalar width is strictly smaller than W, hoist those extracts into B_def
  // right after V so the wide vector dies in B_def and only the narrow scalar
  // component(s) remain live across downstream blocks / loops.
  bool modified = false;
  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  DominatorAnalysis* dom = context()->GetDominatorAnalysis(func);

  for (BasicBlock& bb : *func) {
    if (!context()->IsReachable(bb)) continue;
    Instruction* merge = bb.GetMergeInst();
    Instruction* term = bb.terminator();
    if (!term) continue;

    std::vector<Instruction*> defs;
    for (Instruction& inst : bb) {
      if (&inst == merge || &inst == term) break;
      if (inst.result_id() == 0) continue;
      if (GetTypeScalarWidth(inst.type_id()) >= 2) {
        defs.push_back(&inst);
      }
    }

    for (Instruction* v : defs) {
      int vw = GetTypeScalarWidth(v->type_id());
      std::vector<Instruction*> ext_extracts;
      bool all_ext_are_extracts = true;
      int ext_total_w = 0;

      def_use->WhileEachUser(v, [&](Instruction* u) {
        if (IsIgnoredMetaUser(u)) return true;
        BasicBlock* ubb = context()->get_instr_block(u);
        if (!ubb) {
          all_ext_are_extracts = false;
          return false;
        }
        if (ubb == &bb) return true;  // Local use inside B_def is fine.
        bool is_narrowing = false;
        if (u->opcode() == spv::Op::OpCompositeExtract &&
            u->GetSingleWordInOperand(0) == v->result_id()) {
          is_narrowing = true;
        } else if (u->opcode() == spv::Op::OpVectorShuffle &&
                   u->GetSingleWordInOperand(0) == v->result_id() &&
                   u->GetSingleWordInOperand(1) == v->result_id() &&
                   GetTypeScalarWidth(u->type_id()) < vw) {
          is_narrowing = true;
        }
        if (is_narrowing && !u->IsCommonDebugInstr() &&
            dom->Dominates(&bb, ubb)) {
          ext_extracts.push_back(u);
          ext_total_w += GetTypeScalarWidth(u->type_id());
          return true;
        }
        all_ext_are_extracts = false;
        return false;
      });

      if (!all_ext_are_extracts || ext_extracts.empty() || ext_total_w >= vw) {
        continue;
      }

      // Place hoisted extracts right after v (or right after leading OpPhis if
      // v itself is an OpPhi).
      Instruction* insert_pos = v->NextNode();
      while (insert_pos && (insert_pos->opcode() == spv::Op::OpPhi ||
                            insert_pos->opcode() == spv::Op::OpVariable)) {
        insert_pos = insert_pos->NextNode();
      }
      if (!insert_pos) continue;

      for (Instruction* ex : ext_extracts) {
        ex->RemoveFromList();
        insert_pos->InsertBefore(std::unique_ptr<Instruction>(ex));
        context()->set_instr_block(ex, &bb);
        modified = true;
      }
    }
  }
  return modified;
}

bool RegisterPressureSchedulePass::ScheduleBasicBlock(
    BasicBlock* bb, const std::unordered_set<uint32_t>& bb_live_out) {
  Instruction* term = bb->terminator();
  Instruction* merge = bb->GetMergeInst();
  if (!term) return false;

  for (const Instruction& inst : *bb) {
    if (inst.IsCommonDebugInstr()) return false;
  }

  std::vector<std::vector<Instruction*>> regions;
  std::vector<Instruction*> cur_region;
  for (Instruction& inst : *bb) {
    if (&inst == merge || &inst == term) break;
    if (inst.opcode() == spv::Op::OpPhi ||
        inst.opcode() == spv::Op::OpVariable) {
      continue;
    }
    if (IsHardScheduleBarrier(&inst)) {
      if (cur_region.size() >= 3) {
        regions.push_back(std::move(cur_region));
      }
      cur_region.clear();
    } else {
      cur_region.push_back(&inst);
    }
  }
  if (cur_region.size() >= 3) {
    regions.push_back(std::move(cur_region));
  }
  if (regions.empty()) return false;

  analysis::DefUseManager* def_use = context()->get_def_use_mgr();
  bool modified = false;

  // Map every instruction in bb to its ordinal position so we know exactly
  // which values are used in this block AFTER a given region (including in
  // later regions or the terminator).
  std::unordered_map<const Instruction*, int> bb_inst_pos;
  {
    int pos = 0;
    for (const Instruction& inst : *bb) {
      bb_inst_pos[&inst] = pos++;
    }
  }

  for (const auto& nodes : regions) {
    const int K = static_cast<int>(nodes.size());
    const int region_end_pos = bb_inst_pos[nodes[K - 1]];
    std::unordered_map<uint32_t, int> id_to_node;
    id_to_node.reserve(static_cast<size_t>(K) * 2);
    for (int i = 0; i < K; ++i) {
      if (nodes[i]->result_id() != 0) {
        id_to_node[nodes[i]->result_id()] = i;
      }
    }

    auto is_live_after_region = [&](uint32_t id, Instruction* def_inst) -> bool {
      if (bb_live_out.count(id)) return true;
      bool used_later_in_bb = false;
      def_use->WhileEachUser(def_inst, [&](Instruction* u) {
        if (IsIgnoredMetaUser(u)) return true;
        if (context()->get_instr_block(u) == bb) {
          auto pit = bb_inst_pos.find(u);
          if (pit != bb_inst_pos.end() && pit->second > region_end_pos) {
            used_later_in_bb = true;
            return false;
          }
        }
        return true;
      });
      return used_later_in_bb;
    };

    bool region_reads_output = false;
    for (int i = 0; i < K; ++i) {
      if (nodes[i]->opcode() == spv::Op::OpLoad) {
        Instruction* base = nodes[i]->GetBaseAddress();
        if (!base || base->opcode() != spv::Op::OpVariable ||
            static_cast<spv::StorageClass>(base->GetSingleWordInOperand(0)) ==
                spv::StorageClass::Output) {
          region_reads_output = true;
          break;
        }
      }
    }

    std::vector<int> width(K, 0);
    std::vector<bool> is_live_out(K, false);
    std::vector<std::vector<int>> succs(K);
    std::vector<std::vector<int>> all_preds(K);
    std::vector<std::vector<int>> data_preds(K);
    std::vector<int> in_degree(K, 0);
    std::vector<int> out_degree(K, 0);

    std::unordered_map<uint32_t, int> live_in_id_to_idx;
    std::vector<int> live_in_width;
    std::vector<int> live_in_init_rem;
    std::vector<bool> live_in_dies_here;
    std::vector<std::vector<int>> node_live_in_ops(K);

    std::unordered_map<uint32_t, int> ext_region_user_cnt;
    std::vector<uint32_t> seen_ops;
    seen_ops.reserve(16);
    for (int i = 0; i < K; ++i) {
      Instruction* inst = nodes[i];
      if (inst->result_id() != 0) {
        width[i] = GetTypeScalarWidth(inst->type_id());
        if (width[i] > 0) {
          is_live_out[i] = is_live_after_region(inst->result_id(), inst);
        }
      }

      seen_ops.clear();
      for (uint32_t op_i = 0; op_i < inst->NumInOperands(); ++op_i) {
        const Operand& op = inst->GetInOperand(op_i);
        if (!spvIsIdType(op.type)) continue;
        uint32_t oid = op.words[0];
        if (std::find(seen_ops.begin(), seen_ops.end(), oid) !=
            seen_ops.end()) {
          continue;
        }
        seen_ops.push_back(oid);

        auto pit = id_to_node.find(oid);
        if (pit != id_to_node.end()) {
          int d = pit->second;
          data_preds[i].push_back(d);
          all_preds[i].push_back(d);
          succs[d].push_back(i);
          ++in_degree[i];
          ++out_degree[d];
        } else {
          Instruction* odef = def_use->GetDef(oid);
          if (odef && context()->get_instr_block(odef) != nullptr) {
            int ow = GetTypeScalarWidth(odef->type_id());
            if (ow > 0) {
              ext_region_user_cnt[oid]++;
            }
          }
        }
      }
    }

    for (const auto& kv : ext_region_user_cnt) {
      uint32_t oid = kv.first;
      int reg_users = kv.second;
      Instruction* odef = def_use->GetDef(oid);
      if (!odef) continue;
      bool dies_here = !is_live_after_region(oid, odef);

      int idx = static_cast<int>(live_in_width.size());
      live_in_id_to_idx[oid] = idx;
      live_in_width.push_back(GetTypeScalarWidth(odef->type_id()));
      live_in_init_rem.push_back(reg_users);
      live_in_dies_here.push_back(dies_here);
    }

    // Compute exact live-through scalar width (values in bb_live_out that are
    // neither defined in this region nor used in this region) so peak * mean
    // matches the true block liveness curve.
    int live_through_w = 0;
    for (uint32_t oid : bb_live_out) {
      if (id_to_node.count(oid) || live_in_id_to_idx.count(oid)) continue;
      Instruction* odef = def_use->GetDef(oid);
      if (odef) live_through_w += GetTypeScalarWidth(odef->type_id());
    }

    if (!live_in_id_to_idx.empty()) {
      std::vector<int> seen_li;
      seen_li.reserve(16);
      for (int i = 0; i < K; ++i) {
        Instruction* inst = nodes[i];
        seen_li.clear();
        for (uint32_t op_i = 0; op_i < inst->NumInOperands(); ++op_i) {
          const Operand& op = inst->GetInOperand(op_i);
          if (!spvIsIdType(op.type)) continue;
          auto lit = live_in_id_to_idx.find(op.words[0]);
          if (lit != live_in_id_to_idx.end()) {
            if (std::find(seen_li.begin(), seen_li.end(), lit->second) ==
                seen_li.end()) {
              seen_li.push_back(lit->second);
              node_live_in_ops[i].push_back(lit->second);
            }
          }
        }
      }
    }

    auto add_order_edge = [&](int from, int to) {
      if (from < 0 || from == to) return;
      auto& sv = succs[from];
      if (std::find(sv.begin(), sv.end(), to) == sv.end()) {
        sv.push_back(to);
        all_preds[to].push_back(from);
        ++in_degree[to];
        ++out_degree[from];
      }
    };

    int last_mutable_mem = -1;
    std::unordered_map<uint32_t, int> last_output_store;
    for (int i = 0; i < K; ++i) {
      Instruction* inst = nodes[i];
      if (inst->opcode() == spv::Op::OpStore) {
        Instruction* base = inst->GetBaseAddress();
        if (!region_reads_output && base &&
            base->opcode() == spv::Op::OpVariable &&
            static_cast<spv::StorageClass>(base->GetSingleWordInOperand(0)) ==
                spv::StorageClass::Output) {
          uint32_t vid = base->result_id();
          auto it = last_output_store.find(vid);
          if (it != last_output_store.end()) {
            add_order_edge(it->second, i);
          }
          last_output_store[vid] = i;
        } else {
          add_order_edge(last_mutable_mem, i);
          last_mutable_mem = i;
        }
      } else if (inst->opcode() == spv::Op::OpLoad) {
        if (!IsReadOnlyNonVolatileLoad(context(), inst)) {
          add_order_edge(last_mutable_mem, i);
          last_mutable_mem = i;
        }
      }
    }

    std::vector<int> init_data_uses(K, 0);
    for (int i = 0; i < K; ++i) {
      for (int d : data_preds[i]) ++init_data_uses[d];
      if (is_live_out[i]) ++init_data_uses[i];
    }

    // Exact backward scalar liveness evaluator matching GPU register liveness:
    // at instruction u, live_with_res = live_after(u) U {u if width[u] > 0}.
    // Objective: minimize sqrt(peak * mean) == peak * sum_live (lower is better).
    const int num_li = static_cast<int>(live_in_width.size());
    std::vector<uint8_t> eval_live_node(K, 0);
    std::vector<uint8_t> eval_live_li(num_li, 0);
    auto eval_order = [&](const std::vector<int>& order) -> std::pair<int, int64_t> {
      std::fill(eval_live_node.begin(), eval_live_node.end(), 0);
      std::fill(eval_live_li.begin(), eval_live_li.end(), 0);
      int cur_live = live_through_w;
      for (int i = 0; i < K; ++i) {
        if (is_live_out[i] && width[i] > 0) {
          eval_live_node[i] = 1;
          cur_live += width[i];
        }
      }
      for (int li = 0; li < num_li; ++li) {
        if (!live_in_dies_here[li]) {
          eval_live_li[li] = 1;
          cur_live += live_in_width[li];
        }
      }
      int peak = cur_live;
      int64_t sum = 0;
      for (int t = K - 1; t >= 0; --t) {
        int u = order[t];
        int live_with_u = cur_live;
        if (width[u] > 0 && !eval_live_node[u]) {
          live_with_u += width[u];
        }
        if (live_with_u > peak) peak = live_with_u;
        sum += live_with_u;

        if (eval_live_node[u]) {
          eval_live_node[u] = 0;
          cur_live -= width[u];
        }
        for (int d : data_preds[u]) {
          if (width[d] > 0 && !eval_live_node[d]) {
            eval_live_node[d] = 1;
            cur_live += width[d];
          }
        }
        for (int li : node_live_in_ops[u]) {
          if (!eval_live_li[li]) {
            eval_live_li[li] = 1;
            cur_live += live_in_width[li];
          }
        }
      }
      return {peak, sum};
    };

    // Exact monotonic-peak objective: never allow a region's peak live scalars
    // to exceed orig_score.first; among valid schedules minimize peak * sum
    // (exact proxy for sqrt(peak * mean)), preferring lower peak on ties.
    std::vector<int> orig_order(K);
    for (int i = 0; i < K; ++i) orig_order[i] = i;
    auto orig_score = eval_order(orig_order);
    auto best_score = orig_score;
    std::vector<int> best_order = orig_order;

    auto score_better = [&](const std::pair<int, int64_t>& a,
                            const std::pair<int, int64_t>& b) -> bool {
      if (a.first > orig_score.first) return false;
      double sa = static_cast<double>(a.first) * static_cast<double>(a.second);
      double sb = static_cast<double>(b.first) * static_cast<double>(b.second);
      if (sa != sb) return sa < sb;
      return a.first < b.first;
    };

    // Precompute bottom-up Ershov / Sethi-Ullman register demand for each node
    // (reusing a single scratch buffer to avoid per-node heap allocations).
    std::vector<int> ershov(K, 0);
    std::vector<int> ps_scratch;
    ps_scratch.reserve(16);
    for (int i = 0; i < K; ++i) {
      if (all_preds[i].empty()) {
        ershov[i] = std::max(width[i], 1);
      } else {
        ps_scratch.assign(all_preds[i].begin(), all_preds[i].end());
        if (ps_scratch.size() > 1) {
          std::sort(ps_scratch.begin(), ps_scratch.end(),
                    [&](int a, int b) { return ershov[a] > ershov[b]; });
        }
        int best_e = width[i];
        int held = 0;
        for (int p : ps_scratch) {
          best_e = std::max(best_e, held + ershov[p]);
          held += width[p];
        }
        ershov[i] = std::max(best_e, 1);
      }
    }

    // ------------------------------------------------------------------
    // Strategy 1A, 1B, 1C: Backward Min-Delta / Min-Ershov Schedulers.
    // Variant 0: pure min-delta.
    // Variant 1: finish-active-cone first (removed_w > 0 before new roots).
    // Variant 2: min-Ershov-first backward.
    // ------------------------------------------------------------------
    {
      std::vector<int> rem_out(K);
      std::vector<uint8_t> live_node(K);
      std::vector<uint8_t> live_li(num_li);
      std::vector<int> rev_ready;
      rev_ready.reserve(64);
      std::vector<int> rev_order;
      rev_order.reserve(K);

      for (int variant = 0; variant < 3; ++variant) {
        const bool prefer_active = (variant == 1 || variant == 2);
        const bool min_ershov_tie = (variant == 2);
        rem_out = out_degree;
        std::fill(live_node.begin(), live_node.end(), 0);
        std::fill(live_li.begin(), live_li.end(), 0);
        for (int i = 0; i < K; ++i) {
          if (is_live_out[i] && width[i] > 0) live_node[i] = 1;
        }
        for (int li = 0; li < num_li; ++li) {
          if (!live_in_dies_here[li]) live_li[li] = 1;
        }

        rev_ready.clear();
        for (int i = 0; i < K; ++i) {
          if (rem_out[i] == 0) rev_ready.push_back(i);
        }
        rev_order.clear();

        while (!rev_ready.empty()) {
          int best_pos = 0;
          int best_tier = 99;
          int best_delta = std::numeric_limits<int>::max();
          int best_add = std::numeric_limits<int>::max();
          int best_idx = -1;

          for (size_t ri = 0; ri < rev_ready.size(); ++ri) {
            int u = rev_ready[ri];
            int removed_w = live_node[u] ? width[u] : 0;
            int added_w = 0;
            for (int d : data_preds[u]) {
              if (width[d] > 0 && !live_node[d]) added_w += width[d];
            }
            for (int li : node_live_in_ops[u]) {
              if (!live_li[li]) added_w += live_in_width[li];
            }
            int delta = added_w - removed_w;
            int tier = 1;
            int key2 = added_w;
            if (width[u] == 0 && nodes[u]->result_id() != 0 && added_w == 0) {
              tier = 0;
              delta = -100;
            } else if (min_ershov_tie) {
              if (delta < 0) {
                tier = 1;
                key2 = ershov[u];
              } else if (removed_w > 0) {
                tier = 2;
                delta = ershov[u] * 8 + delta;
              } else {
                tier = 3;
                delta = ershov[u] * 8 + added_w;
              }
            } else if (prefer_active) {
              tier = (removed_w > 0) ? 1 : 2;
            }

            bool better = false;
            if (tier != best_tier) {
              better = (tier < best_tier);
            } else if (delta != best_delta) {
              better = (delta < best_delta);
            } else if (key2 != best_add) {
              better = (key2 < best_add);
            } else {
              better = (u > best_idx);
            }

            if (better) {
              best_pos = static_cast<int>(ri);
              best_tier = tier;
              best_delta = delta;
              best_add = key2;
              best_idx = u;
            }
          }

          int chosen = rev_ready[best_pos];
          rev_ready[best_pos] = rev_ready.back();
          rev_ready.pop_back();
          rev_order.push_back(chosen);

          if (live_node[chosen]) live_node[chosen] = 0;
          for (int d : data_preds[chosen]) {
            if (width[d] > 0) live_node[d] = 1;
          }
          for (int li : node_live_in_ops[chosen]) {
            live_li[li] = 1;
          }
          for (int p : all_preds[chosen]) {
            if (--rem_out[p] == 0) {
              rev_ready.push_back(p);
            }
          }
        }

        if (static_cast<int>(rev_order.size()) == K) {
          std::reverse(rev_order.begin(), rev_order.end());
          auto sc = eval_order(rev_order);
          if (score_better(sc, best_score)) {
            best_score = sc;
            best_order = rev_order;
          }
        }
      }
    }

    // ------------------------------------------------------------------
    // Strategy 2A & 2B: Forward Min-Delta + Live-Out Deferral Schedulers.
    // Variant 0: unconditional pointer-glue.
    // Variant 1: data-width pred check + 1-step kill lookahead.
    // ------------------------------------------------------------------
    {
      std::vector<int> rem_in(K);
      std::vector<int> rem_uses(K);
      std::vector<int> li_rem(num_li);
      std::vector<int> sched_pred_cnt(K);
      std::vector<uint8_t> scheduled(K);
      std::vector<int> ready;
      ready.reserve(64);
      std::vector<int> fwd_order;
      fwd_order.reserve(K);

      auto check_helps_live = [&](int u, int* out_hops, int* out_best_rem) {
        *out_hops = 99;
        *out_best_rem = 99;
        for (int s1 : succs[u]) {
          if (scheduled[s1]) continue;
          if (sched_pred_cnt[s1] > 0) {
            *out_hops = 1;
            *out_best_rem = std::min(*out_best_rem, rem_in[s1]);
            continue;
          }
          if (*out_hops <= 2) continue;
          if (succs[s1].size() <= 4) {
            for (int s2 : succs[s1]) {
              if (scheduled[s2]) continue;
              if (sched_pred_cnt[s2] > 0) {
                if (*out_hops > 2) {
                  *out_hops = 2;
                  *out_best_rem = rem_in[s2];
                } else {
                  *out_best_rem = std::min(*out_best_rem, rem_in[s2]);
                }
                continue;
              }
              if (*out_hops <= 3) continue;
              if (succs[s2].size() <= 4) {
                for (int s3 : succs[s2]) {
                  if (!scheduled[s3] && sched_pred_cnt[s3] > 0) {
                    *out_hops = 3;
                    *out_best_rem = std::min(*out_best_rem, rem_in[s3]);
                  }
                }
              }
            }
          }
        }
      };

      // Detect whether this region has any non-live-out wide shared value
      // (e.g. a mat3/mat4 with width >= 8 and >= 2 uses). If so, also run a
      // wide-value-killing forward variant that finishes all direct consumers
      // of a live wide value before launching unrelated downstream cones.
      std::vector<int> wide_nodes;
      for (int i = 0; i < K; ++i) {
        if (!is_live_out[i] && width[i] >= 8 && init_data_uses[i] >= 2) {
          wide_nodes.push_back(i);
        }
      }
      const int num_variants = wide_nodes.empty() ? 2 : 3;
      std::vector<int> dist_to_wide_use(K, 99);
      std::vector<int> wide_bfs;

      auto recompute_wide_dist = [&]() {
        std::fill(dist_to_wide_use.begin(), dist_to_wide_use.end(), 99);
        wide_bfs.clear();
        for (int w : wide_nodes) {
          if (!scheduled[w] || rem_uses[w] <= 0) continue;
          for (int s : succs[w]) {
            if (!scheduled[s] && dist_to_wide_use[s] > 0) {
              dist_to_wide_use[s] = 0;
              wide_bfs.push_back(s);
            }
          }
        }
        size_t head = 0;
        while (head < wide_bfs.size()) {
          int cur = wide_bfs[head++];
          int nd = dist_to_wide_use[cur] + 1;
          if (nd > 16) continue;
          for (int p : all_preds[cur]) {
            if (!scheduled[p] && dist_to_wide_use[p] > nd) {
              dist_to_wide_use[p] = nd;
              wide_bfs.push_back(p);
            }
          }
        }
      };

      for (int variant = 0; variant < num_variants; ++variant) {
        const bool glue_ptr_all = (variant != 1);
        const bool use_lookahead = (variant >= 1);
        const bool kill_wide = (variant == 2);
        rem_in = in_degree;
        rem_uses = init_data_uses;
        li_rem = live_in_init_rem;
        std::fill(sched_pred_cnt.begin(), sched_pred_cnt.end(), 0);
        std::fill(scheduled.begin(), scheduled.end(), 0);
        if (kill_wide) {
          std::fill(dist_to_wide_use.begin(), dist_to_wide_use.end(), 99);
        }
        bool any_wide_live = false;
        ready.clear();
        for (int i = 0; i < K; ++i) {
          if (rem_in[i] == 0) ready.push_back(i);
        }
        fwd_order.clear();

        while (!ready.empty()) {
          int best_pos = 0;
          int best_tier = 99;
          int best_primary = std::numeric_limits<int>::max();
          int best_secondary = std::numeric_limits<int>::min();
          int best_idx = std::numeric_limits<int>::max();

          for (size_t ri = 0; ri < ready.size(); ++ri) {
            int u = ready[ri];
            int def_w = (init_data_uses[u] > 0) ? width[u] : 0;
            int freed_w = 0;
            int progress = 0;
            bool has_live_pred = false;
            for (int d : data_preds[u]) {
              if (glue_ptr_all || width[d] > 0) has_live_pred = true;
              int ru = rem_uses[d];
              if (ru == 1) freed_w += width[d];
              if (ru > 0 && width[d] > 0) progress += (width[d] * 100) / ru;
            }
            for (int li : node_live_in_ops[u]) {
              if (live_in_dies_here[li]) {
                has_live_pred = true;
                int ru = li_rem[li];
                if (ru == 1) freed_w += live_in_width[li];
                if (ru > 0) progress += (live_in_width[li] * 100) / ru;
              }
            }
            int delta = def_w - freed_w;
            bool is_addr_gen = (width[u] == 0 && nodes[u]->result_id() != 0);

            bool unlocks_kill = false;
            int kill_net = delta;
            if (use_lookahead && !is_addr_gen && delta > 0) {
              for (int s : succs[u]) {
                if (!scheduled[s] && rem_in[s] == 1) {
                  int s_def = (init_data_uses[s] > 0) ? width[s] : 0;
                  int s_freed = 0;
                  for (int d : data_preds[s]) {
                    if (d == u) {
                      if (init_data_uses[u] == 1) s_freed += def_w;
                    } else if (rem_uses[d] == 1) {
                      s_freed += width[d];
                    }
                  }
                  for (int li : node_live_in_ops[s]) {
                    if (live_in_dies_here[li] && li_rem[li] == 1) {
                      s_freed += live_in_width[li];
                    }
                  }
                  int two_step = delta + (s_def - s_freed);
                  if (two_step <= 0) {
                    unlocks_kill = true;
                    kill_net = std::min(kill_net, two_step);
                  }
                }
              }
            }

            int hops = 99;
            int c_rem = 99;
            check_helps_live(u, &hops, &c_rem);
            bool helps_live = (hops < 99);

            int tier = 3;
            int primary = 0;
            int secondary = 0;

            if (kill_wide && any_wide_live) {
              int wd = dist_to_wide_use[u];
              if (is_addr_gen && freed_w > 0) {
                tier = 0;
                primary = -freed_w;
                secondary = progress;
              } else if (!is_addr_gen && delta <= 0 &&
                         (freed_w > 0 || def_w == 0)) {
                tier = 0;
                primary = delta;
                secondary = progress + (wd < 99 ? 500 : 0);
              } else if (use_lookahead && unlocks_kill) {
                tier = 0;
                primary = kill_net + 1;
                secondary = progress + (wd < 99 ? 500 : 0);
              } else if (wd < 99) {
                tier = 1;
                primary = wd * 100 + def_w;
                secondary = progress;
              } else if (has_live_pred) {
                tier = 2;
                primary = delta;
                secondary = progress;
              } else {
                tier = 3;
                primary = def_w;
                secondary = 0;
              }
            } else if (is_addr_gen) {
              if (freed_w > 0) {
                tier = 0;
                primary = -freed_w;
                secondary = progress;
              } else if (helps_live) {
                tier = 2;
                primary = hops * 100 + c_rem * 10;
                secondary = 0;
              } else {
                tier = 3;
                primary = 1;
                secondary = 0;
              }
            } else if (delta <= 0 && (freed_w > 0 || def_w == 0)) {
              tier = 0;
              primary = delta;
              secondary = progress + (helps_live ? 50 : 0);
            } else if (use_lookahead && unlocks_kill) {
              tier = 0;
              primary = kill_net + 1;
              secondary = progress;
            } else if (is_live_out[u] && !has_live_pred && !helps_live) {
              tier = 4;
              primary = def_w;
              secondary = 0;
            } else if (has_live_pred) {
              tier = 1;
              primary = delta - (helps_live ? 1 : 0);
              secondary = progress;
            } else if (helps_live) {
              tier = 2;
              primary = hops * 100 + c_rem * 10 + def_w;
              secondary = 0;
            } else {
              tier = 3;
              primary = def_w;
              secondary = 0;
            }

            bool better = false;
            if (tier != best_tier) {
              better = (tier < best_tier);
            } else if (primary != best_primary) {
              better = (primary < best_primary);
            } else if (secondary != best_secondary) {
              better = (secondary > best_secondary);
            } else {
              better = (u < best_idx);
            }

            if (better) {
              best_pos = static_cast<int>(ri);
              best_tier = tier;
              best_primary = primary;
              best_secondary = secondary;
              best_idx = u;
            }
          }

          int chosen = ready[best_pos];
          ready[best_pos] = ready.back();
          ready.pop_back();
          scheduled[chosen] = 1;
          fwd_order.push_back(chosen);

          bool wide_state_changed =
              (kill_wide && !is_live_out[chosen] && width[chosen] >= 8 &&
               init_data_uses[chosen] >= 2);
          for (int d : data_preds[chosen]) {
            --rem_uses[d];
            if (kill_wide && !is_live_out[d] && width[d] >= 8 &&
                init_data_uses[d] >= 2) {
              wide_state_changed = true;
            }
          }
          for (int li : node_live_in_ops[chosen]) {
            if (live_in_dies_here[li]) --li_rem[li];
          }
          for (int s : succs[chosen]) {
            ++sched_pred_cnt[s];
            if (--rem_in[s] == 0) {
              ready.push_back(s);
            }
          }
          if (wide_state_changed) {
            any_wide_live = false;
            for (int w : wide_nodes) {
              if (scheduled[w] && rem_uses[w] > 0) {
                any_wide_live = true;
                break;
              }
            }
            if (any_wide_live) {
              recompute_wide_dist();
            } else {
              std::fill(dist_to_wide_use.begin(), dist_to_wide_use.end(), 99);
            }
          }
        }

        if (static_cast<int>(fwd_order.size()) == K) {
          auto sc = eval_order(fwd_order);
          if (score_better(sc, best_score)) {
            best_score = sc;
            best_order = fwd_order;
          }
        }
      }
    }

    // ------------------------------------------------------------------
    // Strategy 3: Fast Sethi-Ullman / Ershov Consumer-Driven DFS (O(K log K)).
    // ------------------------------------------------------------------
    {
      std::vector<int> sinks;
      sinks.reserve(K);
      for (int i = 0; i < K; ++i) {
        if (out_degree[i] == 0 || is_live_out[i]) {
          sinks.push_back(i);
        }
      }

      // Sort all_preds in-place by descending Ershov number (safe: last use of
      // all_preds order in this region!).
      for (int i = 0; i < K; ++i) {
        if (all_preds[i].size() > 1) {
          std::sort(all_preds[i].begin(), all_preds[i].end(),
                    [&](int a, int b) {
                      if (ershov[a] != ershov[b]) return ershov[a] > ershov[b];
                      return a < b;
                    });
        }
      }

      std::vector<uint8_t> emitted(K, 0);
      std::vector<int> dfs_order;
      dfs_order.reserve(K);
      std::vector<std::pair<int, size_t>> stk;
      stk.reserve(64);

      auto emit_cone = [&](int root) {
        if (emitted[root]) return;
        stk.emplace_back(root, 0);
        while (!stk.empty()) {
          auto& fr = stk.back();
          const auto& ps = all_preds[fr.first];
          if (fr.second < ps.size()) {
            int p = ps[fr.second++];
            if (!emitted[p]) {
              stk.emplace_back(p, 0);
            }
          } else {
            if (!emitted[fr.first]) {
              emitted[fr.first] = 1;
              dfs_order.push_back(fr.first);
            }
            stk.pop_back();
          }
        }
      };

      for (int dfs_pass = 0; dfs_pass < 2; ++dfs_pass) {
        if (dfs_pass == 0) {
          std::stable_sort(sinks.begin(), sinks.end(), [&](int a, int b) {
            int ea = ershov[a] - (is_live_out[a] ? width[a] : 0);
            int eb = ershov[b] - (is_live_out[b] ? width[b] : 0);
            if (ea != eb) return ea > eb;
            return a < b;
          });
        } else {
          // Smith's-rule small-live-out-first order: evaluate narrow live-out
          // cones first to minimize mean live-scalar area across sibling cones.
          std::stable_sort(sinks.begin(), sinks.end(), [&](int a, int b) {
            int wa = is_live_out[a] ? width[a] : 0;
            int wb = is_live_out[b] ? width[b] : 0;
            if (wa != wb) return wa < wb;
            if (ershov[a] != ershov[b]) return ershov[a] > ershov[b];
            return a < b;
          });
        }

        std::fill(emitted.begin(), emitted.end(), 0);
        dfs_order.clear();
        for (int s : sinks) emit_cone(s);
        for (int i = 0; i < K; ++i) emit_cone(i);

        if (static_cast<int>(dfs_order.size()) == K) {
          auto sc = eval_order(dfs_order);
          if (score_better(sc, best_score)) {
            best_score = sc;
            best_order = dfs_order;
          }
        }
      }
    }

    // ------------------------------------------------------------------
    // Strategy 4: Fast Active-Cone Laser-Focus Forward Scheduler.
    // Maintains an explicit compact `partial_nodes` active list + O(1)
    // `ready_pos` table so selecting the best partially-scheduled consumer
    // is O(|partial|) instead of O(K).
    // ------------------------------------------------------------------
    if (K >= 32) {
      std::vector<int> rem_in = in_degree;
      std::vector<int> rem_uses = init_data_uses;
      std::vector<int> li_rem = live_in_init_rem;
      std::vector<uint8_t> scheduled(K, 0);
      std::vector<int> ready_pos(K, -1);
      std::vector<int> ready;
      ready.reserve(64);
      for (int i = 0; i < K; ++i) {
        if (rem_in[i] == 0) {
          ready_pos[i] = static_cast<int>(ready.size());
          ready.push_back(i);
        }
      }

      std::vector<uint8_t> in_partial(K, 0);
      std::vector<int> partial_nodes;
      partial_nodes.reserve(32);

      std::vector<int> cone_order;
      cone_order.reserve(K);
      std::vector<int> vis_stamp(K, 0);
      int cur_stamp = 0;
      std::vector<int> bfs_q;
      bfs_q.reserve(64);

      while (!ready.empty()) {
        int best_pos = -1;
        int best_delta = 1;
        int best_prog = -1;
        int best_idx = std::numeric_limits<int>::max();

        for (size_t ri = 0; ri < ready.size(); ++ri) {
          int u = ready[ri];
          bool is_addr_gen = (width[u] == 0 && nodes[u]->result_id() != 0);
          int def_w = (init_data_uses[u] > 0) ? width[u] : 0;
          int freed_w = 0;
          int prog = 0;
          for (int d : data_preds[u]) {
            int ru = rem_uses[d];
            if (ru == 1) freed_w += width[d];
            if (ru > 0 && width[d] > 0) prog += (width[d] * 100) / ru;
          }
          for (int li : node_live_in_ops[u]) {
            if (live_in_dies_here[li]) {
              int ru = li_rem[li];
              if (ru == 1) freed_w += live_in_width[li];
              if (ru > 0) prog += (live_in_width[li] * 100) / ru;
            }
          }
          if (is_addr_gen && freed_w == 0) continue;
          int delta = def_w - freed_w;
          if (delta <= 0 && (freed_w > 0 || def_w == 0)) {
            if (delta < best_delta ||
                (delta == best_delta &&
                 (prog > best_prog || (prog == best_prog && u < best_idx)))) {
              best_pos = static_cast<int>(ri);
              best_delta = delta;
              best_prog = prog;
              best_idx = u;
            }
          }
        }

        if (best_pos < 0) {
          // Scan & compact only the active partially-scheduled consumers.
          int target_node = -1;
          int best_target_score = -1;
          size_t out_p = 0;
          for (size_t pi = 0; pi < partial_nodes.size(); ++pi) {
            int v = partial_nodes[pi];
            if (scheduled[v]) continue;
            partial_nodes[out_p++] = v;
            int killable = 0;
            for (int d : data_preds[v]) {
              if (scheduled[d] && rem_uses[d] == 1) killable += width[d];
            }
            for (int li : node_live_in_ops[v]) {
              if (live_in_dies_here[li] && li_rem[li] == 1) {
                killable += live_in_width[li];
              }
            }
            int sc = killable * 100 - rem_in[v] * 25 - ershov[v];
            if (sc > best_target_score ||
                (sc == best_target_score && (target_node < 0 || v < target_node))) {
              best_target_score = sc;
              target_node = v;
            }
          }
          partial_nodes.resize(out_p);

          int urgent_ready = -1;
          if (target_node >= 0) {
            ++cur_stamp;
            bfs_q.clear();
            bfs_q.push_back(target_node);
            vis_stamp[target_node] = cur_stamp;
            size_t head = 0;
            int best_uw = std::numeric_limits<int>::max();
            while (head < bfs_q.size()) {
              int cur = bfs_q[head++];
              for (int p : all_preds[cur]) {
                if (scheduled[p] || vis_stamp[p] == cur_stamp) continue;
                vis_stamp[p] = cur_stamp;
                if (ready_pos[p] >= 0) {
                  int pw = width[p];
                  if (urgent_ready < 0 || pw < best_uw ||
                      (pw == best_uw && p < urgent_ready)) {
                    urgent_ready = p;
                    best_uw = pw;
                  }
                } else {
                  bfs_q.push_back(p);
                }
              }
            }
          }

          if (urgent_ready >= 0) {
            best_pos = ready_pos[urgent_ready];
          }
        }

        if (best_pos < 0) {
          int best_rank = std::numeric_limits<int>::max();
          best_idx = std::numeric_limits<int>::max();
          for (size_t ri = 0; ri < ready.size(); ++ri) {
            int u = ready[ri];
            bool is_addr_gen = (width[u] == 0 && nodes[u]->result_id() != 0);
            int rank = (is_live_out[u] ? 1000 : 0) +
                       (is_addr_gen ? 50 : width[u] * 10);
            if (rank < best_rank || (rank == best_rank && u < best_idx)) {
              best_rank = rank;
              best_idx = u;
              best_pos = static_cast<int>(ri);
            }
          }
        }

        int chosen = ready[best_pos];
        int moved = ready.back();
        ready[best_pos] = moved;
        ready_pos[moved] = best_pos;
        ready.pop_back();
        ready_pos[chosen] = -1;
        scheduled[chosen] = 1;
        cone_order.push_back(chosen);

        for (int d : data_preds[chosen]) --rem_uses[d];
        for (int li : node_live_in_ops[chosen]) {
          if (live_in_dies_here[li]) --li_rem[li];
        }
        for (int s : succs[chosen]) {
          if (width[chosen] > 0 && !scheduled[s] && !in_partial[s]) {
            in_partial[s] = 1;
            partial_nodes.push_back(s);
          }
          if (--rem_in[s] == 0) {
            ready_pos[s] = static_cast<int>(ready.size());
            ready.push_back(s);
          }
        }
      }

      if (static_cast<int>(cone_order.size()) == K) {
        auto sc = eval_order(cone_order);
        if (score_better(sc, best_score)) {
          best_score = sc;
          best_order = std::move(cone_order);
        }
      }
    }

    // Check whether the winning order actually differs from orig_order.
    bool same = true;
    for (int i = 0; i < K; ++i) {
      if (best_order[i] != i) {
        same = false;
        break;
      }
    }
    if (same) continue;

    Instruction* anchor = nodes[K - 1]->NextNode();
    if (!anchor) continue;
    for (int idx : best_order) {
      Instruction* inst = nodes[idx];
      inst->RemoveFromList();
      anchor->InsertBefore(std::unique_ptr<Instruction>(inst));
    }
    modified = true;
  }

  return modified;
}

}  // namespace opt
}  // namespace spvtools
