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

#include "source/opt/late_shader_pass.h"

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

#include "source/latest_version_glsl_std_450_header.h"

namespace spvtools {
namespace opt {
namespace {
using spv::Op;
using spv::StorageClass;

bool HasDebugLocation(const Instruction& inst) {
  return inst.dbg_line_inst() ||
         inst.GetDebugScope().GetLexicalScope() != kNoDebugScope ||
         inst.GetDebugScope().GetInlinedAt() != kNoInlinedAt;
}

// A vector constructor may consume entire vectors as well as scalars.
bool IsExtract(const Instruction* inst, uint32_t component) {
  return inst->opcode() == Op::OpCompositeExtract &&
         inst->NumInOperands() == 2 &&
         inst->GetSingleWordInOperand(1) == component &&
         !HasDebugLocation(*inst);
}

// Limit sharing to direct, plain loads of immutable descriptors. Do not
// common image accesses themselves, even with identical coordinates.
bool IsDescriptorLoad(Instruction* inst, analysis::DefUseManager* mgr) {
  if (inst->opcode() != Op::OpLoad || inst->NumInOperands() != 1) return false;
  auto* var = mgr->GetDef(inst->GetSingleWordInOperand(0));
  if (var->opcode() != Op::OpVariable ||
      StorageClass(var->GetSingleWordInOperand(0)) !=
          StorageClass::UniformConstant)
    return false;
  auto* type = mgr->GetDef(inst->type_id());
  return type->opcode() == Op::OpTypeSampler ||
         (type->opcode() == Op::OpTypeImage &&
          type->GetSingleWordInOperand(5) == 1);
}

bool CanShare(Instruction* inst, analysis::DefUseManager* mgr) {
  if (inst->opcode() == Op::OpSampledImage) {
    if (!IsDescriptorLoad(mgr->GetDef(inst->GetSingleWordInOperand(0)), mgr) ||
        !IsDescriptorLoad(mgr->GetDef(inst->GetSingleWordInOperand(1)), mgr))
      return false;
  } else if (!IsDescriptorLoad(inst, mgr)) {
    return false;
  }
  // In particular, exclude named, decorated and debug-referenced results.
  return mgr->WhileEachUser(inst, [](Instruction* user) {
    return user->opcode() == Op::OpSampledImage ||
           spvOpcodeIsImageSample(user->opcode()) ||
           user->opcode() == Op::OpImageFetch;
  });
}

// Use the storage class on the pointer, not a NonWritable promise on a
// potentially aliased buffer. Legacy BufferBlock and volatile/coherent
// accesses are excluded at module level.
bool IsImmutableLoad(Instruction* inst, analysis::DefUseManager* mgr) {
  if (inst->NumInOperands() != 1) return false;
  auto* ptr = mgr->GetDef(inst->GetSingleWordInOperand(0));
  auto* type = mgr->GetDef(ptr->type_id());
  if (!type || type->opcode() != Op::OpTypePointer) return false;
  switch (StorageClass(type->GetSingleWordInOperand(0))) {
    case StorageClass::Input:
    case StorageClass::Uniform:
    case StorageClass::UniformConstant:
    case StorageClass::PushConstant:
      return true;
    default:
      return false;
  }
}

// Given a recent immutable vector load, turn a scalar load through an
// adjacent single-use access chain into an extract. The vector must already
// have been loaded: never widen a memory access or add a speculative load.
bool ForwardComponent(Instruction* vector, Instruction* chain,
                      Instruction* load, analysis::DefUseManager* mgr) {
  if (chain->opcode() != Op::OpAccessChain ||
      chain->result_id() != load->GetSingleWordInOperand(0) ||
      chain->NumInOperands() < 2 || mgr->NumUses(chain) != 1)
    return false;

  auto* component = mgr->GetDef(load->type_id());
  if ((component->opcode() != Op::OpTypeFloat &&
       component->opcode() != Op::OpTypeInt) ||
      component->GetSingleWordInOperand(0) != 32)
    return false;
  auto* type = mgr->GetDef(vector->type_id());
  if (type->GetSingleWordInOperand(0) != load->type_id()) return false;

  uint32_t last = chain->NumInOperands() - 1;
  auto* ptr = mgr->GetDef(vector->GetSingleWordInOperand(0));
  if (last == 1) {
    if (ptr->opcode() != Op::OpVariable ||
        ptr->result_id() != chain->GetSingleWordInOperand(0))
      return false;
  } else {
    if (ptr->opcode() != Op::OpAccessChain || ptr->NumInOperands() != last)
      return false;
    for (uint32_t i = 0; i < last; ++i) {
      uint32_t id = ptr->GetSingleWordInOperand(i);
      if (id != chain->GetSingleWordInOperand(i) ||
          mgr->GetDef(id)->opcode() != (i ? Op::OpConstant : Op::OpVariable))
        return false;
    }
  }
  auto* index = mgr->GetDef(chain->GetSingleWordInOperand(last));
  if (index->opcode() != Op::OpConstant || index->NumInOperandWords() != 1)
    return false;
  uint32_t lane = index->GetSingleWordInOperand(0);
  if (lane >= type->GetSingleWordInOperand(1)) return false;

  auto* ctx = load->context();
  ctx->ForgetUses(load);
  load->SetOpcode(Op::OpCompositeExtract);
  load->SetInOperands({{SPV_OPERAND_TYPE_ID, {vector->result_id()}},
                       {SPV_OPERAND_TYPE_LITERAL_INTEGER, {lane}}});
  ctx->AnalyzeUses(load);
  ctx->KillInst(chain);
  return true;
}

bool IsMovable(Instruction* inst, IRContext* ctx) {
  switch (inst->opcode()) {
    case Op::OpPhi:
      return false;
    case Op::OpAccessChain:
    case Op::OpInBoundsAccessChain:
    case Op::OpCompositeConstruct:
    case Op::OpCompositeExtract:
    case Op::OpCompositeInsert:
    case Op::OpVectorShuffle:
    case Op::OpSampledImage:
    case Op::OpBitcast:
      return true;
    case Op::OpExtInst: {
      // The GLSL combinator table excludes functions with out-parameters.
      // Keep interpolation operations fixed as well.
      const auto op = inst->GetSingleWordInOperand(1);
      return ctx->IsCombinatorInstruction(inst) &&
             op != GLSLstd450InterpolateAtCentroid &&
             op != GLSLstd450InterpolateAtSample &&
             op != GLSLstd450InterpolateAtOffset;
    }
    case Op::OpLoad:
      return IsImmutableLoad(inst, ctx->get_def_use_mgr());
    default:
      return spvOpcodeIsScalarizable(inst->opcode()) ||
             spvOpcodeIsLinearAlgebra(inst->opcode());
  }
}

// A sample stays in place. Independent arithmetic and immutable loads can
// pass it, but never change the relative order of texture operations.
bool IsSample(const Instruction& inst) {
  return (inst.opcode() == Op::OpImageSampleImplicitLod &&
          inst.NumInOperands() == 2) ||
         (inst.opcode() == Op::OpImageSampleExplicitLod &&
          inst.NumInOperands() == 4 &&
          inst.GetSingleWordInOperand(2) ==
              uint32_t(spv::ImageOperandsMask::Lod));
}

// The first and last scheduled uses are sufficient to determine which
// operands would have to stay live longer if a definition were delayed.
struct Value {
  uint32_t width = 0;
  uint32_t remaining = 0;
  uint32_t last_user = 0;
  size_t first = 0;
  size_t last = 0;
};

struct Slot {
  Instruction* inst;
  Instruction* head;
  bool fixed;
};

// A narrowing operation (e.g. extracting a scalar from a vector) can
// profitably run earlier. Only count an input as released if all of its
// users, including users outside this region, have been accounted for.
bool ShortenInputs(std::vector<Slot>& slots, std::vector<Value>& values,
                   size_t offset, analysis::DefUseManager* mgr) {
  auto* inst = slots.back().inst;
  for (size_t i = 1; i < slots.size(); ++i) inst = inst->PreviousNode();
  bool changed = false;
  for (size_t i = 1; i <= slots.size(); ++i) {
    auto* next = inst->NextNode();
    auto& result = values[inst->result_id()];
    size_t earliest = 0;
    uint32_t released = 0;
    for (uint32_t j = 0; j < inst->NumInOperands(); ++j) {
      const auto& op = inst->GetInOperand(j);
      if (!spvIsInIdType(op.type)) continue;
      auto& input = values[op.words[0]];
      if (input.last <= offset || input.last_user == inst->result_id())
        continue;
      input.last_user = inst->result_id();
      earliest = std::max(earliest, input.first);
      if (input.remaining && --input.remaining == 0) {
        earliest = std::max(earliest, input.last - offset);
        released += input.width;
      }
    }

    // Reuse each slot as the tail of its scheduled instructions. In this
    // direction first is the definition, last is the latest use so far.
    size_t target = i;
    if (result.width && released > result.width && !IsSample(*inst)) {
      auto* tail = slots[earliest - 1].head;
      if (tail->NextNode() != inst) {
        inst->InsertAfter(tail);
        changed = true;
      }
      target = earliest;
    }
    slots[target - 1].head = inst;
    result.first = target;
    result.last = offset + target;
    if (result.width) result.remaining = mgr->NumUsers(inst);
    for (uint32_t j = 0; j < inst->NumInOperands(); ++j) {
      const auto& op = inst->GetInOperand(j);
      if (!spvIsInIdType(op.type)) continue;
      auto& input = values[op.words[0]];
      if (input.last > offset)
        input.last = std::max(input.last, offset + target);
    }
    inst = next;
  }
  return changed;
}

// Slots are numbered from one. Insertions at the same slot retain the
// original order, so each definition still precedes all its uses. Walking
// backwards lets an entire expression move with its consumer in linear time.
bool Schedule(std::vector<Slot>& slots, std::vector<Value>& values,
              size_t offset) {
  bool changed = false;
  for (size_t i = slots.size(); i > 0; --i) {
    auto* inst = slots[i - 1].inst;
    auto& result = values[inst->result_id()];
    size_t target = result.first ? result.first : slots.size();
    if (slots[i - 1].fixed) target = i;

    if (target > i) {
      uint32_t cost = 0;
      for (uint32_t j = 0; j < inst->NumInOperands(); ++j) {
        const auto& op = inst->GetInOperand(j);
        if (!spvIsInIdType(op.type)) continue;
        const auto& input = values[op.words[0]];
        if (input.last < offset + target) cost += input.width;
      }
      if (cost > result.width) target = i;
    }

    if (target > i) {
      auto& head = slots[target - 1].head;
      if (inst->NextNode() != head) {
        inst->InsertBefore(head);
        changed = true;
      }
      head = inst;
    }
    for (uint32_t j = 0; j < inst->NumInOperands(); ++j) {
      const auto& op = inst->GetInOperand(j);
      if (!spvIsInIdType(op.type)) continue;
      auto& input = values[op.words[0]];
      // Use absolute positions for last so that a use in a previous
      // region never makes an incoming value appear live here.
      if (input.last <= offset || input.first > target) input.first = target;
      input.last = std::max(input.last, offset + target);
    }
  }
  return changed;
}

}  // namespace

bool LateShaderPass::CombineExtracts(Instruction* construct) {
  auto* mgr = get_def_use_mgr();
  if (construct->NumInOperands() < 3 ||
      mgr->GetDef(construct->type_id())->opcode() != Op::OpTypeVector)
    return false;

  const uint32_t n = construct->NumInOperands();
  for (uint32_t start = 0; start + 1 < n; ++start) {
    auto* first = mgr->GetDef(construct->GetSingleWordInOperand(start));
    if (!IsExtract(first, 0)) continue;
    uint32_t id = first->GetSingleWordInOperand(0);
    auto* type = mgr->GetDef(mgr->GetDef(id)->type_id());
    if (type->opcode() != Op::OpTypeVector) continue;
    uint32_t count = type->GetSingleWordInOperand(1);
    // OpCompositeConstruct of a vector requires at least two constituents.
    if (count >= n || count > n - start) continue;
    uint32_t j = 0;
    for (; j < count; ++j) {
      auto* part = mgr->GetDef(construct->GetSingleWordInOperand(start + j));
      if (!IsExtract(part, j) || part->GetSingleWordInOperand(0) != id ||
          mgr->NumUses(part) != 1)
        break;
    }
    if (j != count) continue;

    context()->ForgetUses(construct);
    for (j = 0; j < count; ++j)
      context()->KillDef(construct->GetSingleWordInOperand(start + j));
    construct->SetInOperand(start, {id});
    for (j = 1; j < count; ++j) construct->RemoveInOperand(start + 1);
    context()->AnalyzeUses(construct);
    return true;
  }
  return false;
}

Pass::Status LateShaderPass::Process() {
  if (!get_feature_mgr()->HasCapability(spv::Capability::Shader))
    return Status::SuccessWithoutChange;

  bool allow_loads = true;
  bool relaxed = false;
  for (auto& inst : get_module()->annotations()) {
    uint32_t index;
    if (inst.opcode() == Op::OpDecorate)
      index = 1;
    else if (inst.opcode() == Op::OpMemberDecorate)
      index = 2;
    else
      continue;
    auto dec = spv::Decoration(inst.GetSingleWordInOperand(index));
    if (dec == spv::Decoration::RelaxedPrecision) relaxed = true;
    if (dec == spv::Decoration::Volatile || dec == spv::Decoration::Coherent ||
        dec == spv::Decoration::BufferBlock ||
        dec == spv::Decoration::NonUniform)
      allow_loads = false;
  }

  auto* mgr = get_def_use_mgr();
  // Limit scratch space for modules with very sparse ids.
  const size_t bound = get_module()->id_bound();
  if (!bound || bound > 16 * mgr->id_to_defs().size() + 1)
    return Status::SuccessWithoutChange;

  std::vector<Value> values(bound);
  for (auto& type : get_module()->types_values()) {
    auto id = type.result_id();
    switch (type.opcode()) {
      case Op::OpTypeBool:
        values[id].width = 1;
        break;
      case Op::OpTypeInt:
      case Op::OpTypeFloat:
        values[id].width = type.GetSingleWordInOperand(0) > 32 ? 2 : 1;
        break;
      case Op::OpTypeVector:
      case Op::OpTypeMatrix:
        values[id].width = values[type.GetSingleWordInOperand(0)].width *
                           type.GetSingleWordInOperand(1);
        break;
      default:
        break;
    }
  }

  bool changed = false;
  size_t offset = 0;
  std::vector<Slot> slots;
  std::map<std::pair<uint32_t, uint32_t>, Instruction*> handles;
  for (auto& func : *get_module()) {
    for (auto& block : func) {
      for (auto& inst : block) {
        if (inst.opcode() == Op::OpCompositeConstruct &&
            !HasDebugLocation(inst))
          changed |= CombineExtracts(&inst);
      }

      Instruction* vector_load = nullptr;
      for (Instruction* inst = &*block.begin(); inst;) {
        Instruction* next = inst->NextNode();
        const auto op = inst->opcode();
        const bool sample = IsSample(*inst);
        if (HasDebugLocation(*inst) || (op == Op::OpLoad && !allow_loads) ||
            (!sample && !IsMovable(inst, context()))) {
          if (slots.size() > 1) {
            changed |= Schedule(slots, values, offset);
            offset += slots.size();
            changed |= ShortenInputs(slots, values, offset, mgr);
            offset += slots.size();
          }
          slots.clear();
          handles.clear();
          vector_load = nullptr;
          if (inst->result_id())
            values[inst->result_id()].width = values[inst->type_id()].width;
        } else {
          if (op == Op::OpLoad && !relaxed) {
            if (mgr->GetDef(inst->type_id())->opcode() == Op::OpTypeVector) {
              vector_load = inst;
            } else if (vector_load && !slots.empty() &&
                       ForwardComponent(vector_load, slots.back().inst, inst,
                                        mgr)) {
              slots.pop_back();
              changed = true;
            }
          }
          if (allow_loads && (op == Op::OpLoad || op == Op::OpSampledImage) &&
              CanShare(inst, mgr)) {
            const auto key = std::make_pair(
                inst->GetSingleWordInOperand(0),
                op == Op::OpLoad ? 0u : inst->GetSingleWordInOperand(1));
            auto* prior = handles.emplace(key, inst).first->second;
            if (prior != inst && prior->type_id() == inst->type_id()) {
              context()->ReplaceAllUsesWith(inst->result_id(),
                                            prior->result_id());
              context()->KillInst(inst);
              changed = true;
              inst = next;
              continue;
            }
          }
          values[inst->result_id()] = {values[inst->type_id()].width};
          slots.push_back({inst, inst, sample});
          // When two adjacent projections read the same vector, produce
          // the scalar first. Only the smaller result then has to coexist
          // with the full input across the second projection.
          if (inst->opcode() == Op::OpCompositeExtract && slots.size() > 1) {
            auto& prev = slots[slots.size() - 2];
            uint32_t src = inst->GetSingleWordInOperand(0);
            if (prev.inst->opcode() == Op::OpVectorShuffle &&
                prev.inst->GetSingleWordInOperand(0) == src &&
                prev.inst->GetSingleWordInOperand(1) == src) {
              inst->InsertBefore(prev.inst);
              std::swap(prev, slots.back());
              changed = true;
            }
          }
        }
        inst = next;
      }
    }
  }
  return changed ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

}  // namespace opt
}  // namespace spvtools
