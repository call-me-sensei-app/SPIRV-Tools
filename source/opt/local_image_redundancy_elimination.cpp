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

#include "source/opt/local_image_redundancy_elimination.h"

#include <map>
#include <vector>

namespace spvtools {
namespace opt {
namespace {
constexpr uint32_t kMemoryAccessInIdx = 1;
}  // namespace

Pass::Status LocalImageRedundancyEliminationPass::Process() {
  bool modified = false;
  for (Function& func : *get_module()) {
    for (BasicBlock& block : func) {
      modified |= ProcessBlock(&block);
    }
  }
  return modified ? Status::SuccessWithChange : Status::SuccessWithoutChange;
}

bool LocalImageRedundancyEliminationPass::IsCandidate(Instruction* inst) {
  switch (inst->opcode()) {
    case spv::Op::OpSampledImage:
    case spv::Op::OpImage:
      return true;
    case spv::Op::OpLoad:
      break;
    default:
      return false;
  }

  switch (get_def_use_mgr()->GetDef(inst->type_id())->opcode()) {
    case spv::Op::OpTypeImage:
    case spv::Op::OpTypeSampler:
    case spv::Op::OpTypeSampledImage:
      break;
    default:
      return false;
  }
  if (inst->NumInOperands() > kMemoryAccessInIdx &&
      (inst->GetSingleWordInOperand(kMemoryAccessInIdx) &
       uint32_t(spv::MemoryAccessMask::Volatile))) {
    return false;
  }
  return inst->IsReadOnlyLoad();
}

bool LocalImageRedundancyEliminationPass::ProcessBlock(BasicBlock* block) {
  // The candidates seen so far, keyed by opcode, result type and operands.
  std::map<std::vector<uint32_t>, std::vector<Instruction*>> seen;
  std::vector<Instruction*> to_kill;
  std::vector<uint32_t> key;
  analysis::DecorationManager* decoration_mgr = nullptr;
  for (Instruction& inst : *block) {
    if (!IsCandidate(&inst)) continue;

    // Operands of earlier instructions that were replaced already refer to the
    // remaining instruction, so identical instructions have identical keys.
    key.clear();
    key.push_back(uint32_t(inst.opcode()));
    key.push_back(inst.type_id());
    for (uint32_t i = 0; i < inst.NumInOperands(); ++i) {
      const Operand& operand = inst.GetInOperand(i);
      key.push_back(uint32_t(operand.type));
      key.push_back(uint32_t(operand.words.size()));
      key.insert(key.end(), operand.words.begin(), operand.words.end());
    }

    std::vector<Instruction*>& candidates = seen[key];
    Instruction* replacement = nullptr;
    for (Instruction* candidate : candidates) {
      if (decoration_mgr == nullptr) decoration_mgr = get_decoration_mgr();
      if (decoration_mgr->HaveTheSameDecorations(candidate->result_id(),
                                                 inst.result_id())) {
        replacement = candidate;
        break;
      }
    }
    if (replacement == nullptr) {
      candidates.push_back(&inst);
      continue;
    }
    context()->KillNamesAndDecorates(&inst);
    context()->ReplaceAllUsesWith(inst.result_id(), replacement->result_id());
    to_kill.push_back(&inst);
  }

  for (Instruction* inst : to_kill) {
    context()->KillInst(inst);
  }
  return !to_kill.empty();
}

}  // namespace opt
}  // namespace spvtools
