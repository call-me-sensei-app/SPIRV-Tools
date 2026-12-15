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

#ifndef SOURCE_OPT_REGISTER_PRESSURE_SCHEDULING_PASS_H_
#define SOURCE_OPT_REGISTER_PRESSURE_SCHEDULING_PASS_H_

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "source/opt/ir_context.h"
#include "source/opt/module.h"
#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// Reorders instructions within basic blocks to reduce register pressure.
//
// Front ends commonly compute values long before they are needed, for example
// by loading all the shader inputs and uniforms at the start of the entry
// point.  This keeps many values live at the same time.  This pass moves
// side-effect free instructions closer to their uses (sinking), and moves
// instructions whose operands die at them closer to the definitions of those
// operands when that frees more registers than it uses (hoisting).
//
// The register pressure at an instruction is modeled as the number of 32-bit
// components of the values that are live after it, plus its own result.  A move
// is only made if it does not increase the pressure at any instruction it
// moves across, does not raise the maximum pressure of the function, and
// lowers the total pressure of the block.  As a result the maximum and the
// average register pressure never get worse.
//
// Only instructions without side effects are moved, and only within a block,
// so every instruction still executes exactly when it used to.  Loads are only
// moved when they read memory that cannot be written by the shader.  Blocks are
// split at function calls, barriers, demote-to-helper and any other
// instruction that is not known to be safe to move other instructions across.
class RegisterPressureSchedulingPass : public Pass {
 public:
  const char* name() const override { return "register-pressure-scheduling"; }
  Status Process() override;

  // Instructions only change order within their block.
  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisDefUse |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisDecorations | IRContext::kAnalysisCombinators |
           IRContext::kAnalysisCFG | IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisLoopAnalysis | IRContext::kAnalysisNameMap |
           IRContext::kAnalysisConstants | IRContext::kAnalysisTypes |
           IRContext::kAnalysisDebugInfo | IRContext::kAnalysisLiveness |
           IRContext::kAnalysisStructuredCFG |
           IRContext::kAnalysisIdToFuncMapping;
  }

 private:
  // Returns true if the function was modified.
  bool ProcessFunction(Function* func);

  // Returns the number of 32-bit registers needed to hold a value of type
  // |type_id|.  Pointers and opaque handles are not counted.
  uint32_t TypeWidth(uint32_t type_id);

  // Returns the number of registers used by the result of |inst|.
  uint32_t ResultWidth(const Instruction* inst);

  // Returns true if |inst| can be moved within its block.
  bool IsMovable(Instruction* inst);

  // Returns true if instructions can be moved across |inst|, which is not
  // movable itself.
  bool CanMoveAcross(const Instruction* inst) const;

  std::unordered_map<uint32_t, uint32_t> type_width_;
  // Whether loads from the base address with the given result id can be moved.
  std::unordered_map<uint32_t, bool> movable_load_base_;
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_REGISTER_PRESSURE_SCHEDULING_PASS_H_
