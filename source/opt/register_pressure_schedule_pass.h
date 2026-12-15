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

#ifndef SOURCE_OPT_REGISTER_PRESSURE_SCHEDULE_PASS_H_
#define SOURCE_OPT_REGISTER_PRESSURE_SCHEDULE_PASS_H_

#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "source/opt/ir_context.h"
#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

class Loop;

// General-purpose register-pressure-aware code sinking and intra-block DAG
// instruction scheduling pass.
class RegisterPressureSchedulePass : public Pass {
 public:
  const char* name() const override { return "register-pressure-schedule"; }
  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisDefUse |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisDecorations | IRContext::kAnalysisCFG |
           IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisLoopAnalysis | IRContext::kAnalysisConstants |
           IRContext::kAnalysisTypes | IRContext::kAnalysisDebugInfo |
           IRContext::kAnalysisStructuredCFG;
  }

 private:
  int GetTypeScalarWidth(uint32_t type_id);
  bool SinkAcrossBlocks(Function* func);
  bool HoistNarrowCrossBlockExtracts(Function* func);
  bool ScheduleBasicBlock(BasicBlock* bb,
                          const std::unordered_set<uint32_t>& bb_live_out);

  std::vector<int> type_width_cache_;
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_REGISTER_PRESSURE_SCHEDULE_PASS_H_
