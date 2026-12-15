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

#ifndef SOURCE_OPT_LOOP_REROLL_PASS_H_
#define SOURCE_OPT_LOOP_REROLL_PASS_H_

#include "source/opt/ir_context.h"
#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// General-purpose isomorphic unrolled-loop rerolling pass.
//
// Detects contiguous isomorphic sequences of N >= 3 unrolled loop iterations
// inside a basic block (including optional identity-elided first iteration
// where 0 + x was folded to x, sequential integer induction variables indexing
// arrays/vectors/matrices, and small pure-SSA constant parameter tables for
// N <= 4) and rolls them into a structured SPIR-V OpLoopMerge loop preserving
// exact sequential evaluation order and IEEE-754 floating-point semantics.
class LoopRerollPass : public Pass {
 public:
  const char* name() const override { return "loop-reroll"; }
  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisNone;
  }

 private:
  bool RerollFunction(Function* func);
  bool RerollOneInBlock(Function* func, BasicBlock* bb);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_LOOP_REROLL_PASS_H_
