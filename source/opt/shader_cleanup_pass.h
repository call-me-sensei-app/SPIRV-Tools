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

#ifndef SOURCE_OPT_SHADER_CLEANUP_PASS_H_
#define SOURCE_OPT_SHADER_CLEANUP_PASS_H_

#include "source/opt/ir_context.h"
#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// General-purpose shader cleanup pass performing:
//  1. Degenerate zero-case OpSwitch CFG simplification (collapsing single-exit
//     switch wrappers created by MergeReturn/inlining into direct selections).
//  2. Speculative pure-ALU if-conversion for tiny (<= 4 ops), non-trapping,
//     side-effect-free branches into OpSelect + block merge.
//  3. Read-only sub-element load forwarding (replacing scalar/sub-vector loads
//     from read-only Uniform/Input/PushConstant memory with OpCompositeExtract
//     from a dominating or nearby whole-composite load).
//  4. Same-block UniformConstant OpLoad, OpSampledImage, OpImage, and read-only
//     image sample/fetch/gather CSE (strictly obeying SPIR-V's same-block rule
//     for OpSampledImage/OpImage and helper-lane/barrier ordering).
//  5. Exact algebraic/vector/composite/matrix cleanups:
//     - Trivial decoration-preserving OpCopyObject propagation
//     - OpVectorTimesScalar by +1.0 / -1.0
//     - OpCompositeConstruct vector-subrange packing
//     - OpVectorShuffle identity and forwarding through composite ops
//     - Single-lane scalarization of single-lane-used elementwise vector ops
//     - OpCompositeExtract(OpMatrixTimesScalar(M, s), c) distribution
//     - Redundant GLSL.std.450 FMax/FMin over FClamp/FMax/FMin
//     - Exact IEEE-754 negated-constant multiply CSE
//     - Local reverse-order DCE of newly dead pure instructions
class ShaderCleanupPass : public Pass {
 public:
  const char* name() const override { return "shader-cleanup"; }
  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisNone;
  }

 private:
  bool SimplifyDegenerateSwitches(Function* func);
  bool SpeculativeIfConvert(Function* func);
  bool MergeTrivialBlocks(Function* func);
  bool ForwardReadOnlySubLoads(Function* func);
  bool EliminateSameBlockImageAndHandleCSE(Function* func);
  bool RunAlgebraicCleanups(Function* func);
  bool RunNegatedMulCSE(Function* func);
  bool LocalPureDCE(Function* func);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_SHADER_CLEANUP_PASS_H_
