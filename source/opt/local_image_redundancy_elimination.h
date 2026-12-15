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

#ifndef SOURCE_OPT_LOCAL_IMAGE_REDUNDANCY_ELIMINATION_H_
#define SOURCE_OPT_LOCAL_IMAGE_REDUNDANCY_ELIMINATION_H_

#include "source/opt/ir_context.h"
#include "source/opt/module.h"
#include "source/opt/pass.h"

namespace spvtools {
namespace opt {

// Removes redundant image and sampler instructions within basic blocks.
//
// Loads of images, samplers and sampled images, OpSampledImage and OpImage
// must stay in the block of the instructions using them, so the redundancy
// elimination passes leave them alone.  Front ends typically load the image
// and the sampler and combine them again for every texture access.  This pass
// replaces such an instruction by an identical instruction earlier in the same
// block, so the instructions remain in the block they are used in.  Loads are
// only replaced if they read memory that cannot be written and are not
// volatile, and instructions are only replaced by instructions with the same
// decorations.
class LocalImageRedundancyEliminationPass : public Pass {
 public:
  const char* name() const override {
    return "local-image-redundancy-elimination";
  }
  Status Process() override;

  IRContext::Analysis GetPreservedAnalyses() override {
    return IRContext::kAnalysisDefUse |
           IRContext::kAnalysisInstrToBlockMapping |
           IRContext::kAnalysisDecorations | IRContext::kAnalysisCombinators |
           IRContext::kAnalysisCFG | IRContext::kAnalysisDominatorAnalysis |
           IRContext::kAnalysisNameMap | IRContext::kAnalysisConstants |
           IRContext::kAnalysisTypes;
  }

 private:
  // Returns true if |inst| can be replaced by an identical instruction earlier
  // in its block.
  bool IsCandidate(Instruction* inst);

  // Removes the redundant instructions of |block|.  Returns true if something
  // changed.
  bool ProcessBlock(BasicBlock* block);
};

}  // namespace opt
}  // namespace spvtools

#endif  // SOURCE_OPT_LOCAL_IMAGE_REDUNDANCY_ELIMINATION_H_
