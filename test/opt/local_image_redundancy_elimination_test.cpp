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

#include <string>

#include "gmock/gmock.h"
#include "test/opt/pass_fixture.h"
#include "test/opt/pass_utils.h"

namespace spvtools {
namespace opt {
namespace {

using LocalImageRedundancyEliminationTest = PassTest<::testing::Test>;

const std::string kHeader = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %uv %out
               OpExecutionMode %main OriginUpperLeft
               OpName %main "main"
               OpName %tex "tex"
               OpName %samp "samp"
               OpName %image "image"
               OpName %sampler "sampler"
               OpName %sampled_image "sampled_image"
               OpName %uv "uv"
               OpName %out "out"
               OpDecorate %tex DescriptorSet 0
               OpDecorate %tex Binding 0
               OpDecorate %samp DescriptorSet 0
               OpDecorate %samp Binding 1
               OpDecorate %uv Location 0
               OpDecorate %out Location 0
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
       %bool = OpTypeBool
      %float = OpTypeFloat 32
    %v2float = OpTypeVector %float 2
    %v4float = OpTypeVector %float 4
      %image = OpTypeImage %float 2D 0 0 0 1 Unknown
    %sampler = OpTypeSampler
%sampled_image = OpTypeSampledImage %image
%_ptr_UniformConstant_image = OpTypePointer UniformConstant %image
%_ptr_UniformConstant_sampler = OpTypePointer UniformConstant %sampler
%_ptr_Input_v2float = OpTypePointer Input %v2float
%_ptr_Output_v4float = OpTypePointer Output %v4float
        %tex = OpVariable %_ptr_UniformConstant_image UniformConstant
       %samp = OpVariable %_ptr_UniformConstant_sampler UniformConstant
         %uv = OpVariable %_ptr_Input_v2float Input
        %out = OpVariable %_ptr_Output_v4float Output
)";

TEST_F(LocalImageRedundancyEliminationTest, MergesWithinBlock) {
  const std::string text = kHeader + R"(
; CHECK: OpLabel
; CHECK-NEXT: [[c:%\w+]] = OpLoad %v2float %uv
; CHECK-NEXT: [[i:%\w+]] = OpLoad %image %tex
; CHECK-NEXT: [[s:%\w+]] = OpLoad %sampler %samp
; CHECK-NEXT: [[si:%\w+]] = OpSampledImage %sampled_image [[i]] [[s]]
; CHECK-NEXT: [[r1:%\w+]] = OpImageSampleImplicitLod %v4float [[si]] [[c]]
; CHECK-NEXT: [[r2:%\w+]] = OpImageSampleImplicitLod %v4float [[si]] [[c]]
; CHECK-NEXT: OpFAdd %v4float [[r1]] [[r2]]
       %main = OpFunction %void None %3
          %5 = OpLabel
          %c = OpLoad %v2float %uv
         %i1 = OpLoad %image %tex
         %s1 = OpLoad %sampler %samp
        %si1 = OpSampledImage %sampled_image %i1 %s1
         %r1 = OpImageSampleImplicitLod %v4float %si1 %c
         %i2 = OpLoad %image %tex
         %s2 = OpLoad %sampler %samp
        %si2 = OpSampledImage %sampled_image %i2 %s2
         %r2 = OpImageSampleImplicitLod %v4float %si2 %c
        %sum = OpFAdd %v4float %r1 %r2
               OpStore %out %sum
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<LocalImageRedundancyEliminationPass>(text, true);
}

TEST_F(LocalImageRedundancyEliminationTest, KeepsInstructionsOfOtherBlocks) {
  // The second block loads the image and sampler again: they must stay in the
  // block that uses them.
  const std::string text = kHeader + R"(
; CHECK: OpLabel
; CHECK: OpLoad %image %tex
; CHECK: OpLoad %sampler %samp
; CHECK: OpSampledImage
; CHECK: OpBranch
; CHECK-NEXT: OpLabel
; CHECK-NEXT: OpLoad %image %tex
; CHECK-NEXT: OpLoad %sampler %samp
; CHECK-NEXT: OpSampledImage
       %main = OpFunction %void None %3
          %5 = OpLabel
          %c = OpLoad %v2float %uv
         %i1 = OpLoad %image %tex
         %s1 = OpLoad %sampler %samp
        %si1 = OpSampledImage %sampled_image %i1 %s1
         %r1 = OpImageSampleImplicitLod %v4float %si1 %c
               OpBranch %6
          %6 = OpLabel
         %i2 = OpLoad %image %tex
         %s2 = OpLoad %sampler %samp
        %si2 = OpSampledImage %sampled_image %i2 %s2
         %r2 = OpImageSampleImplicitLod %v4float %si2 %c
        %sum = OpFAdd %v4float %r1 %r2
               OpStore %out %sum
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<LocalImageRedundancyEliminationPass>(text, true);
}

TEST_F(LocalImageRedundancyEliminationTest, KeepsVolatileLoads) {
  const std::string text = kHeader + R"(
; CHECK: OpLoad %image %tex Volatile
; CHECK: OpLoad %image %tex Volatile
       %main = OpFunction %void None %3
          %5 = OpLabel
          %c = OpLoad %v2float %uv
         %i1 = OpLoad %image %tex Volatile
         %s1 = OpLoad %sampler %samp
        %si1 = OpSampledImage %sampled_image %i1 %s1
         %r1 = OpImageSampleImplicitLod %v4float %si1 %c
         %i2 = OpLoad %image %tex Volatile
        %si2 = OpSampledImage %sampled_image %i2 %s1
         %r2 = OpImageSampleImplicitLod %v4float %si2 %c
        %sum = OpFAdd %v4float %r1 %r2
               OpStore %out %sum
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<LocalImageRedundancyEliminationPass>(text, true);
}

TEST_F(LocalImageRedundancyEliminationTest, KeepsDifferentlyDecoratedLoads) {
  const std::string text = R"(
; CHECK: [[i1:%\w+]] = OpLoad %image %tex
; CHECK: [[i2:%\w+]] = OpLoad %image %tex
; CHECK: OpSampledImage %sampled_image [[i2]]
               OpCapability Shader
               OpCapability ShaderNonUniform
               OpExtension "SPV_EXT_descriptor_indexing"
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %uv %out
               OpExecutionMode %main OriginUpperLeft
               OpName %tex "tex"
               OpName %samp "samp"
               OpName %image "image"
               OpName %sampler "sampler"
               OpName %sampled_image "sampled_image"
               OpDecorate %tex DescriptorSet 0
               OpDecorate %tex Binding 0
               OpDecorate %samp DescriptorSet 0
               OpDecorate %samp Binding 1
               OpDecorate %uv Location 0
               OpDecorate %out Location 0
               OpDecorate %i2 NonUniform
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
      %float = OpTypeFloat 32
    %v2float = OpTypeVector %float 2
    %v4float = OpTypeVector %float 4
      %image = OpTypeImage %float 2D 0 0 0 1 Unknown
    %sampler = OpTypeSampler
%sampled_image = OpTypeSampledImage %image
%_ptr_UniformConstant_image = OpTypePointer UniformConstant %image
%_ptr_UniformConstant_sampler = OpTypePointer UniformConstant %sampler
%_ptr_Input_v2float = OpTypePointer Input %v2float
%_ptr_Output_v4float = OpTypePointer Output %v4float
        %tex = OpVariable %_ptr_UniformConstant_image UniformConstant
       %samp = OpVariable %_ptr_UniformConstant_sampler UniformConstant
         %uv = OpVariable %_ptr_Input_v2float Input
        %out = OpVariable %_ptr_Output_v4float Output
       %main = OpFunction %void None %3
          %5 = OpLabel
          %c = OpLoad %v2float %uv
         %i1 = OpLoad %image %tex
         %s1 = OpLoad %sampler %samp
        %si1 = OpSampledImage %sampled_image %i1 %s1
         %r1 = OpImageSampleImplicitLod %v4float %si1 %c
         %i2 = OpLoad %image %tex
        %si2 = OpSampledImage %sampled_image %i2 %s1
         %r2 = OpImageSampleImplicitLod %v4float %si2 %c
        %sum = OpFAdd %v4float %r1 %r2
               OpStore %out %sum
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<LocalImageRedundancyEliminationPass>(text, true);
}

TEST_F(LocalImageRedundancyEliminationTest, NoChangeWithoutDuplicates) {
  const std::string text = kHeader + R"(
       %main = OpFunction %void None %3
          %5 = OpLabel
          %c = OpLoad %v2float %uv
         %i1 = OpLoad %image %tex
         %s1 = OpLoad %sampler %samp
        %si1 = OpSampledImage %sampled_image %i1 %s1
         %r1 = OpImageSampleImplicitLod %v4float %si1 %c
               OpStore %out %r1
               OpReturn
               OpFunctionEnd
)";

  auto result =
      SinglePassRunAndDisassemble<LocalImageRedundancyEliminationPass>(
          text, /* skip_nop = */ true, /* do_validation = */ false);
  EXPECT_EQ(Pass::Status::SuccessWithoutChange, std::get<1>(result));
}

}  // namespace
}  // namespace opt
}  // namespace spvtools
