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

using RegisterPressureSchedulingTest = PassTest<::testing::Test>;

const std::string kHeader = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %in_a %in_b %in_x %out
               OpExecutionMode %main OriginUpperLeft
               OpName %in_a "in_a"
               OpName %in_b "in_b"
               OpName %in_x "in_x"
               OpName %out "out"
               OpName %priv "priv"
               OpDecorate %in_a Location 0
               OpDecorate %in_b Location 1
               OpDecorate %in_x Location 2
               OpDecorate %out Location 0
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
      %float = OpTypeFloat 32
    %v4float = OpTypeVector %float 4
%_ptr_Input_v4float = OpTypePointer Input %v4float
%_ptr_Input_float = OpTypePointer Input %float
%_ptr_Output_v4float = OpTypePointer Output %v4float
%_ptr_Private_v4float = OpTypePointer Private %v4float
       %in_a = OpVariable %_ptr_Input_v4float Input
       %in_b = OpVariable %_ptr_Input_v4float Input
       %in_x = OpVariable %_ptr_Input_float Input
        %out = OpVariable %_ptr_Output_v4float Output
       %priv = OpVariable %_ptr_Private_v4float Private
)";

TEST_F(RegisterPressureSchedulingTest, SinksReadOnlyLoadToFirstUse) {
  const std::string text = kHeader + R"(
; CHECK: OpFunction
; CHECK: OpLabel
; CHECK-NEXT: [[b:%\w+]] = OpLoad %v4float %in_b
; CHECK-NEXT: [[c:%\w+]] = OpFAdd %v4float [[b]] [[b]]
; CHECK-NEXT: [[d:%\w+]] = OpFMul %v4float [[c]] [[c]]
; CHECK-NEXT: [[a:%\w+]] = OpLoad %v4float %in_a
; CHECK-NEXT: [[e:%\w+]] = OpFAdd %v4float [[d]] [[a]]
; CHECK-NEXT: OpStore %out [[e]]
       %main = OpFunction %void None %3
          %5 = OpLabel
          %a = OpLoad %v4float %in_a
          %b = OpLoad %v4float %in_b
          %c = OpFAdd %v4float %b %b
          %d = OpFMul %v4float %c %c
          %e = OpFAdd %v4float %d %a
               OpStore %out %e
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<RegisterPressureSchedulingPass>(text, true);
}

TEST_F(RegisterPressureSchedulingTest, HoistsInstructionWhoseOperandsDie) {
  // The load of the private variable cannot move, but the dot product of the
  // loaded vector frees three registers by moving next to it.
  const std::string text = kHeader + R"(
; CHECK: OpFunction
; CHECK: OpLabel
; CHECK-NEXT: [[v:%\w+]] = OpLoad %v4float %priv
; CHECK-NEXT: [[dot:%\w+]] = OpDot %float [[v]] [[v]]
; CHECK: OpFMul %float
; CHECK: OpFMul %float
; CHECK: OpFMul %float
; CHECK: OpFAdd %float [[dot]]
       %main = OpFunction %void None %3
          %5 = OpLabel
          %v = OpLoad %v4float %priv
          %x = OpLoad %float %in_x
         %f1 = OpFMul %float %x %x
         %f2 = OpFMul %float %f1 %f1
         %f3 = OpFMul %float %f2 %f2
        %dot = OpDot %float %v %v
        %sum = OpFAdd %float %dot %f3
        %vec = OpCompositeConstruct %v4float %sum %sum %sum %sum
               OpStore %out %vec
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<RegisterPressureSchedulingPass>(text, true);
}

TEST_F(RegisterPressureSchedulingTest, DoesNotMoveLoadOfWritableMemory) {
  // The load of the private variable must stay before the store to it.
  const std::string text = kHeader + R"(
; CHECK: OpFunction
; CHECK: OpLabel
; CHECK-NEXT: [[v:%\w+]] = OpLoad %v4float %priv
; CHECK-NEXT: [[b:%\w+]] = OpLoad %v4float %in_b
; CHECK-NEXT: OpStore %priv [[b]]
       %main = OpFunction %void None %3
          %5 = OpLabel
          %v = OpLoad %v4float %priv
          %b = OpLoad %v4float %in_b
               OpStore %priv %b
          %c = OpFAdd %v4float %b %b
          %d = OpFMul %v4float %c %c
          %e = OpFAdd %v4float %d %v
               OpStore %out %e
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<RegisterPressureSchedulingPass>(text, true);
}

TEST_F(RegisterPressureSchedulingTest, DoesNotMoveAcrossFunctionCall) {
  // The function called could terminate the invocation, so the load before it
  // stays before it even though its only use is after the call.
  const std::string text = R"(
; CHECK: [[main:%\w+]] = OpFunction
; CHECK: OpLabel
; CHECK-NEXT: [[a:%\w+]] = OpLoad %v4float %in_a
; CHECK-NEXT: OpFunctionCall %void
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %in_a %in_b %out
               OpExecutionMode %main OriginUpperLeft
               OpName %in_a "in_a"
               OpName %in_b "in_b"
               OpName %out "out"
               OpDecorate %in_a Location 0
               OpDecorate %in_b Location 1
               OpDecorate %out Location 0
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
      %float = OpTypeFloat 32
    %v4float = OpTypeVector %float 4
%_ptr_Input_v4float = OpTypePointer Input %v4float
%_ptr_Output_v4float = OpTypePointer Output %v4float
       %in_a = OpVariable %_ptr_Input_v4float Input
       %in_b = OpVariable %_ptr_Input_v4float Input
        %out = OpVariable %_ptr_Output_v4float Output
       %main = OpFunction %void None %3
          %5 = OpLabel
          %a = OpLoad %v4float %in_a
          %6 = OpFunctionCall %void %func
          %b = OpLoad %v4float %in_b
          %c = OpFAdd %v4float %b %b
          %d = OpFMul %v4float %c %c
          %e = OpFAdd %v4float %d %a
               OpStore %out %e
               OpReturn
               OpFunctionEnd
       %func = OpFunction %void None %3
          %7 = OpLabel
               OpKill
               OpFunctionEnd
)";

  SinglePassRunAndMatch<RegisterPressureSchedulingPass>(text, true);
}

TEST_F(RegisterPressureSchedulingTest, DoesNotMoveAcrossDemote) {
  const std::string text = R"(
; CHECK: OpLabel
; CHECK-NEXT: [[a:%\w+]] = OpLoad %v4float %in_a
; CHECK-NEXT: OpDemoteToHelperInvocation
               OpCapability Shader
               OpCapability DemoteToHelperInvocation
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %in_a %in_b %out
               OpExecutionMode %main OriginUpperLeft
               OpName %in_a "in_a"
               OpName %in_b "in_b"
               OpName %out "out"
               OpDecorate %in_a Location 0
               OpDecorate %in_b Location 1
               OpDecorate %out Location 0
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
      %float = OpTypeFloat 32
    %v4float = OpTypeVector %float 4
%_ptr_Input_v4float = OpTypePointer Input %v4float
%_ptr_Output_v4float = OpTypePointer Output %v4float
       %in_a = OpVariable %_ptr_Input_v4float Input
       %in_b = OpVariable %_ptr_Input_v4float Input
        %out = OpVariable %_ptr_Output_v4float Output
       %main = OpFunction %void None %3
          %5 = OpLabel
          %a = OpLoad %v4float %in_a
               OpDemoteToHelperInvocation
          %b = OpLoad %v4float %in_b
          %c = OpFAdd %v4float %b %b
          %d = OpFMul %v4float %c %c
          %e = OpFAdd %v4float %d %a
               OpStore %out %e
               OpReturn
               OpFunctionEnd
)";

  SetTargetEnv(SPV_ENV_UNIVERSAL_1_6);
  SinglePassRunAndMatch<RegisterPressureSchedulingPass>(text, true);
}

TEST_F(RegisterPressureSchedulingTest, DoesNotMoveAcrossImageWrite) {
  // The image written could also be bound as a sampled image, so nothing is
  // moved across the write.
  const std::string text = R"(
; CHECK: [[a:%\w+]] = OpLoad %v4float
; CHECK: OpImageWrite
; CHECK: OpFAdd %v4float [[a]] [[a]]
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %main "main"
               OpExecutionMode %main LocalSize 1 1 1
               OpName %ubo "ubo"
               OpName %img "img"
               OpDecorate %Block Block
               OpMemberDecorate %Block 0 Offset 0
               OpDecorate %ubo DescriptorSet 0
               OpDecorate %ubo Binding 0
               OpDecorate %img DescriptorSet 0
               OpDecorate %img Binding 1
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
      %float = OpTypeFloat 32
    %v4float = OpTypeVector %float 4
        %int = OpTypeInt 32 1
      %v2int = OpTypeVector %int 2
      %int_0 = OpConstant %int 0
    %float_2 = OpConstant %float 2
      %coord = OpConstantComposite %v2int %int_0 %int_0
        %two = OpConstantComposite %v4float %float_2 %float_2 %float_2 %float_2
      %Block = OpTypeStruct %v4float
%_ptr_Uniform_Block = OpTypePointer Uniform %Block
%_ptr_Uniform_v4float = OpTypePointer Uniform %v4float
        %ubo = OpVariable %_ptr_Uniform_Block Uniform
      %image = OpTypeImage %float 2D 0 0 0 2 Rgba32f
%_ptr_UniformConstant_image = OpTypePointer UniformConstant %image
        %img = OpVariable %_ptr_UniformConstant_image UniformConstant
       %main = OpFunction %void None %3
          %5 = OpLabel
         %ac = OpAccessChain %_ptr_Uniform_v4float %ubo %int_0
          %a = OpLoad %v4float %ac
          %i = OpLoad %image %img
          %x = OpFMul %v4float %two %two
          %w = OpFAdd %v4float %x %two
               OpImageWrite %i %coord %w
          %y = OpFAdd %v4float %a %a
               OpImageWrite %i %coord %y
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<RegisterPressureSchedulingPass>(text, true);
}

TEST_F(RegisterPressureSchedulingTest, DoesNotMoveHelperInvocationLoad) {
  // The helper invocation built-in is volatile.
  const std::string text = R"(
; CHECK: OpLabel
; CHECK-NEXT: [[h:%\w+]] = OpLoad %bool %helper
; CHECK-NEXT: [[b:%\w+]] = OpLoad %v4float %in_b
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Fragment %main "main" %helper %in_b %out
               OpExecutionMode %main OriginUpperLeft
               OpName %helper "helper"
               OpName %in_b "in_b"
               OpName %out "out"
               OpDecorate %helper BuiltIn HelperInvocation
               OpDecorate %in_b Location 1
               OpDecorate %out Location 0
       %void = OpTypeVoid
          %3 = OpTypeFunction %void
       %bool = OpTypeBool
      %float = OpTypeFloat 32
    %v4float = OpTypeVector %float 4
%_ptr_Input_bool = OpTypePointer Input %bool
%_ptr_Input_v4float = OpTypePointer Input %v4float
%_ptr_Output_v4float = OpTypePointer Output %v4float
     %helper = OpVariable %_ptr_Input_bool Input
       %in_b = OpVariable %_ptr_Input_v4float Input
        %out = OpVariable %_ptr_Output_v4float Output
       %main = OpFunction %void None %3
          %5 = OpLabel
          %h = OpLoad %bool %helper
          %b = OpLoad %v4float %in_b
          %c = OpFAdd %v4float %b %b
          %d = OpFMul %v4float %c %c
         %d0 = OpCompositeExtract %float %d 0
         %c0 = OpCompositeExtract %float %c 0
          %s = OpSelect %float %h %d0 %c0
          %e = OpCompositeConstruct %v4float %s %s %s %s
               OpStore %out %e
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<RegisterPressureSchedulingPass>(text, true);
}

TEST_F(RegisterPressureSchedulingTest, DoesNotMoveAcrossBlocks) {
  // The load is only used in the next block, so it moves to the end of its
  // block but not further.
  const std::string text = kHeader + R"(
; CHECK: OpFunction
; CHECK-NEXT: OpLabel
; CHECK-NEXT: [[b:%\w+]] = OpLoad %v4float %in_b
; CHECK-NEXT: [[c:%\w+]] = OpFAdd %v4float [[b]] [[b]]
; CHECK-NEXT: [[a:%\w+]] = OpLoad %v4float %in_a
; CHECK-NEXT: OpBranch [[next:%\w+]]
; CHECK-NEXT: [[next]] = OpLabel
; CHECK-NEXT: OpFAdd %v4float [[c]] [[a]]
       %main = OpFunction %void None %3
          %5 = OpLabel
          %a = OpLoad %v4float %in_a
          %b = OpLoad %v4float %in_b
          %c = OpFAdd %v4float %b %b
               OpBranch %6
          %6 = OpLabel
          %e = OpFAdd %v4float %c %a
               OpStore %out %e
               OpReturn
               OpFunctionEnd
)";

  SinglePassRunAndMatch<RegisterPressureSchedulingPass>(text, true);
}

TEST_F(RegisterPressureSchedulingTest, NoChangeWhenAlreadyScheduled) {
  const std::string text = kHeader + R"(
       %main = OpFunction %void None %3
          %5 = OpLabel
          %b = OpLoad %v4float %in_b
          %c = OpFAdd %v4float %b %b
          %a = OpLoad %v4float %in_a
          %e = OpFAdd %v4float %c %a
               OpStore %out %e
               OpReturn
               OpFunctionEnd
)";

  auto result = SinglePassRunAndDisassemble<RegisterPressureSchedulingPass>(
      text, /* skip_nop = */ true, /* do_validation = */ false);
  EXPECT_EQ(Pass::Status::SuccessWithoutChange, std::get<1>(result));
}

}  // namespace
}  // namespace opt
}  // namespace spvtools
