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
#include "test/opt/pass_fixture.h"
#include "test/opt/pass_utils.h"

namespace spvtools {
namespace opt {
namespace {

using LateShaderTest = PassTest<::testing::Test>;

TEST_F(LateShaderTest, CombineCompleteVectorOnly) {
  SetAssembleOptions(SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS);
  const std::string text = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %1 "main" %2 %3
OpExecutionMode %1 OriginUpperLeft
OpDecorate %2 Location 0
OpDecorate %3 Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%v2 = OpTypeVector %float 2
%v3 = OpTypeVector %float 3
%in = OpTypePointer Input %v2
%out = OpTypePointer Output %v3
%2 = OpVariable %in Input
%3 = OpVariable %out Output
%zero = OpConstant %float 0
%1 = OpFunction %void None %fn
%entry = OpLabel
%10 = OpLoad %v2 %2
%11 = OpCompositeExtract %float %10 0
%12 = OpCompositeExtract %float %10 1
%13 = OpCompositeConstruct %v3 %11 %12 %zero
; CHECK: %10 = OpLoad
; CHECK-NOT: OpCompositeExtract
; CHECK: %13 = OpCompositeConstruct {{%\w+}} %10
OpStore %3 %13
%14 = OpCompositeExtract %float %10 0
%15 = OpCompositeExtract %float %10 1
%16 = OpCompositeConstruct %v3 %14 %15 %14
; CHECK: %16 = OpCompositeConstruct {{%\w+}} %14 %15 %14
OpStore %3 %16
OpReturn
OpFunctionEnd
)";
  SinglePassRunAndMatch<LateShaderPass>(text, true);
}

TEST_F(LateShaderTest, ShareHandlesButKeepSamplesAndVolatileLoads) {
  SetAssembleOptions(SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS);
  const std::string text = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %1 "main" %2
OpExecutionMode %1 OriginUpperLeft
OpDecorate %2 Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%v2 = OpTypeVector %float 2
%v4 = OpTypeVector %float 4
%out = OpTypePointer Output %v4
%image = OpTypeImage %float 2D 0 0 0 1 Unknown
%sampler = OpTypeSampler
%pair = OpTypeSampledImage %image
%texture_ptr = OpTypePointer UniformConstant %image
%sampler_ptr = OpTypePointer UniformConstant %sampler
%2 = OpVariable %out Output
%tex = OpVariable %texture_ptr UniformConstant
%samp = OpVariable %sampler_ptr UniformConstant
%uv = OpConstantNull %v2
%1 = OpFunction %void None %fn
%entry = OpLabel
%10 = OpLoad %image %tex
%11 = OpLoad %sampler %samp
%12 = OpSampledImage %pair %10 %11
%13 = OpImageSampleImplicitLod %v4 %12 %uv
%14 = OpLoad %image %tex
%15 = OpLoad %sampler %samp
%16 = OpSampledImage %pair %14 %15
%17 = OpImageSampleImplicitLod %v4 %16 %uv
; CHECK: %12 = OpSampledImage
; CHECK: %13 = OpImageSampleImplicitLod {{%\w+}} %12
; CHECK-NOT: OpLoad
; CHECK-NOT: OpSampledImage
; CHECK: %17 = OpImageSampleImplicitLod {{%\w+}} %12
%18 = OpFAdd %v4 %13 %17
%19 = OpLoad %image %tex Volatile
%20 = OpLoad %image %tex Volatile
; CHECK: %19 = OpLoad {{.*}} Volatile
; CHECK: %20 = OpLoad {{.*}} Volatile
OpStore %2 %18
OpReturn
OpFunctionEnd
)";
  SinglePassRunAndMatch<LateShaderPass>(text, true);
}

TEST_F(LateShaderTest, SinkWithinRegionAndRespectBarriers) {
  SetAssembleOptions(SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS);
  const std::string text = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %1 "main"
OpExecutionMode %1 LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%bool = OpTypeBool
%ptr = OpTypePointer Workgroup %uint
%out = OpVariable %ptr Workgroup
%scope = OpConstant %uint 2
%semantics = OpConstant %uint 264
%1 = OpFunction %void None %fn
%entry = OpLabel
%10 = OpIAdd %uint %scope %scope
%9 = OpISub %uint %semantics %scope
%11 = OpIMul %uint %scope %scope
%12 = OpINotEqual %bool %11 %9
%13 = OpSelect %uint %12 %10 %scope
OpControlBarrier %scope %scope %semantics
%14 = OpIAdd %uint %13 %10
OpStore %out %14
; CHECK: %11 = OpIMul
; CHECK: %12 = OpINotEqual
; CHECK: %10 = OpIAdd
; CHECK: %13 = OpSelect
; CHECK: OpControlBarrier
; CHECK: %14 = OpIAdd
; CHECK: OpStore
OpReturn
OpFunctionEnd
)";
  SinglePassRunAndMatch<LateShaderPass>(text, true);
}

TEST_F(LateShaderTest, ReuseLoadedVectorWithoutWideningOrCrossingStore) {
  SetAssembleOptions(SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS);
  const std::string text = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %1 "main" %2 %3
OpExecutionMode %1 OriginUpperLeft
OpDecorate %2 Location 0
OpDecorate %3 Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%v2 = OpTypeVector %float 2
%in = OpTypePointer Input %v2
%scalar = OpTypePointer Input %float
%out = OpTypePointer Output %float
%2 = OpVariable %in Input
%3 = OpVariable %out Output
%1 = OpFunction %void None %fn
%entry = OpLabel
%10 = OpLoad %v2 %2
%15 = OpVectorShuffle %v2 %10 %10 1 0
%11 = OpAccessChain %scalar %2 %one
%12 = OpLoad %float %11
OpStore %3 %12
%13 = OpAccessChain %scalar %2 %one
%14 = OpLoad %float %13
OpStore %3 %14
; CHECK: %10 = OpLoad
; CHECK-NOT: OpAccessChain
; CHECK: %12 = OpCompositeExtract {{%\w+}} %10 1
; CHECK: %15 = OpVectorShuffle
; CHECK: OpStore
; CHECK: %13 = OpAccessChain
; CHECK: %14 = OpLoad
OpReturn
OpFunctionEnd
)";
  SinglePassRunAndMatch<LateShaderPass>(text, true);
}

TEST_F(LateShaderTest, PreserveNamedExtractAndRelaxedLoad) {
  SetAssembleOptions(SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS);
  const std::string text = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %1 "main" %2 %3
OpExecutionMode %1 OriginUpperLeft
OpName %11 "first_component"
OpDecorate %2 Location 0
OpDecorate %3 Location 0
OpDecorate %14 RelaxedPrecision
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%v2 = OpTypeVector %float 2
%v3 = OpTypeVector %float 3
%in = OpTypePointer Input %v2
%scalar = OpTypePointer Input %float
%out = OpTypePointer Output %v3
%2 = OpVariable %in Input
%3 = OpVariable %out Output
%1 = OpFunction %void None %fn
%entry = OpLabel
%10 = OpLoad %v2 %2
%11 = OpCompositeExtract %float %10 0
%12 = OpCompositeExtract %float %10 1
%13 = OpAccessChain %scalar %2 %one
%14 = OpLoad %float %13
%15 = OpCompositeConstruct %v3 %11 %12 %14
; CHECK: OpName %first_component "first_component"
; CHECK: OpDecorate %14 RelaxedPrecision
; CHECK: %first_component = OpCompositeExtract
; CHECK: %14 = OpLoad {{%\w+}} %13
; CHECK: %15 = OpCompositeConstruct {{%\w+}} %first_component %12 %14
OpStore %3 %15
OpReturn
OpFunctionEnd
)";
  SinglePassRunAndMatch<LateShaderPass>(text, true);
}

}  // namespace
}  // namespace opt
}  // namespace spvtools
